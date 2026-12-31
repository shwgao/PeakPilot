"""Recompute a scope's cheap operators and keep its expensive ones.

A checkpoint is all-or-nothing: the whole scope runs again in the backward, convolutions
included. On ResNet-50 at batch 184 that is the wrong trade -- the convolutions are 42.5 of the
59.7 ms forward but hold 141 MiB at the peak, while BatchNorm and ReLU hold 14,369 MiB for
13 ms. Keeping the convolution outputs and recomputing the rest is the middle point:

    original                       16,075 MiB   211.1 ms
    this, on every block           13,794       226.5  (+7.3%)
    whole-block checkpoint          7,020       266.2  (+26.1%)

and the two mix per scope, which is better than either alone (block checkpoint on layer1-3 and
this on layer4: 7,174 MiB at +21.1%, against 7,020 at +26.1% for checkpointing everything).

PyTorch does the work: `create_selective_checkpoint_contexts` takes a policy that is asked, per
ATen operator, whether to keep its output or recompute it. Nothing here captures a graph.

Running statistics are handled by reusing `_PeakTriageRecompute`'s snapshot-and-restore: the
recompute is a second forward, and a BatchNorm would otherwise advance its statistics twice a step
(caught here at L3 on `layer2.2.bn1.running_mean`).

One precondition, and it is checked rather than assumed: selective checkpointing refuses to
cache a tensor that a later in-place operator overwrites ("Tensor cached during selective
activation checkpoint has been mutated"). Activation modules are switched out of in-place mode
here, which measured free (16,068 MiB and the same step time as the original's 16,075); an
in-place operator written into the model's own forward -- torchvision's `out += identity` -- is
beyond reach, and the program fails the contract's L0 instead of returning a wrong gradient.
"""

from functools import partial

import torch
import torch.nn as nn

# what "expensive" means, by ATen operator: the ones worth keeping rather than redoing
SAVE_SETS = {
    "conv": ("convolution", "conv2d", "conv3d", "addmm", "mm", "bmm", "matmul",
             "_scaled_dot_product_efficient_attention", "_scaled_dot_product_flash_attention"),
    "matmul": ("addmm", "mm", "bmm", "matmul",
               "_scaled_dot_product_efficient_attention", "_scaled_dot_product_flash_attention"),
}
# module classes whose output the same sets keep, for the planner's memory model
SAVE_CLASSES = {
    "conv": ("Conv1d", "Conv2d", "Conv3d", "Linear", "MultiheadAttention"),
    "matmul": ("Linear", "MultiheadAttention"),
}


def _op_name(op) -> str:
    packet = getattr(op, "overloadpacket", None)
    return getattr(packet, "__name__", str(op)).split(".")[-1]


def _policy(names):
    from torch.utils.checkpoint import CheckpointPolicy

    def fn(ctx, op, *args, **kwargs):
        return (CheckpointPolicy.MUST_SAVE if _op_name(op) in names
                else CheckpointPolicy.PREFER_RECOMPUTE)
    return fn


# a normalization updates `num_batches_tracked` with an in-place add just before its own call, so
# the policy sees an `add_` that belongs to no one's arithmetic. It is not part of the operator
# sequence a schedule decides over. It is told apart from the residual `add_` by what it adds to:
# a scalar counter against a four-dimensional activation -- no look-ahead needed.
# copies the state-safe wrapper makes of a normalization's running statistics: three tensors per
# module, detached and cloned inside the checkpointed region, so the policy is asked about them.
# They are bookkeeping, not the block's arithmetic -- a bottleneck's three normalizations account
# for exactly the 18 extra calls the alignment check first reported.
BOOKKEEPING = frozenset(("detach", "clone", "copy_", "_to_copy", "alias", "lift_fresh",
                         "empty_like", "zeros_like", "ones_like", "contiguous"))


def _is_batch_counter(name, args):
    if name != "add_" or not args:
        return False
    first = args[0]
    return torch.is_tensor(first) and first.numel() <= 1


def _plan_policy(plan, names, report):
    """Decide per operator INSTANCE, from a list of (expected op name, save) in call order.

    PyTorch asks the policy once per ATen call, in the same order in the real forward and in the
    recompute (verified: a ResNet bottleneck is 16 calls, identical both times), so a schedule's
    per-operator store/recompute vector -- MONeT's S and R -- can be replayed here directly. No
    graph capture and no solver: the vector comes from one block of each family.

    The alignment is checked rather than trusted. The plan is consumed only while the op names it
    expects keep matching; on the first disagreement, or if the block runs longer than the plan,
    this falls back to the name rule for the rest and records it in `report` -- a plan that has
    slipped by one position still runs and still returns a plausible number.
    """
    from torch.utils.checkpoint import CheckpointPolicy
    seen = {False: 0, True: 0}

    def fn(ctx, op, *args, **kwargs):
        name = _op_name(op)
        rec = bool(getattr(ctx, "is_recompute", False))
        if name in BOOKKEEPING or _is_batch_counter(name, args):
            return CheckpointPolicy.PREFER_RECOMPUTE
        i = seen[rec]
        seen[rec] = i + 1
        if i >= len(plan):
            report["overrun"] = report.get("overrun", 0) + 1
            return (CheckpointPolicy.MUST_SAVE if name in names
                    else CheckpointPolicy.PREFER_RECOMPUTE)
        want, save = plan[i]
        # `apply_selective` takes the block out of in-place mode, so an in-place operator in the
        # plan arrives here under its out-of-place name: relu_ against relu
        if want and name.rstrip("_") != want.rstrip("_"):
            report.setdefault("misaligned", []).append((i, want, name))
            return (CheckpointPolicy.MUST_SAVE if name in names
                    else CheckpointPolicy.PREFER_RECOMPUTE)
        return CheckpointPolicy.MUST_SAVE if save else CheckpointPolicy.PREFER_RECOMPUTE
    return fn


def _no_inplace(module: nn.Module) -> int:
    """Take the scope's activations out of in-place mode; returns how many changed."""
    changed = 0
    for m in module.modules():
        if getattr(m, "inplace", False):
            m.inplace = False
            changed += 1
    return changed


class SelectiveRecompute(nn.Module):
    """Runs the wrapped module under a selective-checkpoint context."""

    def __init__(self, inner: nn.Module, save_set: str = "conv", plan=None):
        super().__init__()
        self._checkpoint_wrapped_module = inner       # the name the contract and the profiler strip
        self.save_set = save_set
        self._names = frozenset(SAVE_SETS[save_set])
        # a per-instance vector, (expected op name, save) in call order; None keeps the name rule
        self.plan = [tuple(x) for x in plan] if plan else None
        self.report = {}

    def forward(self, *args, **kwargs):
        from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts
        from peaktriage.strategy.recompute import _PeakTriageRecompute
        inner = self._checkpoint_wrapped_module
        if not torch.is_grad_enabled():
            return inner(*args, **kwargs)
        fn = (_plan_policy(self.plan, self._names, self.report) if self.plan
              else _policy(self._names))
        context_fn = partial(create_selective_checkpoint_contexts, fn)
        # the recompute runs the forward again, so a normalization with running statistics would
        # advance them twice a step. _PeakTriageRecompute already solves that (snapshot on the real
        # pass, restore in a `finally` because early stopping raises out of the recompute); reuse
        # its call path rather than write the same trap again -- the contract caught this at L3,
        # `layer2.2.bn1.running_mean`, when this wrapper called checkpoint directly.
        safe = _PeakTriageRecompute(inner)
        safe._pt_depth += 1
        try:
            def run(*tensors):
                return safe._pt_call(*tensors, **kwargs)
            return checkpoint(run, *args, use_reentrant=False, preserve_rng_state=True, context_fn=context_fn)
        finally:
            safe._pt_depth -= 1


def apply_selective(model: nn.Module, path: str, save_set: str = "conv", plan=None) -> None:
    """Wrap `path` so its cheap operators are recomputed and its expensive ones kept.

    With `plan`, which operators are kept is decided per instance rather than per class -- the
    shape of decision MONeT's solver makes, replayed without its solver.
    """
    if save_set not in SAVE_SETS:
        raise ValueError(f"unknown save set {save_set!r}")
    inner = model.get_submodule(path)
    _no_inplace(inner)
    wrapper = SelectiveRecompute(inner, save_set, plan)
    replaced = 0
    for owner in list(model.modules()):
        if owner is wrapper:
            continue
        for key, child in list(owner._modules.items()):
            if child is inner:
                owner._modules[key] = wrapper
                replaced += 1
    if not replaced:
        raise ValueError(f"no reference to {path} found")
