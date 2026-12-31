"""Apply a checkpoint or a chunked checkpoint to a built model by module path, without editing source.

Used to measure and profile a rewrite the planner has only predicted: the same
state-safe recompute, and a batch-axis split
whose chunks are each checkpointed.
"""

import torch
import torch.utils.checkpoint

from peaktriage.strategy.recompute import _PeakTriageRecompute


class ChunkRecompute(torch.nn.Module):
    """Split tensor args along dim 0, checkpoint each chunk, concatenate the outputs.

    Arguments that are the same tensor stay the same chunk object, so a callee
    that branches on identity (MultiheadAttention with key is value) takes the
    same path on every chunk and in every recompute.
    """

    def __init__(self, inner, chunks):
        super().__init__()
        self._checkpoint_wrapped_module = inner
        self.chunks = int(chunks)

    def forward(self, *args, **kwargs):
        inner = self._checkpoint_wrapped_module
        b = next(a for a in args if torch.is_tensor(a)).shape[0]
        parts = {}
        for a in args:
            if torch.is_tensor(a) and a.shape[0] == b and id(a) not in parts:
                parts[id(a)] = a.chunk(self.chunks, 0)
        outs = []
        for i in range(len(next(iter(parts.values())))):
            call = [parts[id(a)][i] if torch.is_tensor(a) and id(a) in parts else a for a in args]

            def fn(*xs):
                return inner(*xs, **kwargs)
            outs.append(torch.utils.checkpoint.checkpoint(fn, *call, use_reentrant=False, preserve_rng_state=True)
                        if torch.is_grad_enabled() else fn(*call))
        first = outs[0]
        if torch.is_tensor(first):
            return torch.cat(outs, 0)
        if isinstance(first, tuple):
            return tuple(torch.cat([o[j] for o in outs], 0) if torch.is_tensor(first[j]) else first[j]
                         for j in range(len(first)))
        raise TypeError(f"cannot concatenate {type(first).__name__}")


def apply_action(model: torch.nn.Module, action: dict) -> None:
    """action: {"kind": "checkpoint"|"chunked"|"sac"|"output_act_norm"|"mask_act"|"index_pool"|"conv_cap",
               "path": "a.b.0", "chunks": n, "limit_mib": m}"""
    inner = model.get_submodule(action["path"])
    # not wrappers: the module keeps its identity, its parameter names and its hooks; only what
    # its backward keeps changes
    if action["kind"] == "output_act_norm":
        from peaktriage.strategy.output_act import apply_output_act
        apply_output_act(inner)
        return
    if action["kind"] == "mask_act":
        from peaktriage.strategy.mask_act import apply_mask_act
        apply_mask_act(inner)
        return
    if action["kind"] == "index_pool":
        from peaktriage.strategy.index_pool import apply_index_pool
        apply_index_pool(inner)
        return
    if action["kind"] == "sac":
        from peaktriage.strategy.selective_recompute import apply_selective
        # `plan` decides per operator instance instead of per operator class
        plan = action.get("plan")
        apply_selective(model, action["path"], action.get("save_set", "conv"),
                        plan=[tuple(x) for x in plan] if plan else None)
        return
    if action["kind"] == "conv_cap":
        from peaktriage.strategy.conv_algo import apply_conv_cap
        apply_conv_cap(inner, float(action.get("limit_mib", 64.0)))
        return
    if action["kind"] == "checkpoint":
        wrapper = _PeakTriageRecompute(inner)
    elif action["kind"] == "chunked":
        wrapper = ChunkRecompute(inner, action["chunks"])
    else:
        raise ValueError(f"unsupported runtime action: {action['kind']}")
    # Replace every reference, not only the one the path names: Enformer registers
    # `stem` both as model.stem and inside model._trunk, and its forward runs
    # _trunk. Swapping model.stem alone left the executed stem unwrapped.
    replaced = 0
    for owner in list(model.modules()):
        if owner is wrapper:
            continue
        for key, child in list(owner._modules.items()):
            if child is inner:
                owner._modules[key] = wrapper
                replaced += 1
    if not replaced:
        raise ValueError(f"no reference to {action['path']} found")
