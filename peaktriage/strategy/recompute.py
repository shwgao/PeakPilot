"""The recompute wrapper: a checkpoint that leaves running statistics where the original does.

`torch.utils.checkpoint` runs a region's forward a second time during backward.
Any module that writes to its own buffers during forward therefore writes twice
per step, and normalisation layers with running statistics are the case that
matters: on Enformer every scope worth recomputing outside the transformer
contains a BatchNorm1d, and the contract refuses each of them at L3 with
`running_mean` 90% away from the original's.

That refusal cost the whole model. The heavy scopes are the stem and the conv
tower, 29.4 GB of activations at the full 196,608-base sequence, and without
them the loop stops at 31.0 GB against a 20 GB budget. With them recomputed
soundly it reaches 19.2 GB at 1.13x the step time, verified to L4.

Two things had to be right, and each was found by measurement:

*   **The recompute must run the same graph.** An earlier version switched
    `track_running_stats` off for the second pass. That does not change the
    output -- training-mode normalisation uses batch statistics either way --
    but `F.batch_norm` then saved 25 tensors where the real pass saved 29, and
    non-reentrant checkpoint rejected the mismatch outright. So the second pass
    updates the statistics like any other, and they are put back afterwards.

*   **Putting them back has to happen in a `finally`.** With early stopping on,
    checkpoint raises out of the recompute as soon as every tensor it needs has
    been produced. A restore written after the call simply did not run, and
    `conv_tower.2.0.0.running_mean` ended the step 90% away -- the same
    signature as no fix at all.

Nothing in the ambient state distinguishes the two passes: grad mode and
`torch.autograd._is_checkpoint_valid()` read the same in both, measured on
torch 2.5.1. So the wrapper holds the flag itself. The real pass runs
synchronously inside `checkpoint()` with the depth counter raised; the
recompute happens later, from backward, with it clear.
"""

import torch
import torch.utils.checkpoint


class _PeakTriageRecompute(torch.nn.Module):
    """Recompute this module in backward, leaving its running statistics alone.

    Transparent when the scope holds no such statistics: the snapshot is empty
    and this is a plain `torch.utils.checkpoint` call.

    `_pt_recomputing` counts, across every instance, how many recomputes are in
    flight. Nesting one of these inside another is a real case -- once the peak
    moves into a scope's rebuild, the only thing left to make cheaper is inside
    that rebuild -- and without the counter the inner instance takes its
    snapshot during the OUTER's recompute, when the statistics have already been
    advanced a second time, and then restores that. Measured on Enformer:
    `stem.1.fn` inside `stem` reached 15796 MB and failed L3 on
    stem.1.fn.0.running_mean. Single-threaded by assumption, like the rest of
    the profiling path.
    """

    _pt_recomputing = 0

    def __init__(self, inner):
        super().__init__()
        # the name torch.distributed's checkpoint_wrapper uses, so parameter
        # paths stay recognisable to anything that reads them
        self._checkpoint_wrapped_module = inner
        self._pt_depth = 0
        self._pt_snap = []

    def _pt_stateful(self):
        return [m for m in self._checkpoint_wrapped_module.modules()
                if getattr(m, "track_running_stats", False)
                and getattr(m, "running_mean", None) is not None]

    def _pt_call(self, *args, **kwargs):
        if self._pt_depth > 0:
            # The real pass: let it update the statistics exactly as the
            # unmodified program does, then remember where it left them --
            # unless this "real" pass is itself part of somebody else's
            # recompute, in which case the statistics are already a step ahead
            # and the snapshot to keep is the one taken outside it.
            out = self._checkpoint_wrapped_module(*args, **kwargs)
            if _PeakTriageRecompute._pt_recomputing == 0:
                self._pt_snap = [
                    (m, m.running_mean.detach().clone(), m.running_var.detach().clone(),
                     None if m.num_batches_tracked is None
                     else m.num_batches_tracked.detach().clone())
                    for m in self._pt_stateful()]
            return out
        _PeakTriageRecompute._pt_recomputing += 1
        try:
            # The recompute, from backward. Same graph as the real pass, so the
            # statistics are updated a second time here and undone below.
            return self._checkpoint_wrapped_module(*args, **kwargs)
        finally:
            _PeakTriageRecompute._pt_recomputing -= 1
            # In a `finally`: with early stopping on, checkpoint raises out of
            # the recompute as soon as it has every tensor it needs, so a
            # restore placed after the call does not execute.
            with torch.no_grad():
                for m, mean, var, n in self._pt_snap:
                    m.running_mean.copy_(mean)
                    m.running_var.copy_(var)
                    if n is not None:
                        m.num_batches_tracked.copy_(n)

    def forward(self, *args, **kwargs):
        if not torch.is_grad_enabled():
            return self._checkpoint_wrapped_module(*args, **kwargs)
        self._pt_depth += 1
        try:
            return torch.utils.checkpoint.checkpoint(
                self._pt_call, *args, use_reentrant=False,
                preserve_rng_state=True, **kwargs)
        finally:
            self._pt_depth -= 1
