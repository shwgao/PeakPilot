"""Stage pick on the allocation-lifetime model.

Four steps, all on one recorded training step and its no-grad view
(`lifetime_model.LifetimeProfile`):

  cause    What the peak is made of at the event that sets it: resident state
           (there before the step), tensors autograd kept, transients of the
           innermost window around the event (a forward call, a scope's
           backward, or the loss), and the rest (outputs, gradients, inputs).
           Spike when the transient is at least 30% of the non-resident part,
           retention when at most 5%, mixed between.
  spikes   No-grad transients of at least `min_spike` MiB, at their most
           specific scope: a scope is dropped when a descendant reached the same
           no-grad peak. Each is scored in training semantics -- SDPA's
           predicted saving for attention scopes, and for every scope the
           kernel bound, the most a rewrite confined to it could remove -- and
           marked when its forward or its backward contains the training peak.
  kernels  Measured rewrites decide by step time. Measured faster and not
           failed: applied everywhere, before any stage. Measured slower: a
           candidate only when it touches the peak. Never measured: a probe,
           not a candidate. Failed correctness: blocked.
  cover    Stage k of x aims at target_k = peak0 - k/x (peak0 - budget). The
           pick is the set with the least estimated added time whose predicted
           peak meets the target, searched over single candidates, sibling
           stacks, and two greedy sets (gain per ms, gain), each also pruned of
           members it does not need. Granularity is not fixed up front: a container
           and its children are both candidates, and the greedy step may
           replace one with the other. A later stage keeps what earlier ones
           chose; it may rewrite one of those scopes again (2 chunks -> 4) or
           replace them with an ancestor, never with something finer.

Time is an estimate here: checkpoint adds the scope's forward time plus
`call_ms` per checkpoint call, a chunked one `call_ms` per piece, and a kernel
its measured step-time change. The first two are scaled by COST_SCALE, fitted on
88 measured stages: recomputing a scope
comes out cheaper than its profiled forward, splitting one dearer.
"""

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from peaktriage.plan.lifetime_model import LifetimeProfile

TOL_MIB = 1.0
# What a rewrite costs in step time against what the formula below charges it, fitted on 88 stages
# of 9 models. Recomputing
# a scope is consistently cheaper than the forward time profiled for it (per-model medians 0.45 to
# 0.98); splitting one along the batch is consistently dearer (0.99 on SAM, 2.4 on GPT2-large, 6.7
# on ClimaX) because the pieces use the GPU less well. Without these the planner reads a chunk as
# cheap and a recompute as dear, and picks the wrong one.
COST_SCALE = {"checkpoint": 0.65, "chunked": 2.4, "output_act_norm": 1.0, "mask_act": 1.0,
              "index_pool": 1.0, "conv_cap": 1.0, "sac": 1.0}   # only the first two have measured stages
SPIKE_SHARE, RETAIN_SHARE = 0.30, 0.05
BATCH_COUPLED = ("BatchNorm1d", "BatchNorm2d", "BatchNorm3d", "SyncBatchNorm")
# Normalizations whose input the backward can rebuild from their output. Not the same set:
# BATCH_COUPLED is about normalising over the batch axis, which is what makes `chunked` unsafe,
# while this is the arithmetic xhat = (y - bias) / weight, which holds wherever the affine
# parameters are elementwise. `norm_candidates` asked the first question and so offered
# output_act_norm on the CNNs and never on a LayerNorm: 595 to 2,356 MiB per model went
# unoffered on SAM, ClimaX, SimMIM, Enformer and Aurora.
RECOVERABLE_NORMS = BATCH_COUPLED + ("LayerNorm",)
# activations whose backward needs only the sign, and poolings that can keep their argmax
MASKABLE = ("ReLU", "LeakyReLU")
POOLABLE = ("MaxPool1d", "MaxPool2d", "MaxPool3d")
CONVOLUTIONS = ("Conv1d", "Conv2d", "Conv3d")
# cuDNN workspace caps to offer, MiB. Below ~1 GiB the algorithms left are much slower:
# VGG-16 measured 15,058 MiB / +17% at 2048 and 13,869 / +95% at 512.
CONV_CAPS = (2048.0, 1024.0, 512.0)
MODELLED_KERNELS = {"sdpa": "sdpa", "sdpa_no_weights": "sdpa"}
ATTENTION = re.compile(r"attention|attn|attend", re.I)


def _freeze(d: dict) -> tuple:
    """A hashable form of an action dict, lists and all (a per-operator plan is a list)."""
    def val(v):
        return tuple(val(x) for x in v) if isinstance(v, (list, tuple)) else v
    return tuple(sorted((k, val(v)) for k, v in d.items()))


def nested(p: str, q: str) -> bool:
    return p == q or not p or not q or p.startswith(q + ".") or q.startswith(p + ".")


def family_key(path: str) -> str:
    return re.sub(r"(?<=\.)\d+(?=\.|$)|^\d+(?=\.|$)", "*", path)


@dataclass(frozen=True)
class Candidate:
    label: str                       # checkpoint | chunked:n | sdpa | kernel:<variant>
    actions: tuple                   # ((kind, path, chunks, bias), ...)
    cost_ms: float
    notes: tuple = ()
    # extra fields the runtime needs that do not fit in a label: a per-operator plan, say.
    # Kept as pairs so the dataclass stays frozen and hashable.
    payload: tuple = ()

    @property
    def paths(self):
        return [a[1] for a in self.actions]

    KEEP = {"mask_act": 0.25, "index_pool": 0.25}

    def action_dicts(self):
        extra = {}
        if self.label.startswith("conv_cap:"):
            extra["limit_mib"] = float(self.label.split(":")[1])
        if self.label.startswith("sac:"):
            parts = self.label.split(":")
            extra["save_set"] = parts[1]
            if len(parts) > 2:
                extra["keep"] = float(parts[2])
        extra.update({k: (list(v) if isinstance(v, tuple) else v) for k, v in self.payload})
        return [{"kind": k, "path": p, "chunks": n, "bias": b,
                 **({"keep": Candidate.KEEP[k]} if k in Candidate.KEEP else {}), **extra}
                for k, p, n, b in self.actions]

    def conflicts(self, other: "Candidate") -> bool:
        return any(nested(p, q) for p in self.paths for q in other.paths)

    def row(self):
        return {"label": self.label, "paths": self.paths, "cost_ms": self.cost_ms, "notes": list(self.notes),
                "actions": self.action_dicts()}


@dataclass
class KernelRecord:
    variant: str
    paths: tuple
    gain_mib: Optional[float]
    extra_ms: Optional[float]
    correct: Optional[bool]          # True passed, False failed, None never confirmed
    sources: tuple = ()


# -- the peak -------------------------------------------------------------------

def _inside(prof: LifetimeProfile, path: str, t: float) -> Optional[str]:
    s = prof.scopes[path]
    if s.t_in <= t <= s.t_out:
        return "forward"
    if math.isfinite(s.t_r) and s.t_r <= t <= s.t_end:
        return "backward"
    return None


def peak_cause(prof: LifetimeProfile) -> dict:
    j = int(np.argmax(prof.live))
    t = float(prof.times[j])
    live = float(prof.live[j])
    phase = prof.phase_at(j)
    pre_freed = prof._sz[(prof._ia < 0) & (prof._if <= j)].sum() / (1024.0 ** 2)
    resident = prof.baseline - pre_freed
    alive = np.nonzero((prof._ia >= 0) & (prof._ia <= j) & (prof._if > j))[0]
    saved = set(prof.saved_blocks)
    kept = sum(prof.blocks[k].size for k in alive if k in saved) / (1024.0 ** 2)

    window = None
    fwd = [p for p, s in prof.scopes.items() if p and s.t_in <= t <= s.t_out]
    bwd = [p for p, s in prof.scopes.items() if p and math.isfinite(s.t_r) and s.t_r <= t <= s.t_end]
    if fwd:
        p = min(fwd, key=lambda q: prof.scopes[q].t_out - prof.scopes[q].t_in)
        window = {"kind": "forward", "path": p, "start": prof.scopes[p].t_in, "end": prof.scopes[p].t_out}
    elif bwd:
        p = min(bwd, key=lambda q: prof.scopes[q].t_end - prof.scopes[q].t_r)
        window = {"kind": "backward", "path": p, "start": prof.scopes[p].t_r, "end": prof.scopes[p].t_end}
    else:
        for name, a, b in prof.phases:
            if a <= t <= b:
                window = {"kind": "phase", "path": name, "start": a, "end": b}
    transient = 0.0
    if window is not None:
        transient = sum(prof.blocks[k].size for k in alive
                        if k not in saved and prof.blocks[k].t_alloc >= window["start"]
                        and prof.blocks[k].t_free <= window["end"]) / (1024.0 ** 2)
    active = max(live - resident, 1e-9)
    share = transient / active
    label = "spike" if share >= SPIKE_SHARE else "retention" if share <= RETAIN_SHARE else "mixed"
    return {"event": j, "phase": phase, "live_mib": live, "clean_peak_mib": prof.clean_peak,
            "resident_mib": resident, "saved_mib": kept, "transient_mib": transient,
            "other_mib": live - resident - kept - transient, "transient_share": share,
            "label": label, "window": window}


# -- candidates -----------------------------------------------------------------

class Planner:
    def __init__(self, prof: LifetimeProfile, timing: Dict[str, dict], kernels: Sequence[KernelRecord] = (),
                 bias: bool = False, call_ms: float = 1.0, chunks: Sequence[int] = (2, 4),
                 min_spike: float = 16.0, faster_ms: float = -1.0,
                 predict_mode: str = "lifetime", select: str = "least_time",
                 cost_model=None, flat_scopes: bool = False):
        """`predict_mode` and `select` exist for the ablations and change
        nothing at their defaults.

        predict_mode  "lifetime": the combined live-memory curve (Eq. plan-peak).
                      "additive": a set's peak is the base peak minus the SUM of each member's
                      own predicted saving -- what a planner that adds up isolated savings
                      believes. Single actions are predicted the same way in both modes.
        select        "least_time": the cover search of `cover` (singles, sibling stacks, two
                      greedy orders, pruning; pick the covering plan with the least added time).
                      "memory_first": one greedy pass that always adds the candidate with the
                      largest predicted saving until the target is met, no pruning, no time term,
                      no look-ahead to the budget.
        flat_scopes   the ablation of the tree's coverage structure (flat scopes): every scope is
                      an independent candidate. Two candidates whose scopes nest are incompatible
                      -- an enclosing rewrite does not replace the scopes it covers and a
                      decomposition does not replace a coarse one -- and the cover search builds
                      no sibling stacks. The grouped candidates (checkpoint_children,
                      checkpoint_depth) are withheld by the flow.
        """
        if predict_mode not in ("lifetime", "additive"):
            raise ValueError(f"predict_mode: {predict_mode}")
        if select not in ("least_time", "memory_first"):
            raise ValueError(f"select: {select}")
        self.prof, self.timing, self.kernels = prof, timing, list(kernels)
        self.bias, self.call_ms, self.chunks = bias, call_ms, tuple(chunks)
        self.min_spike, self.faster_ms = min_spike, faster_ms
        self.predict_mode, self.select = predict_mode, select
        self.flat_scopes = bool(flat_scopes)
        self.cause = peak_cause(prof)
        self.t_peak = float(prof.times[self.cause["event"]])
        self._cache: Dict[frozenset, dict] = {}
        # `plan.cost_model.CostModel`, or None to charge COST_SCALE everywhere as before
        self.cost_model = cost_model

    # facts about a scope
    def forward_ms(self, path) -> Optional[float]:
        v = (self.timing.get(path) or {}).get("forward_ms")
        return None if v is None else float(v)

    def scale(self, kind: str, path: str = "") -> float:
        """Added step time per profiled forward millisecond, for this strategy at this scope.

        Measured for this family on this GPU where `plan.measure_cost` has run, and the
        fitted constant otherwise. Charging one constant per kind is what made the planner rank
        a selective recompute below a checkpoint on ClimaX, where the two measure 0.055 and 0.932.
        """
        if self.cost_model is not None and path:
            return self.cost_model.scale(kind, path)
        return COST_SCALE.get(kind, COST_SCALE.get(kind.split(":")[0], 1.0))

    def subtree_names(self, path) -> List[str]:
        return [n for p, n in self.prof.names.items() if p == path or p.startswith(path + ".")]

    def touches_peak(self, paths: Iterable[str]) -> bool:
        return any(p in self.prof.scopes and _inside(self.prof, p, self.t_peak) for p in paths)

    # prediction with a cache over sets of actions
    def predict(self, actions: Sequence, detail: bool = False) -> dict:
        """`actions` are the dicts a Candidate reports, or the bare (kind, path, chunks, bias).

        The bare form rebuilt the dict from four fields and dropped everything else -- so every
        `sac` candidate was scored at the default keep of 0.75 whatever the block probe measured
        (0.833 and 0.667 both came out at 11,427 MiB, exactly 0.25 of the scope), every
        `conv_cap` at a 64 MiB workspace instead of its own 512 or 2048, and the substitutions
        at no shrink at all. The cache key had the same four fields, so those candidates also
        collided with each other in it.
        """
        dicts = [a if isinstance(a, dict) else {"kind": a[0], "path": a[1], "chunks": a[2], "bias": a[3]}
                 for a in actions]
        key = frozenset(_freeze(d) for d in dicts)
        hit = self._cache.get(key)
        if hit is not None and (hit.get("by_phase_mib") or not detail):
            return hit
        problems = self.prof.check(dicts)
        if problems:
            out = {"valid": False, "problems": problems}
        elif self.predict_mode == "additive" and len(dicts) > 1:
            out = self._predict_additive(dicts)
        else:
            out = self.prof.combine([self.prof.effect(a) for a in dicts], detail=detail)
        self._cache[key] = out
        return out

    def floor_after(self, actions: Sequence) -> dict:
        """The recompute floor a plan would leave behind (LifetimeProfile.floor_after)."""
        dicts = [a if isinstance(a, dict) else {"kind": a[0], "path": a[1], "chunks": a[2], "bias": a[3]}
                 for a in actions]
        key = ("floor", frozenset(_freeze(d) for d in dicts))
        hit = self._cache.get(key)
        if hit is None:
            hit = self._cache[key] = self.prof.floor_after(dicts)
        return hit

    def _predict_additive(self, dicts: Sequence[dict]) -> dict:
        """Ablation: the base peak minus the sum of every member's own saving.

        Each member's saving is what the lifetime model predicts for that action alone, so the
        only thing this drops is the interaction between members: overlapping lifetimes, a
        rebuild transient that becomes the new peak, an input kept alive for a recompute. The
        sum is clipped at zero saving from below (a member can only help) and the result never
        goes below the resident state, which no activation rewrite can remove."""
        singles = [self.predict((d,), detail=True) for d in dicts]
        saving = sum(max(0.0, r.get("predicted_saving_mib") or 0.0) for r in singles)
        floor = float(self.cause["resident_mib"])
        peak = max(floor, self.prof.clean_peak - saving)
        return {"valid": True, "predicted_peak_mib": peak, "predicted_saving_mib": self.prof.clean_peak - peak,
                "binding": {"kind": "additive", "members": len(dicts)}, "by_phase_mib": {},
                "assumptions": sorted({x for r in singles for x in (r.get("assumptions") or [])}
                                      | {"additive_savings"})}

    def peak_of(self, cands: Sequence[Candidate], base: Sequence[tuple] = ()) -> float:
        acts = list(base) + [a for c in cands for a in c.action_dicts()]
        r = self.predict(acts)
        return r["predicted_peak_mib"] if r["valid"] else math.inf

    # checkpoint and chunked checkpoint
    def checkpoint_candidates(self) -> List[dict]:
        rows = []
        for path, s in sorted(self.prof.scopes.items()):
            if not path:
                continue
            ms = self.forward_ms(path)
            names = self.subtree_names(path)
            blockers, notes = [], []
            if s.retained <= TOL_MIB:
                blockers.append("nothing_kept_for_backward")
            if ms is None:
                blockers.append("no_forward_time")
            if s.growth_nograd is None:
                notes.append("no_nograd_view")
            if any(n in BATCH_COUPLED for n in names):
                notes.append("batchnorm_inside:state_safe_recompute")
            base_cost = self.scale("checkpoint", path) * ((ms or 0.0) + self.call_ms)
            rows.append({"candidate": Candidate("checkpoint", (("checkpoint", path, 1, False),), base_cost,
                                                tuple(notes)), "blockers": blockers})
            rng = (self.timing.get(path) or {}).get("rng_draws", -1)
            for n in self.chunks:
                cb = list(blockers)
                if any(nm in BATCH_COUPLED for nm in names):
                    cb.append("batch_coupled:batchnorm")
                if rng is None or rng < 0:
                    cb.append("rng_unknown")
                elif rng > 0:
                    cb.append("consumes_rng")
                if s.batch0 < n:
                    cb.append("batch_too_small_or_unknown")
                rows.append({"candidate": Candidate(f"chunked:{n}", (("chunked", path, n, False),),
                                                    self.scale(f"chunked:{n}", path) * ((ms or 0.0) + self.call_ms * n),
                                                    tuple(notes + ["chunk_output_concat_unverified"])),
                             "blockers": cb})
        return rows

    def split_candidates(self) -> List[dict]:
        """Checkpoint every child of a scope, as one candidate.

        A stage that meets its target with the whole of `layer1` is cheaper by the time model
        (one recompute call instead of three), but in the backward that whole layer comes back
        at once: on ResNet-50 that transient is 6.7 GB and sets a floor the later stages cannot
        get under, because a member an earlier stage applied is never replaced by a finer one.
        Offering the decomposition as a single candidate gives the search the choice, and
        _merge lets it take the place of the coarse member it decomposes.
        """
        rows = []
        for path, s in sorted(self.prof.scopes.items()):
            if not path:
                continue
            kids = [q for q in self.prof.scopes
                    if q.startswith(path + ".") and "." not in q[len(path) + 1:]]
            kids = [q for q in kids if self.prof.scopes[q].retained > TOL_MIB and self.forward_ms(q) is not None]
            if len(kids) < 2:
                continue
            cost = sum(self.scale("checkpoint", q) * ((self.forward_ms(q) or 0.0) + self.call_ms) for q in kids)
            rows.append({"candidate": Candidate(f"checkpoint_children:{len(kids)}",
                                                tuple(("checkpoint", q, 1, False) for q in sorted(kids)),
                                                cost, (f"decomposes:{path}",)),
                         "parent": path, "blockers": []})
        return rows

    def uniform_candidates(self, max_depth: int = 3) -> List[dict]:
        """Checkpoint every scope at one depth, as one candidate.

        On ResNet-50 the search stalls at 8,416 MiB on a plateau: from a plan that checkpoints
        the whole of layer1, splitting layer1 alone is worse (9,455 -- three kept boundaries
        instead of one), and adding layer3's or layer4's blocks alone changes nothing, because
        the peak is layer1's recompute. Only the two together are better (6,391), and a search
        that adds one member at a time never sees it. One candidate per depth puts that move
        within reach.
        """
        by_depth = defaultdict(list)
        for path, s in self.prof.scopes.items():
            if not path or path.count(".") + 1 > max_depth:
                continue
            if s.retained > TOL_MIB and self.forward_ms(path) is not None:
                by_depth[path.count(".") + 1].append(path)
        rows = []
        for depth, paths in sorted(by_depth.items()):
            paths = sorted(p for p in paths if not any(nested(p, q) and p != q for q in paths))
            if len(paths) < 2:
                continue
            cost = sum(self.scale("checkpoint", p) * ((self.forward_ms(p) or 0.0) + self.call_ms) for p in paths)
            rows.append({"candidate": Candidate(f"checkpoint_depth{depth}:{len(paths)}",
                                                tuple(("checkpoint", p, 1, False) for p in paths),
                                                cost, (f"uniform_depth:{depth}",)),
                         "depth": depth, "blockers": []})
        return rows

    def norm_candidates(self) -> List[dict]:
        """Normalizations that can back-propagate from their output.

        Worth doing only where the module is the only keeper of the tensor (otherwise freeing it
        changes nothing) and where its output is kept for backward anyway (otherwise the rewrite
        has to keep the output itself and trades one tensor for another of the same size).
        """
        rows = []
        for path, s in sorted(self.prof.scopes.items()):
            if s.name not in RECOVERABLE_NORMS:
                continue
            freed = sum(self.prof.blocks[k].size for k in s.packed_only_here) / (1024 ** 2)
            blockers = []
            if freed <= TOL_MIB:
                blockers.append("nothing_kept_only_here")
            if not s.output_kept:
                blockers.append("output_not_kept_by_others")
            if s.output_clobbered:
                # the output is kept, but an in-place operator downstream has written over it --
                # ResNet's `relu(inplace=True)` over the BatchNorm it follows. The backward would
                # need the value that buffer no longer holds. MONeT pays for this by forcing that
                # ReLU out of place, and its own solution shows the price: all 23 of its
                # out-of-place ReLUs sit behind an OutputActBatchNorm, and the extra tensor they
                # cost cancels the one the substitution frees (block probe: 0 MiB, +17 ms).
                blockers.append("output_overwritten_in_place")
            ms = self.forward_ms(path)
            # For a BatchNorm: one more pass over the input in the forward (the statistics, which
            # the module computes but does not hand out) and one rebuild of it in the backward.
            # A LayerNorm pays only the rebuild -- `torch.native_layer_norm` is what F.layer_norm
            # already calls and it returns mean and rstd, so the forward is unchanged. The
            # module's own forward time is the closest measured proxy for a pass either way.
            passes = 2.0 if s.name in BATCH_COUPLED else 1.0
            cost = self.scale("output_act_norm", path) * (passes * (ms or 0.0) + self.call_ms)
            rows.append({"candidate": Candidate("output_act_norm", (("output_act_norm", path, 1, False),),
                                                cost, ("rebuilds_input_in_backward",)),
                         "blockers": blockers, "frees_mib": freed})
        return rows

    # measured kernels
    def sac_candidates(self, save_set: str = "conv", probe: Optional[Dict[str, float]] = None) -> List[dict]:
        """Recompute a scope's cheap operators, keep its expensive ones.

        Offered where the scope keeps tensors from both kinds of operator, since that is where
        the choice exists: keeping the convolutions and redoing the normalizations and
        activations is the middle point between leaving a scope alone and checkpointing it whole.
        """
        from peaktriage.strategy.selective_recompute import SAVE_CLASSES
        keep_classes = SAVE_CLASSES[save_set]
        rows = []
        for path, s in sorted(self.prof.scopes.items()):
            if not path:
                continue
            packed = self.prof.scope_packed(path)
            if not packed:
                continue
            redone, kept = [], []
            for k in packed:
                # what an expensive operator produced stays; the rest is recomputed
                (kept if self.prof.names.get(self.prof.producer(k), "") in keep_classes else redone).append(k)
            if not redone or not kept:
                continue                      # nothing to choose between
            frees = sum(self.prof.blocks[k].size for k in redone) / (1024 ** 2)
            # only the recomputed operators run again, so only their forward time is charged
            ms = sum(self.forward_ms(q) or 0.0 for q in self.prof.scopes
                     if q.startswith(path + ".") and self.prof.names.get(q, "") not in keep_classes
                     and not any(r.startswith(q + ".") for r in self.prof.scopes))
            # how much of what this scope keeps survives: measured by the block probe on one
            # member of this family, or the ResNet-50 measurement (0.83) when no probe was run
            ratio = (probe or {}).get(family_key(path), 0.83)
            # `frees` above is a guess from the profile -- which block some operator produced --
            # and it reads a Conv->BatchNorm downsample wrong: the normalization's saved input IS
            # the convolution's output, so recomputing it gives nothing back, and the probe
            # measures ratio 1.000 where the guess claims 564 MiB. The model believes the probe,
            # so report what the model believes and block the candidates it says are empty.
            frees_probe = max(0.0, 1.0 - ratio) * s.retained
            blockers = [] if frees > TOL_MIB else ["nothing_recomputed"]
            if frees_probe <= TOL_MIB:
                blockers.append("probe_frees_nothing")
            rows.append({"candidate": Candidate(f"sac:{save_set}:{ratio:.3f}", (("sac", path, 1, False),),
                                                self.scale("sac", path) * (ms + self.call_ms),
                                                (f"keeps:{save_set}", f"probe_ratio:{ratio:.3f}")),
                         "blockers": blockers, "frees_mib": frees_probe, "frees_mib_profile": frees,
                         "save_set": save_set, "keep": ratio})
        return rows

    def swap_candidates(self) -> List[dict]:
        """Modules that can keep something smaller than the tensor they keep now.

        mask_act    a sign mask instead of a piecewise-linear activation's tensor
        index_pool  a max pooling's argmax instead of its input

        Both are exact and both only pay where this module is the tensor's one keeper, which is
        what Scope.packed_only_here records. An in-place activation is skipped: it writes into
        its input's buffer, so there is nothing of its own to shrink.
        """
        from peaktriage.strategy.index_pool import KEEP_FRACTION as POOL_KEEP
        from peaktriage.strategy.mask_act import KEEP_FRACTION as MASK_KEEP
        rows = []
        for path, s in sorted(self.prof.scopes.items()):
            if s.name in MASKABLE:
                kind, keep = "mask_act", MASK_KEEP
            elif s.name in POOLABLE:
                kind, keep = "index_pool", POOL_KEEP
            else:
                continue
            frees = sum(self.prof.blocks[k].size for k in s.packed_only_here) / (1024 ** 2) * (1.0 - keep)
            blockers = [] if frees > TOL_MIB else ["nothing_kept_only_here"]
            ms = self.forward_ms(path)
            cost = self.scale(kind, path) * ((ms or 0.0) + self.call_ms)
            rows.append({"candidate": Candidate(kind, ((kind, path, 1, False),), cost, (f"keep:{keep:g}",)),
                         "blockers": blockers, "frees_mib": frees, "keep": keep})
        return rows

    def conv_cap_candidates(self) -> List[dict]:
        """Convolutions whose cuDNN workspace is worth capping, one candidate per cap.

        PyTorch takes whatever workspace the fastest algorithm wants; on VGG-16 one backward
        call takes 9,703 MiB. A cap is only offered where the profile shows a transient above it
        inside the convolution's own window, and the cost rises as the cap falls.
        """
        rows = []
        for path, s in sorted(self.prof.scopes.items()):
            if s.name not in CONVOLUTIONS:
                continue
            inside = ((self.prof._ta >= s.t_in) & (self.prof._ta <= s.t_out) & (self.prof._tf <= s.t_out))
            t_r, t_end = self.prof.backward_window(path)
            if math.isfinite(t_r):
                inside |= ((self.prof._ta >= t_r) & (self.prof._ta <= t_end) & (self.prof._tf <= t_end))
            sizes = [self.prof.blocks[k].size / (1024 ** 2) for k in np.nonzero(inside)[0].tolist()]
            largest = max(sizes, default=0.0)
            ms = self.forward_ms(path)
            for cap in CONV_CAPS:
                if largest <= cap + TOL_MIB:
                    continue
                # the tighter the cap, the slower the algorithms left; one measured sweep, no fit
                factor = min(4.0, max(0.5, 2048.0 / cap))
                cost = self.scale("conv_cap", path) * factor * ((ms or 0.0) + self.call_ms)
                rows.append({"candidate": Candidate(f"conv_cap:{cap:g}", (("conv_cap", path, 1, False),), cost,
                                                    (f"limit_mib:{cap:g}", "cost_not_calibrated")),
                             "blockers": [], "largest_transient_mib": largest, "limit_mib": cap})
        return rows

    def kernel_decisions(self) -> List[dict]:
        rows = []
        for r in self.kernels:
            at_peak = self.touches_peak(r.paths)
            modelled = MODELLED_KERNELS.get(r.variant)
            if modelled and any(p not in self.prof.scopes for p in r.paths):
                modelled = None
            if r.correct is False:
                decision = "blocked:correctness_failed"
            elif r.extra_ms is None:
                decision = "probe:time_unknown"
            elif r.extra_ms <= self.faster_ms:
                decision = "free:faster"
            elif at_peak:
                decision = "candidate:slower_at_peak"
            else:
                decision = "skip:slower_not_at_peak"
            pred = None
            if modelled:
                acts = tuple((modelled, p, 1, self.bias) for p in r.paths)
                pr = self.predict(acts)
                pred = pr.get("predicted_saving_mib") if pr["valid"] else None
            rows.append({"record": r, "decision": decision, "at_peak": at_peak, "modelled": bool(modelled),
                         "predicted_saving_mib": pred,
                         "notes": ["correctness_unconfirmed"] if r.correct is None else []})
        return rows

    def free_kernels(self, decisions: List[dict]) -> dict:
        """Faster kernels, one variant per scope: the record saving the most time goes first."""
        taken, applied, skipped = {}, [], []
        for d in sorted((d for d in decisions if d["decision"] == "free:faster"),
                        key=lambda d: (d["record"].extra_ms, -len(d["record"].paths))):
            r = d["record"]
            clash = [p for p in r.paths if any(nested(p, q) for q in taken)]
            if clash:
                same = all(taken.get(q) == r.variant for p in clash for q in taken if nested(p, q))
                skipped.append({**d, "why": "covered_by_same_variant" if same else
                                f"scope_already_rewritten_by:{taken[next(q for q in taken if nested(clash[0], q))]}"})
                continue
            for p in r.paths:
                taken[p] = r.variant
            applied.append(d)
        base = tuple((MODELLED_KERNELS[d["record"].variant], p, 1, self.bias)
                     for d in applied if d["modelled"] for p in d["record"].paths)
        return {"applied": applied, "skipped": skipped, "base": base,
                "unmodelled_paths": sorted(p for d in applied if not d["modelled"] for p in d["record"].paths)}

    def kernel_candidates(self, decisions: List[dict]) -> List[Candidate]:
        out = []
        for d in decisions:
            r = d["record"]
            if d["decision"] == "candidate:slower_at_peak" and d["modelled"]:
                out.append(Candidate(f"kernel:{r.variant}",
                                     tuple((MODELLED_KERNELS[r.variant], p, 1, self.bias) for p in r.paths),
                                     float(r.extra_ms), tuple(d["notes"])))
        return out

    # no-grad spikes
    def spikes(self, decisions: List[dict]) -> List[dict]:
        prof = self.prof
        spiky = {p: s for p, s in prof.scopes.items()
                 if p and s.spike_nograd is not None and s.spike_nograd >= self.min_spike}
        rows, fams = [], {}
        root = prof.scopes.get("")
        span = (root.t_out - root.t_in) if root else 0.0
        for path, s in sorted(spiky.items()):
            if root and s.t_out - s.t_in >= 0.9 * span:
                continue                                  # the whole program (Enformer's _trunk)
            tol = max(TOL_MIB, 1e-3 * (s.peak_nograd or 0.0))
            if any(q != path and q.startswith(path + ".") and (t.peak_nograd or 0.0) >= (s.peak_nograd or 0.0) - tol
                   for q, t in spiky.items()):
                continue
            bound = self.predict((("kernel_bound", path, 1, False),))
            attention = bool(ATTENTION.search(s.name) and "pool" not in s.name.lower() and s.attention_sizes)
            sdpa = self.predict((("sdpa", path, 1, self.bias),)) if attention else None
            recs = [d for d in decisions if path in d["record"].paths]
            rows.append({"paths": [path], "name": s.name, "family": family_key(path),
                         "spike_nograd_mib": s.spike_nograd, "training_growth_mib": s.growth_train,
                         "retained_mib": s.retained, "touches_peak": bool(_inside(prof, path, self.t_peak)),
                         "where_at_peak": _inside(prof, path, self.t_peak),
                         "bound_saving_mib": bound.get("predicted_saving_mib") if bound["valid"] else None,
                         "attention": attention,
                         "sdpa_saving_mib": (sdpa.get("predicted_saving_mib") if sdpa and sdpa["valid"] else None),
                         "forward_ms": self.forward_ms(path),
                         "measured": [{"variant": d["record"].variant, "paths": list(d["record"].paths),
                                       "gain_mib": d["record"].gain_mib, "extra_ms": d["record"].extra_ms,
                                       "correct": d["record"].correct, "decision": d["decision"]} for d in recs],
                         "status": ("measured" if recs else "probe")})
            fams.setdefault((family_key(path), s.name), []).append(path)
        for (fam, name), paths in sorted(fams.items()):
            if len(paths) < 2:
                continue
            bound = self.predict(tuple(("kernel_bound", p, 1, False) for p in paths))
            attention = all(r["attention"] for r in rows if r["paths"][0] in paths)
            sdpa = self.predict(tuple(("sdpa", p, 1, self.bias) for p in paths)) if attention else None
            rows.append({"paths": paths, "name": name, "family": fam, "kind": "family",
                         "spike_nograd_mib": max(prof.scopes[p].spike_nograd for p in paths),
                         "touches_peak": self.touches_peak(paths),
                         "bound_saving_mib": bound.get("predicted_saving_mib") if bound["valid"] else None,
                         "attention": attention,
                         "sdpa_saving_mib": (sdpa.get("predicted_saving_mib") if sdpa and sdpa["valid"] else None),
                         "forward_ms": sum(self.forward_ms(p) or 0.0 for p in paths), "status": "family"})
        rows.sort(key=lambda r: (not r["touches_peak"], -(r["bound_saving_mib"] or -math.inf)))
        return rows

    # -- cover search -----------------------------------------------------------
    def _cost(self, cands):
        return sum(c.cost_ms for c in cands)

    @staticmethod
    def _merge(chosen, c, locked=()):
        """`chosen` with `c` in it. c replaces members it nests with. A member an
        earlier stage applied is replaced only by a rewrite that covers it: the
        same scope again (2 chunks -> 4), or an ancestor (children unwrapped, the
        parent wrapped once) -- never by a finer one, which would give back
        what that stage removed."""
        out = []
        splits = c.label.startswith(("checkpoint_children", "checkpoint_depth"))
        for x in chosen:
            if x.conflicts(c):
                covered = all(any(p == q or p.startswith(q + ".") for q in c.paths if q) for p in x.paths)
                # a decomposition of x is the one finer rewrite allowed to take its place: it
                # keeps every scope x covered, one call at a time instead of all at once
                decomposes = splits and all(any(q == p or q.startswith(p + ".") for q in c.paths) for p in x.paths)
                if x in locked and not (covered or decomposes):
                    return None
                continue
            out.append(x)
        return out + [c]

    def _join(self, chosen, c, locked=()):
        """`_merge` under this planner's scope policy. With flat scopes a candidate that overlaps a
        member on a DIFFERENT scope cannot join the set at all; re-parameterising the same scope
        (2 chunks -> 4) is not a tree relationship and stays allowed."""
        if self.flat_scopes:
            for x in chosen:
                if x.conflicts(c) and set(x.paths) != set(c.paths):
                    return None
        return self._merge(chosen, c, locked)

    def _greedy(self, target, base, cands, order, locked=(), max_set=64, record=None):
        """Add candidates one at a time until the target is met.

        `record` is called with the set after every step. The steps matter as much as the answer:
        the last one meets the target, but the one before it can be most of the saving at a
        fraction of the time, and `shortlist` measures those rather than assume the estimate was
        right about which side of the target they fall on.
        """
        chosen: List[Candidate] = list(locked)
        cur = self.peak_of(chosen, base)
        for _ in range(4 * max_set):
            if cur <= target + TOL_MIB or len(chosen) >= max_set + len(locked):
                break
            best = None
            for c in cands:
                if c in chosen:
                    continue
                trial = self._join(chosen, c, locked)
                if trial is None:
                    continue
                p = self.peak_of(trial, base)
                gain = cur - max(p, target)
                if gain <= TOL_MIB:
                    continue
                dms = self._cost(trial) - self._cost(chosen)
                key = (gain / max(dms, 1e-2), gain) if order == "ratio" else (gain, -dms)
                if best is None or key > best[0]:
                    best = (key, trial, p)
            if best is None:
                break
            chosen, cur = best[1], best[2]
            if record is not None:
                record(list(chosen))
        return chosen

    def _best_step(self, cands, chosen, locked, base, cur, min_gain=TOL_MIB):
        """The single candidate with the largest predicted saving per estimated millisecond."""
        best = None
        for c in cands:
            if c in chosen:
                continue
            trial = self._join(chosen, c, locked)
            if trial is None:
                continue
            p = self.peak_of(trial, base)
            gain = cur - p
            if gain < min_gain:
                continue
            dms = self._cost(trial) - self._cost(chosen)
            key = (gain / max(dms, 1e-2), gain, -len(trial))
            if best is None or key > best[0]:
                best = (key, trial, p, gain, dms)
        return best

    def _best_pair(self, cands, chosen, locked, base, cur, top=6):
        """A plateau breaker: when no single candidate lowers the peak, the peak binds in one
        phase while another phase sits just below it, and two candidates that each lower a
        different phase are needed together (ClimaX: chunking the aggregation attention lowers
        the forward, a block checkpoint the backward). The candidates that reduce any phase's
        peak the most are paired, and the pair with the best saving per millisecond is taken."""
        acts = tuple(base) + tuple(a for c in chosen for a in c.action_dicts())
        here = self.predict(acts, detail=True).get("by_phase_mib") or {}
        scored = []
        for c in cands:
            if c in chosen:
                continue
            trial = self._join(chosen, c, locked)
            if trial is None:
                continue
            by = self.predict(tuple(base) + tuple(a for x in trial for a in x.action_dicts()), detail=True).get("by_phase_mib") or {}
            drop = max((here.get(ph, 0.0) - by.get(ph, 0.0) for ph in here), default=0.0)
            if drop > TOL_MIB:
                scored.append((drop, c))
        scored.sort(key=lambda t: -t[0])
        pool = [c for _, c in scored[:top]]
        best = None
        for i, c1 in enumerate(pool):
            for c2 in pool[i + 1:]:
                t1 = self._join(chosen, c1, locked)
                trial = self._join(t1, c2, locked) if t1 is not None else None
                if trial is None:
                    continue
                p = self.peak_of(trial, base)
                gain = cur - p
                if gain < TOL_MIB:
                    continue
                dms = self._cost(trial) - self._cost(chosen)
                key = (gain / max(dms, 1e-2), gain)
                if best is None or key > best[0]:
                    best = (key, trial, p, gain, dms)
        return best

    def descend(self, cands: Sequence[Candidate], base: Sequence[tuple] = (), locked: Sequence[Candidate] = (),
                eps_mib: float = 64.0, cost_cap_ms_per_gib: Optional[float] = None, max_steps: int = 32,
                measured_peak: Optional[float] = None) -> dict:
        """The predicted ladder without a budget (see docs/REPRODUCING.md).

        From `locked` (the plan accepted so far), a rung accumulates greedy steps -- each the
        candidate with the largest predicted saving per estimated millisecond, replacing members
        as the merge rule allows -- until the rung saves `eps_mib`; when no single step lowers
        the peak, a pair of per-phase reducers is tried. Rungs are produced until no rung of
        `eps_mib` can be built (S1) or the next rung costs more than `cost_cap_ms_per_gib` per
        GiB (S3). Each rung is a full plan; the flow measures and checks one rung at a time and
        re-plans from what it accepted.
        """
        chosen = list(locked)
        cur = self.peak_of(chosen, base)
        # the first rung is judged against what the current program MEASURES, not against the
        # model's own idea of it: after three selective-checkpoint rungs on ClimaX the model sat
        # 1,400 MiB above the measured peak, and every further proposal "saved" that offset
        if measured_peak is not None:
            cur = min(cur, measured_peak)
        rungs = []
        for _ in range(max_steps):
            start_plan, start_peak = chosen, cur
            steps = []
            while cur > start_peak - eps_mib:
                best = self._best_step(cands, chosen, locked, base, cur) or self._best_pair(cands, chosen, locked, base, cur)
                if best is None:
                    break
                _, trial, p, gain, dms = best
                gain = cur - p
                steps.append({"added": [c for c in trial if c not in chosen], "dropped": [c for c in chosen if c not in trial],
                              "peak": p, "gain_mib": gain, "added_ms": dms})
                chosen, cur = trial, p
            if cur > start_peak - eps_mib:
                return {"rungs": rungs, "stop": "no_candidate_saves_eps", "peak": start_peak,
                        "partial": [{"peak": st["peak"], "added": [(c.label, c.paths[0]) for c in st["added"]]} for st in steps]}
            gain = start_peak - cur
            dms = self._cost(chosen) - self._cost(start_plan)
            if cost_cap_ms_per_gib is not None and dms / max(gain / 1024.0, 1e-6) > cost_cap_ms_per_gib:
                return {"rungs": rungs, "stop": "cost_cap", "peak": start_peak,
                        "next": {"added": [c.row() for c in chosen if c not in start_plan], "gain_mib": gain, "added_ms": dms}}
            rungs.append({"members": list(chosen), "peak": cur, "gain_mib": gain, "added_ms": dms, "cost_ms": self._cost(chosen),
                          "steps": len(steps), "added": [c for c in chosen if c not in start_plan],
                          "dropped": [c for c in start_plan if c not in chosen]})
        return {"rungs": rungs, "stop": "max_steps", "peak": cur}

    def _prune(self, target, base, chosen):
        """Drop members, most expensive first, while the plan still meets the
        target -- or, short of it, while its peak does not rise. An earlier
        stage's member goes too once later members made it idle: the peak it
        lowered stays lowered."""
        limit = max(target, self.peak_of(chosen, base)) + TOL_MIB
        for c in sorted(chosen, key=lambda c: -c.cost_ms):
            trial = [x for x in chosen if x is not c]
            if trial and self.peak_of(trial, base) <= limit:
                chosen = trial
        return chosen

    def _stacks(self, cands):
        if self.flat_scopes:
            return {}                                    # no sibling grouping
        by_parent = {}
        for c in cands:
            if c.label != "checkpoint" or "." not in c.paths[0]:
                continue
            p = c.paths[0]
            if not any(q.startswith(p + ".") for q in self.prof.names):
                continue                                  # leaves are not blocks
            by_parent.setdefault((p.rsplit(".", 1)[0], self.prof.names.get(p)), []).append(c)
        return {k: v for k, v in by_parent.items() if len(v) >= 2}

    def cover(self, target: float, base: Sequence[tuple], cands: Sequence[Candidate],
              locked: Sequence[Candidate] = (), collect_slack: float = 0.0) -> dict:
        """Plans that keep `locked` (an earlier stage's rewrites) and meet `target`.

        `collect_slack` only widens what gets RECORDED in `tried`: a single candidate the estimate
        puts just over the target is kept for `shortlist` to measure. What counts as covering, and
        so what `pick` may be, is still the target itself.
        """
        locked = list(locked)
        start = self.peak_of(locked, base)
        results = []

        def add(source, members):
            if members is None or members == locked:
                return
            peak = self.peak_of(members, base)
            results.append({"source": source, "members": list(members), "peak": peak,
                            "cost_ms": self._cost(members) - self._cost(locked),
                            "covers": peak <= target + TOL_MIB})

        if self.select == "memory_first":
            # Ablation: the same pool and the same predictor, but the plan is built
            # by one greedy pass that takes the largest predicted saving at every step. No
            # alternatives are compared, nothing is pruned, and time never enters the choice.
            chosen = self._greedy(target, base, cands, "mass", locked)
            add("greedy_mass", chosen)
            covering = [r for r in results if r["covers"]]
            if covering:
                return {"start_peak": start, "target": target, "pick": covering[0],
                        "rule": "memory_first:meets_target", "tried": results}
            better = [r for r in results if r["peak"] < start - TOL_MIB]
            return {"start_peak": start, "target": target, "pick": better[0] if better else None,
                    "rule": "short_of_target:lowest_peak" if better else "short_of_target:nothing_lowers_the_peak",
                    "tried": results}

        merged = [(c, self._join(locked, c, locked)) for c in cands]
        merged = [(c, m) for c, m in merged if m is not None]
        merged.sort(key=lambda cm: self.peak_of(cm[1], base))
        for c, m in merged:
            if self.peak_of(m, base) <= target + collect_slack + TOL_MIB:
                add("single", m)
        if merged:
            add("best_single", merged[0][1])
        for (parent, name), blocks in sorted(self._stacks(cands).items()):
            order = sorted(blocks, key=lambda c: (self.peak_of([c], base), c.paths[0]))
            members = list(locked)
            for c in order:
                members = self._join(members, c, locked)
                if members is None:
                    break
                add(f"stack:{parent}", members)
                if results[-1]["covers"]:
                    break
        for order in ("ratio", "mass"):
            steps = []
            chosen = self._greedy(target, base, cands, order, locked, record=steps.append)
            for i, members in enumerate(steps[:-1]):
                add(f"greedy_{order}[{i + 1}]", members)
            add(f"greedy_{order}", chosen)
        for r in list(results):
            pruned = self._prune(target, base, r["members"])
            if len(pruned) < len(r["members"]):
                add(f"{r['source']}_pruned", pruned)
        covering = [r for r in results if r["covers"]]
        if covering:
            pick = min(covering, key=lambda r: (r["cost_ms"], len(r["members"]), r["source"]))
            rule = "meets_target_at_least_time"
        else:
            better = [r for r in results if r["peak"] < start - TOL_MIB]
            pick = min(better, key=lambda r: (round(r["peak"]), r["cost_ms"], len(r["members"]))) if better else None
            rule = "short_of_target:lowest_peak" if better else "short_of_target:nothing_lowers_the_peak"
        return {"start_peak": start, "target": target, "pick": pick, "rule": rule, "tried": results}

    def shortlist(self, target: float, base: Sequence[tuple], cands: Sequence[Candidate],
                  locked: Sequence[Candidate] = (), k: int = 3, slack: float = 0.0,
                  budget: Optional[float] = None) -> List[dict]:
        """Plans worth measuring, cheapest first.

        The peak model misses in both directions -- ResNet-50 at 8 GB, stage 3: 9,842 predicted
        against 9,377 measured; at 6 GB, stage 1: 13,575 against 13,749 -- and it is the
        over-prediction that costs us, because a plan is admitted on its estimate alone. The
        cheapest plan the estimate ACCEPTS can be far more expensive than one the estimate puts
        just over the target and the machine puts under it. On ResNet-50 at 8 GB that gap was the
        whole result: the accepted plan landed 1,532 MiB below the budget at +39 ms, while a
        four-member plan estimated 523 MiB over it was never tried.

        Widening the estimate would only trade one guess for another, and the misses in the other
        direction say the estimate cannot be trusted to the MiB either way. This hands the stage a
        few plans instead, cheapest first, and lets the measurement choose between them.
        """
        res = self.cover(target, base, cands, locked=locked, collect_slack=slack)
        if budget is not None:
            res = self._rank_to_budget(res, budget, base, cands)
        pick = res["pick"]
        if budget is not None:
            return self._shortlist_to_budget(res, target, budget, base, cands, locked, k, slack)
        # a plan that costs more than the one the estimate already accepts AND is predicted to miss
        # can never win, whatever it measures: the list is the cheaper near-misses, then the pick
        ceiling = pick["cost_ms"] if pick is not None else math.inf
        seen, peaks, out = set(), [], []
        for r in sorted(res["tried"], key=lambda r: (r["cost_ms"], r["peak"])):
            if r["peak"] > target + slack + TOL_MIB or r["cost_ms"] >= ceiling:
                continue
            key = frozenset((c.label, tuple(c.paths)) for c in r["members"])
            if key in seen:
                continue
            # two plans the model puts at the same peak will measure at the same peak: whatever it
            # is that binds, both leave it where it is. Rows are cheapest-first, so the first one
            # at a given peak is the only one worth the 35 seconds -- ResNet-50 stage 4 offered
            # three plans all predicted 8,698, and the first measured 8,688.
            if any(abs(r["peak"] - p) <= TOL_MIB for p in peaks):
                continue
            seen.add(key)
            peaks.append(r["peak"])
            out.append(r)
            if len(out) >= k:
                break
        # whatever the slack admits, the plan the estimate itself accepts stays in the list
        if pick is not None and not any(r["members"] == pick["members"] for r in out):
            out.append(pick)
        return out

    def stage(self, target: float, cands: Sequence[Candidate], base: Sequence[tuple],
              plan: Sequence[Candidate] = (), label: dict = None, budget: Optional[float] = None) -> dict:
        """One stage: the plan that keeps `plan` and meets `target` at the least added time.

        With `budget`, "least added time" is measured to the end rather than to this stage. The
        two differ, and on ResNet-50 at 8 GB they differ by more than the whole staging saves:
        stage 2 could meet its own target by replacing three per-block checkpoints of layer1 with
        one over the whole layer, 4.6 ms against 12.0. But a checkpoint over all of layer1 brings
        it back in the backward in one piece, and that transient floors every later stage at
        8,416 MiB -- 224 above the budget -- so stage 4 had to undo the whole plan for a depth-2
        decomposition at +33 ms. Keeping layer1 per block instead, `checkpoint@layer2` alone
        reaches 8,046 MiB for 11.3 ms. The information was there at stage 2; only the ranking
        was local.
        """
        plan = list(plan)
        if self.peak_of(plan, base) <= target + TOL_MIB:
            res = {"pick": None, "rule": "already_meets_target", "tried": []}
        else:
            res = self.cover(target, base, cands, locked=plan)
            # the memory-first ablation ranks by saving alone, so the time-to-budget look-ahead
            # has nothing to rank with
            if budget is not None and self.select != "memory_first":
                res = self._rank_to_budget(res, budget, base, cands)
        new = res["pick"]["members"] if res["pick"] else plan
        return self.describe(target, base, plan, new, res["rule"], res["tried"], label)

    def _shortlist_to_budget(self, res: dict, target: float, budget: float, base: Sequence[tuple],
                             cands: Sequence[Candidate], locked: Sequence[Candidate],
                             k: int, slack: float) -> List[dict]:
        """The shortlist, ordered by the time to reach the budget rather than the time to reach
        this stage's target.

        Ordering by the local cost undoes the look-ahead: at stage 2 the plan that coarsens
        layer1 into one checkpoint is the cheapest row (4.6 ms), so it is measured first, it meets
        the stage target, and it is taken -- while the look-ahead had already worked out that
        reaching the budget from it costs 30 ms more, against 11.3 from the plan that keeps
        layer1 per block. Whichever row a stage ends up measuring first is the one that decides,
        so the order has to carry the same objective the pick does.
        """
        rows, seen, peaks = [], set(), []
        for r in sorted(res["tried"], key=lambda r: (r["cost_ms"], r["peak"])):
            if r["peak"] > target + slack + TOL_MIB:
                continue
            key = frozenset((c.label, tuple(c.paths)) for c in r["members"])
            if key in seen or any(abs(r["peak"] - p) <= TOL_MIB for p in peaks):
                continue
            seen.add(key)
            peaks.append(r["peak"])
            rows.append(r)
            if len(rows) >= 4 * max(k, 1):        # bound the look-ahead searches, not the choice
                break
        scored = []
        for r in rows:
            if r["peak"] <= budget + TOL_MIB:
                total = r["cost_ms"]
            else:
                ahead = self.cover(budget, base, cands, locked=r["members"])
                if ahead["pick"] is None or not ahead["pick"]["covers"]:
                    continue                      # the budget is not reachable from here
                total = r["cost_ms"] + ahead["pick"]["cost_ms"]
            scored.append((total, r))
        scored.sort(key=lambda tr: (round(tr[0], 3), tr[1]["cost_ms"], tr[1]["peak"]))
        out = [r for _, r in scored[:k]]
        pick = res["pick"]
        if pick is not None and not any(r["members"] == pick["members"] for r in out):
            out.append(pick)
        return out

    def _rank_to_budget(self, res: dict, budget: float, base: Sequence[tuple],
                        cands: Sequence[Candidate]) -> dict:
        """Re-pick among the covering plans by what reaching `budget` costs from each.

        One level of look-ahead, one cover search per covering plan. A plan the budget cannot be
        reached from at all is dropped -- unless every plan is such a dead end, in which case the
        stage keeps its own pick and the later stages do what they can.
        """
        best = None
        for r in res["tried"]:
            if not r["covers"]:
                continue
            if r["peak"] <= budget + TOL_MIB:
                extra, reach = 0.0, True
            else:
                ahead = self.cover(budget, base, cands, locked=r["members"])
                reach = ahead["pick"] is not None and ahead["pick"]["covers"]
                extra = ahead["pick"]["cost_ms"] if ahead["pick"] else 0.0
            if not reach:
                continue
            key = (round(r["cost_ms"] + extra, 3), round(r["cost_ms"], 3), len(r["members"]), r["source"])
            if best is None or key < best[0]:
                best = (key, r, extra)
        if best is None:
            return res
        _, pick, extra = best
        return {**res, "pick": pick, "rule": "meets_target_least_time_to_budget",
                "lookahead_extra_ms": extra}

    def describe(self, target: float, base: Sequence[tuple], plan: Sequence[Candidate],
                 new: Sequence[Candidate], rule: str, tried: Sequence[dict] = (),
                 label: dict = None) -> dict:
        """What one plan is: what it adds, what it replaces, what it costs, what it should peak at.

        Split out of `stage` so a plan the measurement chose off the shortlist is reported in
        exactly the same shape as one the estimate picked.
        """
        plan, new = list(plan), list(new)
        pred = self.predict(tuple(base) + tuple(a for c in new for a in c.action_dicts()), detail=True)
        return {**(label or {}), "target_mib": target, "rule": rule,
                "members": new,
                "added": [c.row() for c in new if c not in plan],
                "replaced": [c.row() for c in plan if c not in new],
                "plan": [c.row() for c in new],
                "added_ms": self._cost(new) - self._cost(plan), "plan_ms": self._cost(new),
                "predicted_peak_mib": pred.get("predicted_peak_mib"),
                "binding": pred.get("binding"), "by_phase_mib": pred.get("by_phase_mib"),
                "assumptions": pred.get("assumptions"),
                "meets": (pred.get("predicted_peak_mib") or math.inf) <= target + TOL_MIB,
                "tried": [{"source": r["source"], "members": len(r["members"]), "peak": r["peak"],
                           "cost_ms": r["cost_ms"], "covers": r["covers"],
                           "paths": [p for c in r["members"] if c not in plan for p in c.paths][:8]}
                          for r in tried]}

    def stages(self, budget: float, x: int, cands: Sequence[Candidate], base: Sequence[tuple]) -> List[dict]:
        peak0 = self.prof.clean_peak
        plan: List[Candidate] = []
        out = []
        for k in range(1, x + 1):
            target = peak0 - max(0.0, peak0 - budget) * k / x
            st = self.stage(target, cands, base, plan, {"stage": k, "of": x})
            plan = st.pop("members")
            out.append(st)
        return out
