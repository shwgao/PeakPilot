"""Predict a step's peak after a rewrite, from the allocation lifetimes of one recorded step.

Input: a `profile.lifetime` payload (train) and, optionally, the no-grad payload of
the same program. The step becomes a curve of live bytes, one point per allocator
event. A rewrite of scope S is an edit of that curve in terms of S's blocks:

  R(S)       blocks allocated inside S's forward, saved by autograd, not returned,
             and freed after S's forward -- what S keeps for its backward
  t_r(S)     first unpack of anything saved inside S: when non-reentrant
             checkpoint recomputes S, and when S's backward has begun
  t_end(S)   last free of R(S): S's backward is done

  checkpoint          R(S) stops being resident from S's forward exit onward,
                      over the lifetimes its own blocks recorded, and comes back
                      between t_r and t_end while the recompute rebuilds it; S's
                      forward window is replaced by live_in + no-grad growth; at
                      t_r the curve reaches live(t_r-) - R(S) + training growth.
                      Reading the lifetimes rather than the interval (t_out, t_r)
                      is what makes this hold when a model runs a backward inside
                      its forward and the two are not in that order.
  chunked(n)          as checkpoint, with the rebuild and the forward growth scaled
                      to the largest chunk (torch.chunk: ceil(B/n) of B, so 7 in 2
                      is 4/7, not 1/2), and inside (t_r, t_end) what S kept and
                      everything its backward allocates held one chunk at a time.
  sdpa (attention)    blocks allocated in S's forward or backward whose size is a
                      saved (..., L, L) tensor's are never allocated; with an
                      additive bias that needs a gradient, one such tensor survives
                      in each direction and the result is only an upper bound.
  kernel_bound        what any rewrite confined to S could remove at most: its
                      forward transients, R(S), and its backward's transients.

A checkpoint (plain or chunked) also keeps the call's inputs until S's backward
is done: an input the original freed right after the forward now stays.

Members of one rewrite must not nest. The predicted peak is the maximum of the
edited curve and the forward and rebuild points; the saving is the replayed
peak minus that, applied to the clean peak.

This replaces window arithmetic with the blocks themselves: when S's backward
starts is read off the unpack, not reconstructed from hook order, and what is
live at that instant is the curve, not a window's entry reading.
"""

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

MIB = 1024.0 ** 2
_MISSING = object()
ALIGN = 512                      # the caching allocator's small rounding unit
KINDS = ("checkpoint", "chunked", "sdpa", "kernel_bound", "output_act_norm", "mask_act", "index_pool",
         "conv_cap", "sac")


@dataclass
class Block:
    addr: int
    size: int
    t_alloc: float
    t_free: float
    i_alloc: int                 # event index of the alloc (-1: allocated before recording)
    i_free: int                  # event index of the free (n: never freed in the step)
    frames: list = field(default_factory=list)


@dataclass
class Scope:
    path: str
    name: str
    t_in: float
    t_out: float
    i_in: int
    i_out: int
    live_in: float               # MiB before the first event of the window
    growth_train: float          # window peak - live_in
    growth_nograd: Optional[float]
    saved: List[int]             # block ids: R(S)
    retained: float              # MiB of `saved`
    t_r: float
    t_end: float
    attention_sizes: List[int]
    n_saved_rows: int
    inputs: List[int] = field(default_factory=list)   # blocks passed in, allocated before the call
    batch0: int = 0                                   # dim 0 of the first tensor input, 0 unknown
    spike_nograd: Optional[float] = None              # no-grad window peak - live at its exit
    peak_nograd: Optional[float] = None               # no-grad window peak, MiB
    packed_only_here: List[int] = field(default_factory=list)  # blocks kept for backward by this
    # scope and by no other: what a cheaper way of storing them could actually free
    output_kept: bool = False                         # an output of this call is kept for backward
    output_clobbered: bool = False                    # ...but a later in-place op wrote over it
    n_outputs: int = 0                                # returned tensors the profile recorded; 0 means
    # the output discount in `saved` could not be applied, which node ranking reports as missing
    # output evidence rather than as a zero discount

    def chunk_share(self, n: int) -> float:
        """The largest chunk's share of the batch: torch.chunk gives ceil(B/n)."""
        if n <= 1:
            return 1.0
        if self.batch0 > 0:
            return math.ceil(self.batch0 / n) / self.batch0
        return 1.0 / n


@dataclass
class Effect:
    """One action's edit of the recorded curve, before other actions are applied."""
    key: tuple
    red: np.ndarray              # MiB removed after each event
    ext: np.ndarray              # MiB added after each event (inputs kept for a recompute)
    points: list                 # (value without the others, event index for the others, label)
    span: Optional[tuple]        # event range replaced by a point (the no-grad forward)
    assumptions: List[str]


def _round(n: int) -> int:
    return max(ALIGN, ALIGN * math.ceil(n / ALIGN))


def _window_growth(times, live, baseline, t_in, t_out):
    i_in = int(np.searchsorted(times, t_in, side="left"))
    i_out = int(np.searchsorted(times, t_out, side="right"))
    before = live[i_in - 1] if i_in > 0 else baseline
    peak = live[i_in:i_out].max() if i_out > i_in else before
    return i_in, i_out, before, max(0.0, peak - before)


def _window_spike(times, live, baseline, t_in, t_out):
    """(peak, peak - live at exit): what a window allocated and gave back before it returned."""
    i_in, i_out, before, growth = _window_growth(times, live, baseline, t_in, t_out)
    after = live[i_out - 1] if i_out > i_in else before
    return float(before + growth), float(max(0.0, before + growth - after))


class LifetimeProfile:
    def __init__(self, train: dict, nograd: Optional[dict] = None):
        self.meta = train.get("meta", {})
        self.clean_peak = train["peak"]["clean_bytes"] / MIB
        self.recorded_peak = train["peak"]["recorded_bytes"] / MIB
        self.notes: List[str] = []
        ev = [e for e in train["events"] if e[0] in ("alloc", "free_completed")]
        self.n = len(ev)
        self.times = np.array([e[3] for e in ev], dtype=np.float64)
        delta = np.zeros(self.n)
        self.blocks: List[Block] = []
        open_ = {}
        for i, (action, addr, size, t, frames) in enumerate(ev):
            if action == "alloc":
                open_[addr] = len(self.blocks)
                self.blocks.append(Block(addr, size, t, math.inf, i, self.n, frames))
                delta[i] = size
            else:
                j = open_.pop(addr, None)
                if j is None:
                    self.blocks.append(Block(addr, size, -math.inf, t, -1, i, []))
                else:
                    self.blocks[j].t_free, self.blocks[j].i_free = t, i
                delta[i] = -size
        self.baseline = train["baseline_bytes"] / MIB
        self._ta = np.array([b.t_alloc for b in self.blocks], dtype=np.float64)
        self._tf = np.array([b.t_free for b in self.blocks], dtype=np.float64)
        self._ia = np.array([b.i_alloc for b in self.blocks], dtype=np.int64)
        self._if = np.array([b.i_free for b in self.blocks], dtype=np.int64)
        self._sz = np.array([b.size for b in self.blocks], dtype=np.float64)
        self._effects: Dict[tuple, Effect] = {}
        self.live = self.baseline + np.cumsum(delta) / MIB
        self.replay_peak = float(self.live.max()) if self.n else self.baseline
        if abs(self.replay_peak - self.recorded_peak) > 1.0:
            self.notes.append(f"replayed peak {self.replay_peak:.1f} MiB != recorded {self.recorded_peak:.1f}")
        if train.get("trace_truncated"):
            self.notes.append("allocator trace truncated")

        by_addr = defaultdict(list)
        for k, b in enumerate(self.blocks):
            by_addr[b.addr].append(k)
        self._by_addr = by_addr

        calls = [c for c in train["calls"] if c.get("phase") == "forward"]
        # kept so `plan.family` can read the structural signature (class, input shapes, returned
        # bytes) without the caller having to carry the raw profile alongside the model
        self.calls = calls
        self.names = {c["path"]: c["name"] for c in calls}
        count = defaultdict(int)
        for c in calls:
            count[c["path"]] += 1
        self.repeated = {p for p, k in count.items() if k > 1}

        ng_growth, ng_spike = {}, {}
        if nograd is not None:
            nev = [e for e in nograd["events"] if e[0] in ("alloc", "free_completed")]
            nt = np.array([e[3] for e in nev], dtype=np.float64)
            nd = np.array([e[2] if e[0] == "alloc" else -e[2] for e in nev], dtype=np.float64)
            nb = nograd["baseline_bytes"] / MIB
            nl = nb + np.cumsum(nd) / MIB
            ncount = defaultdict(int)
            for c in nograd["calls"]:
                ncount[c["path"]] += 1
            for c in nograd["calls"]:
                if ncount[c["path"]] == 1 and len(nt):
                    ng_growth[c["path"]] = _window_growth(nt, nl, nb, c["t_in_us"], c["t_out_us"])[3]
                    ng_spike[c["path"]] = _window_spike(nt, nl, nb, c["t_in_us"], c["t_out_us"])

        self.phases = [(p["name"], p["t_in_us"], p["t_out_us"]) for p in train.get("phases", [])]
        # When the step's own backward begins. A scope whose saved tensors are first unpacked
        # before this is being read by a backward that runs inside the forward, and then
        # `[t_r, t_end)` is not a recompute's residency window -- see `_inner_backward`.
        self.t_backward = next((a for name, a, _ in self.phases if name == "backward"), math.inf)
        rows_by_call = defaultdict(list)
        saved = [r for r in train.get("saved", []) if r.get("cuda") and r.get("phase") in ("forward", "loss")]
        # every block autograd kept from the forward or the loss, whoever saved it
        self.saved_blocks = sorted({k for k in (self._block_at(r["ptr"], r["t_us"]) for r in saved)
                                    if k is not None})
        # a row belongs to every scope on the module stack when it was packed
        for r in saved:
            for p in r.get("scopes") or []:
                rows_by_call[p].append(r)
        # which scope packed which block, by the deepest scope on the stack: a block every
        # packer of which is one module can be stored differently by rewriting that module alone
        packers = defaultdict(set)
        packed_by_scope = defaultdict(set)
        for r in saved:
            k = self._block_at(r["ptr"], r["t_us"])
            if k is None:
                continue
            packers[k].add(r.get("scope") or "")
            packed_by_scope[r.get("scope") or ""].add(k)
        self._packers = packers
        self._producer: Dict[int, str] = {}
        self.packed_scope = {k: sorted(v, key=len)[-1] for k, v in packers.items() if v}

        # an in-place operator writes its result over its argument, so the two carry one pointer.
        # The block lives on and someone downstream keeps it, but what it now holds is no longer
        # the producer's output -- which is the tensor an output-activated backward needs. Nothing
        # else in the profile distinguishes that from a genuinely kept output, and reading it the
        # wrong way credits ResNet-50's BatchNorms with 6,745 MiB the block probe measures as 0.
        self.mutated_blocks = set()
        for c in calls:
            ins = {i[0] for i in (c.get("inputs") or [])}
            for ptr in (o[0] for o in (c.get("outputs") or [])):
                if ptr in ins:
                    k = self._block_at(ptr, c["t_out_us"])
                    if k is not None:
                        self.mutated_blocks.add(k)

        self.scopes: Dict[str, Scope] = {}
        for c in calls:
            p = c["path"]
            if p in self.repeated:
                continue
            t_in, t_out = c["t_in_us"], c["t_out_us"]
            i_in, i_out, before, growth = _window_growth(self.times, self.live, self.baseline, t_in, t_out)
            outs = {o[0] for o in c.get("outputs", [])}
            rows = [r for r in rows_by_call.get(p, []) if t_in <= r["t_us"] <= t_out]
            kept, attn, unpacks = set(), set(), []
            for r in rows:
                if r.get("unpack_us") is not None:
                    unpacks.append(r["unpack_us"])
                shape = r.get("shape") or []
                if len(shape) >= 3 and shape[-1] == shape[-2] and shape[-1] >= 16:
                    attn.add(_round(r["nbytes"]))
                k = self._block_at(r["ptr"], r["t_us"])
                if k is None:
                    continue
                b = self.blocks[k]
                if t_in <= b.t_alloc <= t_out and b.t_free > t_out and b.addr not in outs:
                    kept.add(k)
            # The scope's own backward begins at its first unpack AFTER its forward returned.
            # An unpack before that belongs to a backward the forward itself ran -- UMA's
            # energy/force head does exactly this, and taking the earliest unpack put `head`'s
            # recompute at event 2773 against a forward exiting at 5436, an interval running
            # backwards that cancelled its own saving to zero.
            after = [u for u in unpacks if u >= t_out]
            t_r = min(after) if after else math.inf
            if unpacks and not after:
                self.notes.append(f"all unpacks precede the forward exit: {p}")
            t_end = max((self.blocks[k].t_free for k in kept if math.isfinite(self.blocks[k].t_free)),
                        default=t_r)
            if not math.isfinite(t_r):
                t_r = t_end
            ins = []
            for ptr, _ in c.get("inputs", []):
                k = self._block_at(ptr, t_in)
                if k is not None and self.blocks[k].t_alloc < t_in:
                    ins.append(k)
            self.scopes[p] = Scope(
                path=p, name=c["name"], t_in=t_in, t_out=t_out, i_in=i_in, i_out=i_out,
                live_in=float(before), growth_train=float(growth), growth_nograd=ng_growth.get(p),
                saved=sorted(kept), retained=sum(self.blocks[k].size for k in kept) / MIB,
                t_r=t_r, t_end=t_end, attention_sizes=sorted(attn), n_saved_rows=len(rows),
                inputs=sorted(set(ins)),
                peak_nograd=ng_spike[p][0] if p in ng_spike else None,
                spike_nograd=ng_spike[p][1] if p in ng_spike else None,
                packed_only_here=sorted(k for k in packed_by_scope.get(p, ()) if packers[k] == {p}),
                output_kept=any(self._block_at(ptr, t_out) in self.saved_blocks
                                for ptr in outs if self._block_at(ptr, t_out) is not None),
                output_clobbered=any(self._block_at(ptr, t_out) in self.mutated_blocks
                                     for ptr in outs if self._block_at(ptr, t_out) is not None),
                n_outputs=len(outs),
                batch0=int((c.get("input_shapes") or [[0]])[0][0]) if (c.get("input_shapes") or [[]])[0] else 0)

    def producer(self, k: int) -> str:
        """The innermost scope whose forward was running when this block was allocated."""
        hit = self._producer.get(k, _MISSING)
        if hit is not _MISSING:
            return hit
        t = self.blocks[k].t_alloc
        best, width = "", math.inf
        for path, s in self.scopes.items():
            if path and s.t_in <= t <= s.t_out and (s.t_out - s.t_in) < width:
                best, width = path, s.t_out - s.t_in
        self._producer[k] = best
        return best

    def scope_packed(self, path: str) -> List[int]:
        """Blocks kept for backward by this scope or anything under it."""
        out = []
        for k, scopes in self._packers.items():
            if any(q == path or q.startswith(path + ".") for q in scopes):
                out.append(k)
        return sorted(out)

    def backward_window(self, path: str) -> tuple:
        """When this scope's backward runs: from its first unpack to the next scope's.

        Scope.t_end is the last free of what the scope kept, which is empty for a leaf whose
        saved tensors were allocated by whoever produced them (a convolution keeps its input).
        For those the window collapses onto a point and everything inside it -- the cuDNN
        workspace among it -- is invisible. The scope that unpacks next bounds it instead.
        """
        s = self.scopes[path]
        if not math.isfinite(s.t_r):
            return (math.inf, math.inf)
        later = [x.t_r for x in self.scopes.values() if math.isfinite(x.t_r) and x.t_r > s.t_r]
        end = min(later) if later else max(self.times[-1] if self.n else s.t_r, s.t_end)
        return (s.t_r, max(end, s.t_end))

    def _block_at(self, ptr: int, t: float) -> Optional[int]:
        for k in self._by_addr.get(ptr, []):
            b = self.blocks[k]
            if b.t_alloc <= t < b.t_free:
                return k
        return None

    # -- curve helpers ---------------------------------------------------------
    def _alive(self, blocks: Sequence[int]) -> np.ndarray:
        """MiB alive after each event, for a set of blocks."""
        idx = np.asarray(list(blocks), dtype=np.int64)
        d = np.zeros(self.n + 1)
        if idx.size:
            np.add.at(d, np.maximum(self._ia[idx], 0), self._sz[idx])
            np.add.at(d, np.minimum(self._if[idx], self.n), -self._sz[idx])
        return np.cumsum(d[:self.n]) / MIB

    def _idx(self, t, side="left") -> int:
        return int(np.searchsorted(self.times, t, side=side))

    # -- prediction ------------------------------------------------------------
    def check(self, actions: Sequence[dict]) -> List[str]:
        """Why a set of actions cannot be predicted together; empty when it can."""
        problems = []
        paths = []
        for a in actions:
            if a["kind"] not in KINDS:
                problems.append(f"unknown_kind:{a['kind']}")
            if a["path"] not in self.scopes:
                problems.append(("repeated_scope:" if a["path"] in self.repeated else "unknown_scope:") + a["path"])
            else:
                paths.append(a["path"])
        for i, p in enumerate(paths):
            for q in paths[i + 1:]:
                if p == q or p.startswith(q + ".") or q.startswith(p + ".") or not p or not q:
                    problems.append(f"nested:{p}|{q}")
        return problems

    def effect(self, a: dict) -> Effect:
        """One action's edit of the curve, computed once per (kind, path, chunks, bias)."""
        key = (a["kind"], a["path"], int(a.get("chunks", 1)) if a["kind"] == "chunked" else 1, bool(a.get("bias")),
               float(a.get("keep", 0.0)), float(a.get("limit_mib", 0.0)), str(a.get("save_set", "")))
        hit = self._effects.get(key)
        if hit is not None:
            return hit
        s = self.scopes[a["path"]]
        kind = a["kind"]
        red = np.zeros(self.n)
        ext = np.zeros(self.n)
        points, span, assumptions = [], None, set()
        if kind in ("checkpoint", "chunked"):
            n = max(1, int(a.get("chunks", 1))) if kind == "chunked" else 1
            share = s.chunk_share(n)
            if n > 1 and s.batch0 <= 0:
                assumptions.add(f"batch_unknown:even_chunks:{s.path}")
            ia, ib = self._idx(s.t_out, "right"), self._idx(s.t_r, "left")
            ie = self._idx(s.t_end, "right") if math.isfinite(s.t_end) else ib
            # What a checkpoint frees is its kept tensors over the time they are actually alive,
            # read from their own allocation and free events -- not `s.retained` spread over an
            # interval derived from the call order. The two agree whenever a scope's forward ends
            # before its backward begins, which is every model here but one: UMA runs a backward
            # inside its forward, so `head` reports its first unpack at event 2773 and its
            # forward exit at 5436, the window comes out inverted, and all 104 of its checkpoint
            # candidates are priced at exactly zero on a peak that is 94.6% retained tensors.
            alive = self._alive(list(s.saved))
            red[ia:] += alive[ia:]
            if self._inner_backward(s):
                # `[t_r, t_end)` describes a recompute only while the scope's backward is a
                # segment of the step's backward. UMA calls autograd.grad inside its forward for
                # the forces, so 124 of its 125 keeping scopes first unpack during the forward and
                # what they kept survives to the end of the step: the interval becomes most of the
                # step, covers the peak, and cancels the removal to the byte. Measured, one
                # checkpointed block removes 1,040 MiB of the peak; the model returned -2.9, and
                # so the search never tried a single one of them.
                #
                # What does come back is not modelled here. The inner grad retains its own graph,
                # so the recomputed activations are stored again for the outer backward -- about
                # 64% of what the checkpoint removed, on the two arms
                # profiled. Rather than invent that fraction, drop the
                # add-back and record why: the prediction is then the removal alone, an optimistic
                # bound that the first measurement corrects. Over-predicting costs a trial. Zero
                # was the one answer that cost every trial.
                assumptions.add(f"backward_inside_forward:rebuild_unmodelled:{s.path}")
            else:
                # ...while the recompute rebuilds them, they are resident again
                red[ib:ie] -= alive[ib:ie]
            # checkpoint saves the call's inputs for the recompute: an input
            # the original freed right after the forward now lives until the
            # backward is done (ClimaX var_agg's x: 4896 MiB)
            for k in s.inputs:
                b = self.blocks[k]
                if b.i_free < ie:
                    ext[b.i_free:ie] += b.size / MIB
            if kind == "chunked" and n > 1 and ie > ib:
                # one chunk's backward at a time: what S kept and everything its
                # backward allocates, the input gradient included, is 1/n
                region = np.nonzero((self._ta >= s.t_r) & (self._ta <= s.t_end))[0]
                held = self._alive(list(s.saved) + region.tolist())
                # `region` is every block allocated in the window, which is S's own backward only
                # while S's backward is the only one running there. UMA runs a backward inside its
                # forward, so for a leaf deep in its graph net the window spans almost the whole
                # backward and `region` collects every other scope's activations: `chunked:2` on
                # one small MLP was priced at a 10,169 MiB saving and measured 365 MiB *worse*
                # than the original, and two such trials spent the run's rejection budget. Nothing
                # confined to S can free more than S holds plus what S's own window grows, so that
                # is the cap.
                cap = (s.retained + max(s.growth_train, 0.0)) * (1.0 - share)
                red[ib:ie] += np.minimum(held[ib:ie] * (1.0 - share), cap)
            growth_f = s.growth_nograd
            if growth_f is None:
                assumptions.add("no_nograd_view:training_forward_kept")
            else:
                span = (s.i_in, s.i_out)
                # others are read at the window's first event: the last event
                # before it can precede an earlier member's forward exit
                points.append((s.live_in + growth_f * share, min(s.i_in, self.n - 1), f"{kind}_forward:{s.path}"))
            ir = self._idx(s.t_r, "left")
            before = self.live[ir - 1] if ir > 0 else self.baseline
            points.append((before - s.retained + s.growth_train * share, ir - 1, f"rebuild:{s.path}"))
        elif kind == "sdpa":
            sizes = np.array(sorted(set(s.attention_sizes)), dtype=np.float64)
            if not sizes.size:
                assumptions.add(f"no_attention_shape_saved:{s.path}")
            same = np.isin(self._sz, sizes)
            fwd = np.nonzero(same & (self._ta >= s.t_in) & (self._ta <= s.t_out))[0].tolist()
            bwd = np.nonzero(same & (self._ta >= s.t_r) & (self._ta <= s.t_end))[0].tolist()
            if a.get("bias"):
                # an additive (..., L, L) bias that needs a gradient survives the
                # fused kernel: one such tensor is kept for backward, and backward
                # allocates its gradient (SAM's decomposed relative position)
                for group in (fwd, bwd):
                    if group:
                        group.remove(max(group, key=lambda k: self.blocks[k].t_free - self.blocks[k].t_alloc))
            red += self._alive(fwd + bwd)
        elif kind == "sac":
            # Measured, not reasoned: the block probe runs one block of this family with the policy
            # applied and reports what it still keeps. On ResNet-50 that
            # ratio is 0.75 on every family. Three attempts at deriving the freed set from the
            # profile instead all missed (9,120 / 7,712 / 6,585 MiB predicted, 13,795 measured), so
            # the shrink comes from the probe and only where it goes is taken from the profile.
            keep = float(a.get("keep", 0.75))
            ia = self._idx(s.t_out, "right")
            freed = 0.0
            for k in self.scope_packed(s.path):
                b = self.blocks[k]
                if b.i_free > ia:
                    red[ia:b.i_free] += b.size * (1.0 - keep) / MIB
                    freed += b.size * (1.0 - keep) / MIB
            if not freed:
                assumptions.add(f"nothing_kept_under:{s.path}")
            assumptions.add(f"probe_ratio:{keep:g}")
        elif kind == "conv_cap":
            # the cuDNN workspace is a transient of the call that asks for it: a block allocated
            # and freed inside this scope's forward or backward window. Capping the algorithm's
            # workspace cuts every such block down to the limit; nothing else about the call moves.
            limit = float(a.get("limit_mib", 64.0))
            inside = ((self._ta >= s.t_in) & (self._ta <= s.t_out) & (self._tf <= s.t_out))
            t_r, t_end = self.backward_window(s.path)
            if math.isfinite(t_r):
                inside |= ((self._ta >= t_r) & (self._ta <= t_end) & (self._tf <= t_end))
            for k in np.nonzero(inside)[0].tolist():
                b = self.blocks[k]
                over = b.size / MIB - limit
                if over > 0:
                    red[b.i_alloc:b.i_free] += over
            assumptions.add(f"workspace_only:{s.path}")
        elif kind in ("mask_act", "index_pool"):
            # what this module alone kept is replaced by something smaller (a sign mask, the
            # argmax): the block does not go away, it shrinks to `keep` of its bytes
            keep = float(a.get("keep", 0.25))
            ia = self._idx(s.t_out, "right")
            freed = 0.0
            for k in s.packed_only_here:
                b = self.blocks[k]
                if b.i_free > ia:
                    red[ia:b.i_free] += b.size * (1.0 - keep) / MIB
                    freed += b.size * (1.0 - keep) / MIB
            if not freed:
                assumptions.add(f"nothing_kept_only_by:{s.path}")
        elif kind == "output_act_norm":
            # the normalization's backward works from its output, so what it alone kept -- its
            # input -- is free at the end of its forward, and comes back only for its own backward
            ia = self._idx(s.t_out, "right")
            freed = 0.0
            for k in s.packed_only_here:
                b = self.blocks[k]
                if b.i_free > ia:
                    red[ia:b.i_free] += b.size / MIB
                    freed += b.size / MIB
            if not freed:
                assumptions.add(f"nothing_kept_only_by:{s.path}")
            if freed and math.isfinite(s.t_r):
                ib = self._idx(s.t_r, "left")
                ie = self._idx(s.t_end, "right") if math.isfinite(s.t_end) else ib + 1
                ext[ib:max(ie, ib + 1)] += freed          # the input, rebuilt for one call
            if not s.output_kept or s.output_clobbered:
                # nothing else keeps the output -- or what is kept has been written over in place,
                # which is the same thing for a backward that needs the output. Either way the
                # rewrite has to keep it itself: one tensor traded for another of the same size,
                # and the peak does not move
                ext[ia:self._idx(s.t_r, "left") if math.isfinite(s.t_r) else self.n] += freed
                assumptions.add(f"output_not_kept_by_others:{s.path}")
        elif kind == "kernel_bound":
            # the most any rewrite confined to S can remove: its forward
            # transients, what it keeps for backward, and the transients of its
            # backward. Its output, its inputs and their gradients stay.
            end = s.t_end if math.isfinite(s.t_end) else s.t_out
            fwd = (self._ta >= s.t_in) & (self._ta <= s.t_out) & (self._tf <= s.t_out)
            bwd = ((self._ta >= s.t_r) & (self._ta <= end) & (self._tf <= end)) if math.isfinite(s.t_r) \
                else np.zeros(len(self.blocks), dtype=bool)
            gone = set(np.nonzero(fwd | bwd)[0].tolist()) | set(s.saved)
            red += self._alive(sorted(gone))
            assumptions.add(f"upper_bound:{s.path}")
        eff = Effect(key, red, ext, points, span, sorted(assumptions))
        self._effects[key] = eff
        return eff

    def combine(self, effects: Sequence[Effect], detail: bool = True) -> dict:
        """The edited curve's highest point for effects that do not nest."""
        total = np.sum([e.red for e in effects], axis=0) if effects else np.zeros(self.n)
        added = np.sum([e.ext for e in effects], axis=0) if effects else np.zeros(self.n)
        mask = np.ones(self.n, dtype=bool)
        for e in effects:
            if e.span is not None:
                mask[e.span[0]:e.span[1]] = False
        adjusted = np.where(mask, self.live - total + added, -np.inf)

        best, where = -math.inf, None
        if mask.any():
            j = int(np.argmax(adjusted))
            best, where = float(adjusted[j]), {"kind": "curve", "event": j}
        by_phase = self.by_phase(adjusted) if detail else {}
        for e in effects:
            for value, idx, label in e.points:
                # a point is S's own instant: other actions' removals apply, S's own do
                # not (they are already in `value`), and every kept input is present
                v = float(value) if idx < 0 else float(value - (total[idx] - e.red[idx]) + added[idx])
                if v > best:
                    best, where = v, {"kind": label.split(":")[0], "path": label.split(":", 1)[1]}
                if detail:
                    ph = "forward" if "_forward:" in label else "backward"
                    by_phase[ph] = max(by_phase.get(ph, -math.inf), v)
        if detail and where and where["kind"] == "curve":
            where.update({"phase": self.phase_at(where["event"]), "inside": self.locate(where["event"])[-1:] or []})
        saving = self.replay_peak - best
        return {"valid": True, "predicted_peak_mib": self.clean_peak - saving,
                "predicted_saving_mib": saving, "binding": where, "by_phase_mib": by_phase,
                "assumptions": sorted({x for e in effects for x in e.assumptions})}

    def predict(self, actions: Sequence[dict]) -> dict:
        """actions: [{"kind": "checkpoint"|"chunked"|"sdpa"|"kernel_bound", "path": p, "chunks": n}, ...]"""
        problems = self.check(actions)
        if problems:
            return {"valid": False, "problems": problems}
        out = self.combine([self.effect(a) for a in actions])
        out["retained_mib"] = sum(self.scopes[a["path"]].retained for a in actions)
        return out

    def _inner_backward(self, s: Scope) -> bool:
        """Is this scope read by a backward that runs inside the forward?

        True when its saved tensors are first unpacked before the step's backward phase begins.
        Eleven of the twelve benchmarks have no such scope at all; UMA has 124 of its 125, holding 64,180 MiB.
        """
        return math.isfinite(s.t_r) and s.t_r < self.t_backward

    def floor_after(self, actions: Sequence[dict]) -> dict:
        """The recompute floor a plan leaves behind, before it is built.

        A plan edits the curve to `live - red + ext` and what it removed was removable, so
        `removable - red` is still removable and the floor after it is the peak of
        `live - removable + ext`: the removals cancel exactly and a plan can only raise the
        floor, by precisely the bytes it holds for its own recomputes.

        Worth predicting because the descent is greedy and the floor bounds every continuation.
        MobileNet-V2's fifth rung bought 2,204 MiB of peak and raised the floor by 4,972, which
        put uniform recomputation's 6,212 MiB permanently out of reach of the branch it was on;
        the run ended at 9,725, the only model a fixed policy beat. The floor was measured at
        every rung and never consulted before taking a step.
        """
        problems = self.check(actions)
        if problems:
            return {"valid": False, "problems": problems}
        effects = [self.effect(a) for a in actions]
        held = np.sum([e.ext for e in effects], axis=0) if effects else np.zeros(self.n)
        out = self.recompute_floor(held=held)
        out["valid"] = True
        out["held_mib"] = float(np.max(held)) if self.n else 0.0
        return out

    def recompute_floor(self, held: Optional[np.ndarray] = None) -> dict:
        """A lower bound on the peak of any plan that only recomputes.

        Recomputation can at best free the tensors autograd keeps for the backward pass; what it
        cannot touch is the resident state (allocated before the step: parameters, gradients,
        optimizer state, which the saved list also names because a Linear saves its weight) and
        every transient. So at each event the live memory minus the saved blocks alive there,
        counting only blocks allocated inside the step, is a floor, and its maximum over the
        step is the floor of the whole step. Recompute transients only raise the real floor.

        `held` adds bytes a plan keeps alive that autograd did not -- a checkpoint's saved
        inputs -- which recomputation cannot remove either. See `floor_after`.
        """
        removable = np.zeros(self.n)
        for k in self.saved_blocks:
            b = self.blocks[k]
            if b.i_alloc < 0:
                continue                                  # resident before the step
            lo, hi = max(b.i_alloc, 0), min(b.i_free, self.n)
            if hi > lo:
                removable[lo:hi] += b.size / MIB
        curve = self.live - removable + (0.0 if held is None else held)
        j = int(np.argmax(curve)) if self.n else 0
        return {"floor_mib": float(curve[j]) if self.n else self.baseline, "event": j,
                "phase": self.phase_at(j) if self.n else "outside",
                "removable_at_floor_mib": float(removable[j]) if self.n else 0.0,
                "clean_peak_mib": self.clean_peak}

    def by_phase(self, curve: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Highest point of a curve (default: the recorded one) inside each phase."""
        curve = self.live if curve is None else curve
        out = {}
        for name, a, b in self.phases:
            i, j = self._idx(a, "left"), self._idx(b, "right")
            if j > i:
                out[name] = max(out.get(name, -math.inf), float(np.max(curve[i:j])))
        return out

    def phase_at(self, event: int) -> str:
        t = self.times[event]
        for name, a, b in self.phases:
            if a <= t <= b:
                return name
        return "outside"

    def locate(self, event: int) -> List[str]:
        """Scopes whose forward window contains an event (for reporting where a peak sits)."""
        t = self.times[event]
        return sorted((s.path for s in self.scopes.values() if s.t_in <= t <= s.t_out),
                      key=len)
