"""Congruent scopes: which blocks one measurement is allowed to speak for.

A stack of transformer blocks, a convolutional tower, a residual ladder -- the
models we optimize are mostly the same block repeated.  The search does not know
that.  A recorded descent shows what it costs: Enformer spent fifteen of its
sixteen trials adding one checkpoint at a time to blocks that behave
identically, and ClimaX spent six consecutive trials rediscovering that
`blocks.0`, `blocks.2` and `blocks.6` reject the same rewrite the same way,
landing on the byte-identical peak 18,055 MiB every time before the
consecutive-rejection rule stopped the run 1,871 MiB above its floor.

This module groups scopes into *families* whose members a measurement can be
transferred across, so one trial answers for the whole stack.

Why not `family_key`
--------------------
`lifetime_select.family_key` already groups by spelling: it rewrites the digit
segments of a path, so `conv_seq.0` and `conv_seq.4` are one family.  On
CosmoFlow they are not: `conv_seq.0` retains 13 GB and `conv_seq.4` almost
nothing.  A lexical key is a hypothesis
about the program text; what a measurement transfers across is a fact about the
execution.  So the test here is what the profile actually recorded:

    structure   module class, the shapes of the tensors passed in, and the bytes
                returned -- identical, not close.  Same class on the same shapes
                runs the same operators on the same sizes.
    behaviour   profiled forward time and bytes kept for the backward pass --
                within tolerance of the group's median.

Structure proposes, behaviour disposes.  A structural group whose members
disagree on time or retention is split until each part agrees, rather than
dropped: the disagreement is the interesting part, and a two-member family is
still worth one measurement instead of two.

What transfers, and what does not
---------------------------------
Measured on one representative block per family:

  * Memory composes, but must be scaled by each member's *own* retained bytes,
    never by member count -- hence `Family.memory_scale`.  Summing per-family
    savings recovers 85-86% of the measured global effect on ResNet-50.
  * Time composes for checkpointing (56.1 ms predicted from a block against
    55.1 measured whole-program) but NOT when the block is measured in
    isolation for selective recompute (30.2 vs 15.0): an isolated block cannot
    overlap its recompute with anything else.  So `Family` carries the grouping;
    the unit cost that goes with it has to come from a whole-program
    measurement, not from a block harness.

Two tiers, because not every stack is a stack
---------------------------------------------
CosmoFlow's five `Conv3DActMP` blocks halve the spatial extent at every level:
11.1 GB, 2.8 GB, 692 MB, 173 MB, 43 MB of returned bytes.  They are emphatically
not congruent, and the detector says so -- which is the right answer, and the
one `family_key` gets wrong by calling them all `conv_seq.*`.  But they are
still the same computation at five sizes, and so is Enformer's convolutional
tower, where the five output-activated-normalization candidates the descent
skipped actually live.

So a family is one of two kinds:

    congruent   identical input shapes and returned bytes.  A measurement
                transfers as it stands.
    scaled      same class, same number of inputs at the same ranks, different
                sizes.  What transfers is the *unitless* scale -- added time per
                profiled forward millisecond, saved bytes per retained byte --
                and each member's absolute numbers are rebuilt from its own
                profiled `forward_ms` and retention, both of which the profile
                already measured per scope.

The unitless scale is the quantity worth transferring in both tiers.  It is what
`COST_SCALE` tried to be with one global constant per strategy, and the reason
that failed is visible in the calibration: fitted per model,
the same constant runs from -0.40 on CosmoFlow to 1.29 on VGG-16.  Per family it
has a chance, because a family is by construction one computation.

A scaled family is a weaker claim than a congruent one and is labelled as such:
the search should confirm the first transfer by measurement before spending the
rest of the family on it.

Families are the reason a whole-program time measurement is affordable at all:
they collapse the unknowns from one per candidate action to one per
(family, strategy) cell, which is what makes a multiplexed measurement design
over-determined in a handful of runs.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from peaktriage.plan.lifetime_select import family_key

# A scope shorter than this is timed too coarsely for a ratio to mean anything, so members are
# held together by structure alone rather than split on a few microseconds of jitter.
MIN_TIMED_MS = 0.2
# Relative agreement required of a family's members, against the group median.
TIME_TOL = 0.20
MEM_TOL = 0.05
# Retention below this is not worth splitting a family over (MiB).
MEM_FLOOR_MIB = 1.0


def _shape_key(call: dict) -> tuple:
    """The structural half of the signature: what came in and how much went out.

    `input_shapes` is recorded per call by `peaktriage.profile.lifetime`, and `outputs` carries
    (pointer, nbytes) per returned storage.  Output *shapes* are not recorded, but the byte count
    is enough: two calls of one class on identical input shapes that return different totals are
    doing different work.
    """
    shapes = tuple(tuple(s) for s in (call.get("input_shapes") or []))
    out_bytes = sum(int(o[1]) for o in (call.get("outputs") or []))
    return shapes, out_bytes


def _rank_key(call: dict) -> tuple:
    """The weaker signature: same computation, any size.

    Only the number of tensor inputs and their ranks, so a convolutional stage that halves its
    extent at every level stays one family across the levels.  Sizes deliberately do not appear;
    what such a family transfers is a ratio, not a number.
    """
    return tuple(len(s) for s in (call.get("input_shapes") or []))


def nest_tree(calls: Sequence[dict]) -> Tuple[Dict[str, str], Dict[str, Tuple[str, ...]]]:
    """Parent and ordered children of every forward call, by execution window.

    Not by path.  Enformer registers its stages twice -- `self._trunk` is a `Sequential` holding
    the very modules also reachable as `self.stem`, `self.conv_tower`, `self.transformer` -- so
    the profile records `transformer` and `_trunk` as sibling-looking paths when one runs entirely
    inside the other.  `lifetime_select.nested` compares spellings and cannot see it, which is how
    a 37,849 MiB root container ended up in a family with four leaves.  A call's window does see
    it: containment in time is containment in fact.
    """
    order = sorted(calls, key=lambda c: (c.get("t_in_us", 0), -c.get("t_out_us", 0)))
    parent: Dict[str, str] = {}
    kids: Dict[str, List[str]] = {}
    stack: List[dict] = []
    for c in order:
        # containment outright, rather than "the previous one has not ended yet": a call that
        # starts on the microsecond its predecessor ended is the next sibling, not its child
        while stack and not (stack[-1].get("t_in_us", 0) <= c.get("t_in_us", 0)
                             and c.get("t_out_us", 0) <= stack[-1].get("t_out_us", 0)):
            stack.pop()
        p = stack[-1]["path"] if stack else ""
        parent[c["path"]] = p
        kids.setdefault(p, []).append(c["path"])
        kids.setdefault(c["path"], [])
        stack.append(c)
    return parent, {k: tuple(v) for k, v in kids.items()}


def contains(parent: Dict[str, str], outer: str, inner: str) -> bool:
    """Whether `outer` encloses `inner`, walking the window tree."""
    p = parent.get(inner, "")
    while p:
        if p == outer:
            return True
        p = parent.get(p, "")
    return False


@dataclass(frozen=True)
class Family:
    """Scopes that one measurement answers for."""

    key: str                     # stable within a profile; used as the cell id in cost tables
    name: str                    # module class
    members: Tuple[str, ...]     # scope paths, in execution order
    representative: str          # the member to measure: the one nearest the family's median
    forward_ms: float            # median profiled forward time of the members
    retained_mib: float          # median bytes kept for backward, MiB
    lexical_key: str             # `family_key` of the representative, for reporting only
    kind: str = "congruent"      # "congruent" (shapes identical) | "scaled" (same work, any size)
    _retained: Tuple[float, ...] = ()   # per member, aligned with `members`
    _forward: Tuple[float, ...] = ()

    def __len__(self) -> int:
        return len(self.members)

    @property
    def exact(self) -> bool:
        """Whether a measurement transfers as it stands, rather than through a ratio."""
        return self.kind == "congruent"

    def memory_scale(self, path: str) -> float:
        """What a saving measured on the representative is worth at `path`.

        Scaled by the member's own retained bytes: members of one family can differ in size even
        when they agree within tolerance, and CosmoFlow's `conv_seq.*` is the standing reminder
        that scaling by member count instead is how a family estimate goes badly wrong.
        """
        if not self.retained_mib:
            return 1.0
        try:
            own = self._retained[self.members.index(path)]
        except ValueError:
            return 1.0
        return own / self.retained_mib

    def time_scale(self, path: str) -> float:
        """What an added-time measured on the representative is worth at `path`."""
        if not self.forward_ms:
            return 1.0
        try:
            own = self._forward[self.members.index(path)]
        except ValueError:
            return 1.0
        return own / self.forward_ms

    def row(self) -> dict:
        return {"key": self.key, "kind": self.kind, "name": self.name, "members": list(self.members),
                "representative": self.representative, "forward_ms": round(self.forward_ms, 3),
                "retained_mib": round(self.retained_mib, 1), "lexical_key": self.lexical_key,
                "n": len(self.members),
                "retained_span_mib": [round(min(self._retained or [0.0]), 1),
                                      round(max(self._retained or [0.0]), 1)],
                "forward_span_ms": [round(min(self._forward or [0.0]), 3),
                                    round(max(self._forward or [0.0]), 3)]}


def _median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if not n:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _agrees(value: float, ref: float, tol: float, floor: float) -> bool:
    if max(abs(value), abs(ref)) <= floor:
        return True
    if ref == 0.0:
        return abs(value) <= floor
    return abs(value - ref) <= tol * abs(ref)


def _split(rows: List[dict], time_tol: float, mem_tol: float) -> List[List[dict]]:
    """Cut a structural group where its members stop behaving alike.

    Sorted by forward time, a new part starts at the first member that disagrees with the part's
    running median on either axis.  Deterministic, and it keeps the ordering of a stack intact,
    which matters because the parts that come out are still contiguous runs of blocks.
    """
    parts: List[List[dict]] = []
    cur: List[dict] = []
    for r in sorted(rows, key=lambda r: (r["forward_ms"], r["retained"], r["path"])):
        if not cur:
            cur = [r]
            continue
        t_ref = _median([x["forward_ms"] for x in cur])
        m_ref = _median([x["retained"] for x in cur])
        if _agrees(r["forward_ms"], t_ref, time_tol, MIN_TIMED_MS) \
                and _agrees(r["retained"], m_ref, mem_tol, MEM_FLOOR_MIB):
            cur.append(r)
        else:
            parts.append(cur)
            cur = [r]
    if cur:
        parts.append(cur)
    return parts


def _split_scaled(rows: List[dict], gap_factor: float = 8.0) -> List[List[dict]]:
    """Cut a scaled group where its sizes stop being a progression.

    Members of a scaled family are meant to differ in size, so the behavioural test of `_split`
    does not apply -- but "differs in size" is not the same as "unrelated".  CosmoFlow's five
    `Conv3DActMP` blocks step down by 4x each (23,760 to 93 MiB): a progression, and one
    measurement scaled along it is meaningful.  Enformer's leftover `Sequential`s are four scopes
    near 30 MiB and the whole 37,849 MiB transformer stack, which is not a progression but an
    outlier that happens to share a class and an input rank -- and treating a near-root container
    as a peer of a leaf is how a target stops being specific.

    So cut where the step between neighbours is far out of line with the family's own typical
    step.  A geometric progression has a constant step and survives whatever its total span; a
    container sitting on top of its own leaves does not.
    """
    ordered = sorted(rows, key=lambda r: (r["retained"], r["path"]))
    steps = []
    for a, b in zip(ordered, ordered[1:]):
        lo = max(a["retained"], MEM_FLOOR_MIB)
        steps.append(max(b["retained"], MEM_FLOOR_MIB) / lo)
    if not steps:
        return [ordered]
    typical = _median(steps)
    limit = max(gap_factor, gap_factor * typical)
    parts, cur = [], [ordered[0]]
    for step, r in zip(steps, ordered[1:]):
        if step > limit:
            parts.append(cur)
            cur = [r]
        else:
            cur.append(r)
    parts.append(cur)
    return parts


def _disjoint(paths: Sequence[str], parent: Dict[str, str]) -> List[str]:
    """Drop any member that encloses another member of the same family.

    A family whose members contain one another would let one measurement stand for a scope and
    for the scope inside it at once, counting the same computation twice.  The enclosing one goes,
    not the enclosed: a container is the less specific target, and a near-root container is not a
    target at all.  Path spelling is not consulted -- see `nest_tree`.
    """
    keep = [p for p in paths if not any(q != p and contains(parent, p, q) for q in paths)]
    return sorted(set(keep))


def detect(prof, timing: Dict[str, dict], calls: Optional[Iterable[dict]] = None,
           *, time_tol: float = TIME_TOL, mem_tol: float = MEM_TOL,
           min_members: int = 2) -> List[Family]:
    """Group a profile's scopes into families.

    `prof` is a `LifetimeProfile`, `timing` its `train["timing"]["forward_ms"]` wrapped per path
    (what `Planner` already holds), and `calls` the profile's forward call records -- taken from
    `prof.calls` when the profile kept them.

    Only paths that are scopes are considered: a module invoked more than once under one path is
    not a scope (`LifetimeProfile.repeated`), because there is no single window to attribute to
    it, and torchvision's bottleneck calling `self.relu` three times is exactly that case.
    """
    if calls is None:
        calls = getattr(prof, "calls", None) or []
    fwd = [c for c in calls if c.get("phase") == "forward" and c.get("path") is not None]
    parent, kids = nest_tree(fwd)
    klass = {c["path"]: c.get("name") for c in fwd}
    # what a scope is made of, as its direct children's classes in execution order. A class name
    # alone is not a computation: `Sequential` says nothing, and Enformer's stem, convolutional
    # tower and transformer are all `Sequential` on a rank-3 input while doing entirely different
    # work. Their contents are what tells them apart, and what two members of a scaled family
    # must share before one measurement may speak for the other.
    made_of = {p: tuple(klass.get(k) for k in kids.get(p, ())) for p in klass}

    rows: List[dict] = []
    for c in fwd:
        path = c["path"]
        scope = prof.scopes.get(path)
        if scope is None:                      # repeated call, or no window recorded
            continue
        ms = (timing.get(path) or {}).get("forward_ms")
        rows.append({"path": path, "name": c.get("name"), "order": c.get("t_in_us", 0),
                     "forward_ms": 0.0 if ms is None else float(ms),
                     "retained": float(getattr(scope, "retained", 0.0) or 0.0),
                     "shape_key": (c.get("name"),) + _shape_key(c),
                     "rank_key": (c.get("name"),) + _rank_key(c) + (made_of.get(path, ()),)})

    families: List[Family] = []
    grouped: set = set()

    def emit(part: List[dict], kind: str, tag: str) -> None:
        keep = set(_disjoint([r["path"] for r in part], parent))
        part = [r for r in part if r["path"] in keep]
        if len(part) < min_members:
            return
        part.sort(key=lambda r: r["order"])
        t_med = _median([r["forward_ms"] for r in part])
        m_med = _median([r["retained"] for r in part])
        # the representative is the member closest to the family's own middle, so a measurement
        # on it needs the least scaling to reach the others
        rep = min(part, key=lambda r: (abs(r["forward_ms"] - t_med) / max(t_med, MIN_TIMED_MS)
                                       + abs(r["retained"] - m_med) / max(m_med, MEM_FLOOR_MIB),
                                       r["path"]))
        families.append(Family(
            key=f"{part[0]['name']}#{len(part)}@{rep['path']}{tag}", name=part[0]["name"] or "?",
            members=tuple(r["path"] for r in part), representative=rep["path"],
            forward_ms=t_med, retained_mib=m_med, lexical_key=family_key(rep["path"]), kind=kind,
            _retained=tuple(r["retained"] for r in part),
            _forward=tuple(r["forward_ms"] for r in part)))
        grouped.update(r["path"] for r in part)

    # tier 1: identical shapes, then split where time or retention disagree
    by_shape: Dict[tuple, List[dict]] = {}
    for r in rows:
        by_shape.setdefault(r["shape_key"], []).append(r)
    for sig, group in sorted(by_shape.items(), key=lambda kv: str(kv[0])):
        for i, part in enumerate(_split(group, time_tol, mem_tol)):
            emit(part, "congruent", "" if i == 0 else f"/{i}")

    # tier 2: what tier 1 left over, grouped by the computation rather than its size. The
    # behavioural split of tier 1 does not apply -- disagreeing on size is the definition -- so
    # the guard here is that the sizes form a progression.
    by_rank: Dict[tuple, List[dict]] = {}
    for r in rows:
        if r["path"] in grouped:
            continue
        by_rank.setdefault(r["rank_key"], []).append(r)
    for sig, group in sorted(by_rank.items(), key=lambda kv: str(kv[0])):
        for i, part in enumerate(_split_scaled(group)):
            emit(sorted(part, key=lambda r: r["order"]), "scaled", "~" if i == 0 else f"~{i}")

    families.sort(key=lambda f: (-sum(f._retained), f.key))
    return families


def index(families: Sequence[Family]) -> Dict[str, Family]:
    """path -> its family, for asking whether two scopes are congruent in O(1)."""
    out: Dict[str, Family] = {}
    for f in families:
        for p in f.members:
            out[p] = f
    return out


def congruent(idx: Dict[str, Family], a: str, b: str) -> bool:
    """Whether an outcome measured at `a` may be carried to `b` without measuring it.

    This is the test the search uses to stop re-measuring symmetric siblings, and the same test
    that lets a rejection at one block block the rest of its stack.
    """
    fa, fb = idx.get(a), idx.get(b)
    return fa is not None and fb is not None and fa.key == fb.key


MIB = 1024.0 * 1024.0


def coverage(families: Sequence[Family], prof) -> dict:
    """How much of what the program keeps for backward the families account for.

    Each block is counted once.  Summing `Scope.retained` over scopes would not: a parent's
    retention already contains its children's, so a nested tree inflates both sides of the ratio
    and the answer means nothing.  `Scope.packed_only_here` is the blocks a scope keeps that no
    other scope keeps, which partitions the saved set, and `prof.saved_blocks` is that set.
    """
    def own(path: str) -> float:
        s = prof.scopes.get(path)
        ids = getattr(s, "packed_only_here", None) or [] if s is not None else []
        return sum(prof.blocks[k].size for k in ids) / MIB

    total = sum(prof.blocks[k].size for k in getattr(prof, "saved_blocks", []) or []) / MIB
    covered = sum(own(p) for f in families for p in f.members)
    exact = [f for f in families if f.exact]
    return {"families": len(families), "congruent": len(exact), "scaled": len(families) - len(exact),
            "members": sum(len(f) for f in families), "scopes": len(prof.scopes),
            "saved_mib": round(total, 1), "covered_mib": round(covered, 1),
            "covered_frac": round(covered / total, 4) if total else None}
