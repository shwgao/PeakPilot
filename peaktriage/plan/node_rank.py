"""The node-selection entry point every arm goes through.

Section 4.3 ranks a retention node by

    S(v) = min(R_live(v), G) / max(T(v), epsilon)

with R_live(v) the intermediates the node keeps for the backward that are still
live at the peak event -- returned outputs already discounted, because
`LifetimeProfile` drops a call's own outputs from `Scope.saved` -- T(v) the
profiled forward time of the node, G the memory gap still to close, and epsilon
a floor on very short calls (1 ms).

This module turns that ranking into something that actually restricts the
search. `NodeGate` hands the strategy matcher a *shortlist*: the next k eligible
retention scopes in rank order, plus every transient-path candidate, which all
arms keep identically because a transient opportunity is not scored by
retention (Section 4.3's second paragraph). Only when a round produces no new
legal proposal does the gate read the next batch. Exporting a ranking and then
letting the planner scan every node again would not be using the ranking, which
is the whole point of the ablation.

The three arms differ in `order` and in nothing else:

  full_score    min(R_live, G) / max(T, eps), descending
  no_time       min(R_live, G), descending -- the gap truncation is kept, the
                time denominator is removed
  random_order  a seeded permutation of the SAME eligible set

Ties break on the stable scope id in every arm, so `no_time` never reaches for
the time term it is supposed to be missing.
"""

import random
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

EPSILON_MS = 1.0
TOL_MIB = 1.0
ARMS = ("full_score", "no_time", "random_order")
# a candidate on the transient path: its opportunity is a temporary allocation, not retention, so
# it carries no R_live and is never ranked. Every arm sees all of them, always.
TRANSIENT_LABELS = ("sdpa", "kernel:", "conv_cap:")


def is_transient(label: str) -> bool:
    return any(label == t or label.startswith(t) for t in TRANSIENT_LABELS)


def anchor_scopes(c) -> List[str]:
    """The scopes that must be served before this candidate may be proposed.

    A candidate belongs to the node it is an alternative FOR, which is not always the set of
    paths it edits. `checkpoint_children:N` edits a scope's children but is the decomposition of
    that scope -- one of the alternatives the tree offers at it -- so it is anchored there, and
    its note records which scope that is. Everything else is anchored at the paths it edits.

    Anchoring matters: if serving a scope admitted its whole subtree, serving one container near
    the root would unlock the entire model and the ranking would not be selecting nodes at all.
    On Enformer that is the difference between the `no_time` arm planning over 134 candidates
    and over the 15 that its four served scopes actually offer.
    """
    for n in c.notes:
        if n.startswith("decomposes:"):
            return [n.split(":", 1)[1]]
    return list(dict.fromkeys(c.paths))


def live_at_peak_mib(prof, path: str, event: int) -> Optional[float]:
    """R_live: what the scope keeps for the backward that is still alive at the peak event.

    `Scope.saved` is built without the call's own returned tensors (`b.addr not in outs`), so the
    output discount is already applied here; `Scope.n_outputs` says whether the profile saw any
    outputs to discount, and a scope with none is reported as missing that evidence rather than
    as having had a zero discount applied.
    """
    s = prof.scopes.get(path)
    if s is None:
        return None
    ids = np.array(s.saved, dtype=int)
    if ids.size == 0:
        return 0.0
    alive = (prof._ia[ids] <= event) & (prof._if[ids] > event)
    return float(prof._sz[ids][alive].sum() / (1024.0 ** 2))


def node_rows(planner, cands: Sequence, gap: float, epsilon_ms: float = EPSILON_MS) -> List[dict]:
    """One row per scope that at least one candidate in `cands` can edit.

    Every scope a candidate touches gets a row, eligible or not, with the reason it is not
    eligible when it is not. Nothing is dropped silently and unknown liveness is not read as zero.
    """
    prof = planner.prof
    event = int(planner.cause["event"])
    t_peak = float(planner.t_peak)
    by_path: Dict[str, List] = {}
    transient: List = []
    for c in cands:
        if is_transient(c.label):
            transient.append(c)
            continue
        for p in anchor_scopes(c):
            by_path.setdefault(p, []).append(c)
    rows = []
    for path in sorted(by_path):
        s = prof.scopes.get(path)
        reasons = []
        if s is None:
            rows.append({"scope": path, "kind": "retention", "eligible": False,
                         "exclusion": ["scope_not_in_profile"], "r_live_mib": None, "forward_ms": None,
                         "labels": sorted({c.label for c in by_path[path]})})
            continue
        r_live = live_at_peak_mib(prof, path, event)
        t_ms = planner.forward_ms(path)
        liveness = "measured"
        if s.n_saved_rows == 0 and s.growth_train > TOL_MIB:
            # the window grew and no saved-tensor record explains it: the liveness of what it
            # keeps is unknown, which is not the same as knowing it keeps nothing
            liveness = "unknown"
            reasons.append("unknown_peak_liveness")
        if s.t_in <= t_peak <= s.t_out:
            reasons.append("witness_inside_scope")
        if s.n_outputs == 0:
            reasons.append("missing_output_evidence")
        if t_ms is None:
            reasons.append("no_forward_time")
        if liveness != "unknown" and (r_live or 0.0) <= TOL_MIB:
            reasons.append("not_live_at_peak")
        if not any(c for c in by_path[path]):
            reasons.append("no_executable_strategy")
        b = None if r_live is None else min(r_live, gap) if gap is not None else r_live
        denom = None if t_ms is None else max(t_ms, epsilon_ms)
        rows.append({
            "scope": path, "kind": "retention", "module": prof.names.get(path, ""),
            "parent": path.rsplit(".", 1)[0] if "." in path else "",
            "r_live_mib": r_live, "retained_mib": s.retained, "forward_ms": t_ms,
            "gap_mib": gap, "b_mib": b, "epsilon_ms": epsilon_ms,
            "score_mib_per_ms": (b / denom) if (b is not None and denom) else None,
            "liveness": liveness, "n_outputs": s.n_outputs, "n_saved_rows": s.n_saved_rows,
            "eligible": not reasons, "exclusion": sorted(set(reasons)),
            "labels": sorted({c.label for c in by_path[path]}),
            "action_ids": sorted({c.label + "@" + ",".join(sorted(c.paths)) for c in by_path[path]}),
            "repeated_call_policy": "the profile keeps one scope per module path; a path called "
                                    "more than once is dropped from it, identically for every arm",
        })
    for c in transient:
        rows.append({"scope": c.paths[0], "kind": "transient", "module": prof.names.get(c.paths[0], ""),
                     "parent": "", "r_live_mib": None, "forward_ms": planner.forward_ms(c.paths[0]),
                     "gap_mib": gap, "b_mib": None, "score_mib_per_ms": None, "liveness": "n/a",
                     "eligible": True, "exclusion": [], "labels": [c.label],
                     "action_ids": [c.label + "@" + ",".join(sorted(c.paths))],
                     "note": "transient path: kept by every arm, never ranked by retention"})
    return rows


def order_scopes(rows: Sequence[dict], arm: str, rng_seed: int) -> List[str]:
    """The eligible retention scopes, in this arm's order. The set is identical in all three."""
    if arm not in ARMS:
        raise ValueError(f"arm: {arm}")
    live = [r for r in rows if r["kind"] == "retention" and r["eligible"]]
    if arm == "random_order":
        # its own generator: the training RNG must not move because an arm reshuffles nodes
        rng = random.Random(rng_seed)
        paths = sorted(r["scope"] for r in live)
        rng.shuffle(paths)
        return paths
    if arm == "full_score":
        key = lambda r: (-(r["score_mib_per_ms"] or 0.0), r["scope"])
    else:                                    # no_time: the same numerator, no denominator
        key = lambda r: (-(r["b_mib"] or 0.0), r["scope"])
    return [r["scope"] for r in sorted(live, key=key)]


class NodeGate:
    """Serves the strategy matcher `k` new eligible scopes at a time, in the arm's order.

    `allowed(cands)` is the only way candidates reach the planner while the gate is on: a
    candidate passes when every scope it edits is inside a scope already served, or when it is
    on the transient path. Composite candidates (a scope's children, a whole depth) therefore
    become reachable exactly when the scopes they cover have been served, which keeps a parent
    and its children competing alternatives rather than one arm's private shortcut.
    """

    def __init__(self, arm: str, k: int = 4, rng_seed: int = 0, epsilon_ms: float = EPSILON_MS):
        self.arm, self.k, self.rng_seed, self.epsilon_ms = arm, k, rng_seed, epsilon_ms
        self.served: List[str] = []
        self.order: List[str] = []
        self.rows: List[dict] = []
        self.snapshots: List[dict] = []
        self.exhausted = False

    def refresh(self, planner, cands: Sequence, gap: float, why: str) -> dict:
        """Re-rank on the current profile. Scopes already served stay served."""
        self.rows = node_rows(planner, cands, gap, self.epsilon_ms)
        self.order = order_scopes(self.rows, self.arm, self.rng_seed)
        snap = {"why": why, "arm": self.arm, "rng_seed": self.rng_seed, "gap_mib": gap,
                "epsilon_ms": self.epsilon_ms, "served": list(self.served),
                "n_eligible": len(self.order), "n_rows": len(self.rows),
                "order": [{"rank": i + 1, "scope": p} for i, p in enumerate(self.order)],
                "rows": self.rows}
        self.snapshots.append(snap)
        return snap

    def pending(self) -> List[str]:
        return [p for p in self.order if p not in self.served]

    def serve_next(self) -> List[str]:
        """The next batch of k scopes, or [] when the ranking is used up."""
        batch = self.pending()[: self.k]
        if not batch:
            self.exhausted = True
        self.served.extend(batch)
        return batch

    def allowed(self, cands: Iterable) -> List:
        served = set(self.served)
        out = []
        for c in cands:
            if is_transient(c.label) or all(p in served for p in anchor_scopes(c)):
                out.append(c)
        return out

    def state(self) -> dict:
        return {"arm": self.arm, "shortlist_size": self.k, "rng_seed": self.rng_seed,
                "epsilon_ms": self.epsilon_ms, "served": list(self.served),
                "exhausted": self.exhausted, "snapshots": len(self.snapshots)}
