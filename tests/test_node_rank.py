"""The node-selection entry point, on the hand-built A, B, C step.

The three arms must differ in the ORDER of the nodes and in nothing else: the same eligible
set, the same candidates, the same planner behind the gate. These tests pin that, and pin the
two things that would quietly make the ablation meaningless -- a container scope unlocking its
whole subtree, and the random arm drawing from the global generator the training code uses.
"""

import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from peaktriage.plan.lifetime_model import LifetimeProfile  # noqa: E402
from peaktriage.plan.lifetime_select import Candidate, Planner  # noqa: E402
from peaktriage.plan.node_rank import (  # noqa: E402
    ARMS, NodeGate, anchor_scopes, is_transient, live_at_peak_mib, node_rows, order_scopes)
from tests.test_lifetime_model import nograd, step  # noqa: E402

# A is dear, B and C are cheap: the time denominator has something to do
TIMING = {"A": {"forward_ms": 10.0, "rng_draws": 0}, "B": {"forward_ms": 1.0, "rng_draws": 0},
          "C": {"forward_ms": 1.0, "rng_draws": 0}}


def planner():
    return Planner(LifetimeProfile(step(), nograd()), TIMING, chunks=())


def cands(p):
    return [r["candidate"] for r in p.checkpoint_candidates() if not r["blockers"]]


def test_r_live_is_what_the_scope_keeps_that_is_still_alive_at_the_peak():
    p = planner()
    event = int(p.cause["event"])
    # every block keeps 9 MiB for the backward; the peak is inside C's backward, by which time
    # nothing has been freed yet, so all three are still live
    for name in ("A", "B", "C"):
        assert live_at_peak_mib(p.prof, name, event) == pytest.approx(9.0)


def test_the_gap_truncates_the_numerator_but_not_the_eligible_set():
    p = planner()
    wide = node_rows(p, cands(p), gap=1000.0)
    tight = node_rows(p, cands(p), gap=4.0)
    assert {r["scope"] for r in wide if r["eligible"]} == {r["scope"] for r in tight if r["eligible"]}
    assert max(r["b_mib"] for r in tight if r["eligible"]) == pytest.approx(4.0)


def test_the_time_term_is_the_only_difference_between_the_two_scored_arms():
    p = planner()
    rows = node_rows(p, cands(p), gap=1000.0)
    full = order_scopes(rows, "full_score", 0)
    no_time = order_scopes(rows, "no_time", 0)
    assert sorted(full) == sorted(no_time)
    # the three scopes keep the same 9 MiB, so without the denominator the order is the stable
    # scope id; with it, the two cheap scopes come before the dear one
    assert no_time == ["A", "B", "C"]
    assert full.index("B") < full.index("A") and full.index("C") < full.index("A")


def test_every_arm_ranks_the_same_eligible_set():
    p = planner()
    rows = node_rows(p, cands(p), gap=1000.0)
    sets = {arm: sorted(order_scopes(rows, arm, 7)) for arm in ARMS}
    assert len({tuple(v) for v in sets.values()}) == 1


def test_the_random_arm_uses_its_own_generator():
    p = planner()
    rows = node_rows(p, cands(p), gap=1000.0)
    random.seed(99)
    before = random.random()
    a = order_scopes(rows, "random_order", 2701)
    random.seed(99)
    random.random()
    b = order_scopes(rows, "random_order", 2701)
    random.seed(99)
    assert a == b                      # the same rank seed gives the same order
    assert before == random.random()   # and drawing it did not move the global generator


def test_the_gate_serves_a_batch_at_a_time_and_only_admits_what_it_served():
    p = planner()
    cs = cands(p)
    gate = NodeGate("full_score", k=1)
    gate.refresh(p, cs, gap=1000.0, why="test")
    first = gate.serve_next()
    assert len(first) == 1
    allowed = gate.allowed(cs)
    assert allowed and all(c.paths == first for c in allowed)
    gate.serve_next()
    assert len(gate.allowed(cs)) > len(allowed)


def test_serving_a_container_does_not_unlock_its_subtree():
    """A candidate belongs to the node it is an alternative for, not to every scope under it."""
    child = Candidate("checkpoint", (("checkpoint", "P.child", 1, False),), 1.0)
    decomposition = Candidate("checkpoint_children:2",
                              (("checkpoint", "P.child", 1, False), ("checkpoint", "P.other", 1, False)),
                              2.0, ("decomposes:P",))
    assert anchor_scopes(child) == ["P.child"]
    assert anchor_scopes(decomposition) == ["P"]
    gate = NodeGate("full_score", k=4)
    gate.served = ["P"]
    allowed = gate.allowed([child, decomposition])
    assert allowed == [decomposition]


def test_transient_candidates_are_never_gated():
    gate = NodeGate("full_score", k=4)
    gate.served = []
    sdpa = Candidate("sdpa", (("sdpa", "A", 1, False),), 0.0)
    cap = Candidate("conv_cap:512", (("conv_cap", "A", 1, False),), 0.0)
    assert is_transient("sdpa") and is_transient("conv_cap:512") and is_transient("kernel:x")
    assert gate.allowed([sdpa, cap]) == [sdpa, cap]


def test_a_transient_candidate_gets_no_retention_score():
    p = planner()
    sdpa = Candidate("sdpa", (("sdpa", "A", 1, False),), 0.0)
    rows = node_rows(p, cands(p) + [sdpa], gap=1000.0)
    t = [r for r in rows if r["kind"] == "transient"]
    assert len(t) == 1 and t[0]["r_live_mib"] is None and t[0]["score_mib_per_ms"] is None


def test_an_unknown_arm_is_refused():
    with pytest.raises(ValueError):
        order_scopes([], "cheapest", 0)
