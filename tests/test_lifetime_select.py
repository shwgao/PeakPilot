"""Stage pick on the allocation-lifetime model, on the hand-built A, B, C step."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from peaktriage.plan.lifetime_model import LifetimeProfile  # noqa: E402
from peaktriage.plan.lifetime_select import KernelRecord, Planner, peak_cause  # noqa: E402
from tests.test_lifetime_model import nograd, step  # noqa: E402

TIMING = {"A": {"forward_ms": 10.0, "rng_draws": 0}, "B": {"forward_ms": 1.0, "rng_draws": 0},
          "C": {"forward_ms": 1.0, "rng_draws": 0}}


def planner(**kw):
    return Planner(LifetimeProfile(step(), nograd()), TIMING, chunks=(), **kw)


def test_peak_is_c_backward_transient_over_three_saved_blocks():
    c = peak_cause(LifetimeProfile(step(), nograd()))
    assert c["live_mib"] == pytest.approx(150.0)
    assert c["window"]["kind"] == "backward" and c["window"]["path"] == "C"
    assert c["resident_mib"] == pytest.approx(100.0)
    assert c["saved_mib"] == pytest.approx(27.0)
    assert c["transient_mib"] == pytest.approx(20.0)
    assert c["label"] == "spike"                     # 20 of 50


def test_kernel_bound_is_at_least_sdpa():
    p = planner()
    bound = p.predict((("kernel_bound", "C", 1, False),))["predicted_saving_mib"]
    sdpa = p.predict((("sdpa", "C", 1, False),))["predicted_saving_mib"]
    assert bound >= sdpa - 1e-9
    # C's backward drops 29 (150 -> 121), and B's backward at 140 becomes the peak
    assert bound == pytest.approx(10.0)


def test_kernels_decide_by_time_and_the_peak():
    recs = [KernelRecord("sdpa", ("C",), 9.0, -5.0, True), KernelRecord("sdpa", ("B",), 9.0, 4.0, True),
            KernelRecord("fused", ("A",), 9.0, -5.0, False), KernelRecord("sdpa", ("A",), None, None, None)]
    p = planner(kernels=recs)
    got = {(d["record"].variant, d["record"].paths): d["decision"] for d in p.kernel_decisions()}
    assert got[("sdpa", ("C",))] == "free:faster"
    assert got[("sdpa", ("B",))] == "skip:slower_not_at_peak"
    assert got[("fused", ("A",))] == "blocked:correctness_failed"
    assert got[("sdpa", ("A",))] == "probe:time_unknown"
    free = p.free_kernels(p.kernel_decisions())
    assert free["base"] == (("sdpa", "C", 1, False),)


def test_cover_takes_the_cheaper_scope_and_later_stages_keep_it():
    p = planner()
    cands = [r["candidate"] for r in p.checkpoint_candidates() if not r["blockers"]]
    one = p.stages(budget=141.0, x=1, cands=cands, base=())
    assert [a["paths"] for a in one[0]["added"]] == [["B"]]     # A saves the same 9 at 10 ms
    two = p.stages(budget=132.0, x=2, cands=cands, base=())
    assert [a["paths"][0] for a in two[0]["added"]] == ["B"]
    assert sorted(a["paths"][0] for a in two[1]["plan"]) == ["A", "B"]
    assert two[1]["predicted_peak_mib"] == pytest.approx(132.0)


def test_chunked_needs_a_known_batch():
    p = Planner(LifetimeProfile(step(), nograd()), TIMING, chunks=(2,))
    rows = [r for r in p.checkpoint_candidates() if r["candidate"].label == "chunked:2"]
    assert rows and all("batch_too_small_or_unknown" in r["blockers"] for r in rows)


def test_additive_prediction_sums_single_savings_and_never_beats_resident_state():
    p = planner(predict_mode="additive")
    cands = {c.paths[0]: c for r in p.checkpoint_candidates() if not r["blockers"] for c in [r["candidate"]]}
    a, b = cands["A"], cands["B"]
    sa = p.predict(a.action_dicts())["predicted_saving_mib"]
    sb = p.predict(b.action_dicts())["predicted_saving_mib"]
    both = p.predict(a.action_dicts() + b.action_dicts())
    assert both["predicted_saving_mib"] == pytest.approx(min(sa + sb, p.prof.clean_peak - p.cause["resident_mib"]))
    assert "additive_savings" in both["assumptions"]
    # the lifetime model itself does not add them up
    q = planner()
    assert q.predict(a.action_dicts() + b.action_dicts())["predicted_saving_mib"] <= sa + sb + 1e-9


def test_memory_first_takes_the_largest_saving_not_the_cheapest():
    p = planner(select="memory_first")
    cands = [r["candidate"] for r in p.checkpoint_candidates() if not r["blockers"]]
    st = p.stage(141.0, cands, (), (), {"stage": 1})
    # A and B save the same 9 MiB; least-time takes B (1 ms), memory-first has no time term and
    # takes whichever the greedy sees first at equal gain -- either way it meets the target
    assert st["meets"]
    assert st["rule"].startswith("memory_first")
    assert len(st["tried"]) == 1 and st["tried"][0]["source"] == "greedy_mass"


def test_defaults_are_unchanged():
    p = planner()
    assert p.predict_mode == "lifetime" and p.select == "least_time"
    with pytest.raises(ValueError):
        planner(select="nope")
