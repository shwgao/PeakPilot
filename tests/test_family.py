"""Family detection on hand-built profiles: what one measurement is allowed to speak for."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from peaktriage.plan import family as F  # noqa: E402
from peaktriage.plan.lifetime_model import LifetimeProfile  # noqa: E402

M = 1024 ** 2


def build(specs, span=10):
    """A profile from `(path, klass, in_shape, kept_mib, [t_in, t_out])` rows.

    Each row keeps `kept_mib` alive past its own window, so it lands in `Scope.retained`, and
    returns one tensor of the same size so `_shape_key` has an output count to work with.
    Windows default to consecutive, non-overlapping spans; pass them to nest one row inside
    another, which is how the aliased-path case is written.
    """
    ev, calls, saved = [], [], []
    addr = [1000]
    t = [10]

    def alloc(us, mib):
        addr[0] += 1
        a = addr[0] * M
        ev.append(["alloc", a, int(mib * M), us, []])
        return a

    for row in specs:
        path, klass, shape, kept_mib = row[:4]
        t_in, t_out = row[4] if len(row) > 4 else (t[0], t[0] + span)
        t[0] = max(t[0], t_out) + 1        # a gap, so consecutive siblings do not touch
        out = alloc(t_in + 1, 1)
        kept = alloc(t_in + 2, kept_mib)
        calls.append({"path": path, "name": klass, "phase": "forward",
                      "t_in_us": t_in, "t_out_us": t_out, "mem_in": 0, "mem_out": 0,
                      "input_shapes": [list(shape)], "inputs": [], "outputs": [[out, M]]})
        saved.append({"t_us": t_in + 2, "phase": "forward", "scope": path, "scopes": [path],
                      "shape": [2, 4, 4], "dtype": "torch.float32", "cuda": True,
                      "ptr": kept, "nbytes": int(kept_mib * M), "unpack_us": 10_000 - t_in})
    end = t[0] + 100
    for e in list(ev):
        ev.append(["free_completed", e[1], e[2], end, []])
    total = sum(e[2] for e in ev if e[0] == "alloc") / M
    return {"meta": {}, "peak": {"clean_bytes": int((100 + total) * M),
                                 "recorded_bytes": int((100 + total) * M)},
            "baseline_bytes": 100 * M, "events": ev, "calls": calls, "saved": saved,
            "phases": [{"name": "forward", "t_in_us": 10, "t_out_us": end}]}


def detect(specs, timing, **kw):
    prof = LifetimeProfile(build(specs))
    return prof, F.detect(prof, {p: {"forward_ms": ms} for p, ms in timing.items()}, **kw)


def keyed(fams):
    return {(f.name, len(f), f.kind): f for f in fams}


# ---------------------------------------------------------------- tier 1

def test_identical_blocks_become_one_congruent_family():
    specs = [(f"blocks.{i}", "Block", (4, 8, 8), 100.0) for i in range(4)]
    _, fams = detect(specs, {f"blocks.{i}": 5.0 for i in range(4)})
    assert len(fams) == 1
    f = fams[0]
    assert f.kind == "congruent" and f.members == tuple(f"blocks.{i}" for i in range(4))
    assert f.retained_mib == pytest.approx(100.0)
    assert f.representative in f.members


def test_one_odd_block_splits_off_and_the_rest_stay_together():
    # same class and shapes, but one keeps twice what its siblings keep: a measurement on a
    # sibling would promise double what this one delivers, which is SAM's two SamVisionLayer
    # groups in miniature (4,862 MiB against 1,323 at the same class)
    specs = [(f"blocks.{i}", "Block", (4, 8, 8), 100.0) for i in range(3)]
    specs.append(("blocks.3", "Block", (4, 8, 8), 200.0))
    _, fams = detect(specs, {f"blocks.{i}": 5.0 for i in range(4)}, min_members=1)
    sizes = sorted(len(f) for f in fams)
    assert sizes == [1, 3]
    big = next(f for f in fams if len(f) == 1)
    assert big.members == ("blocks.3",) and big.retained_mib == pytest.approx(200.0)


def test_same_memory_but_a_slower_member_splits_too():
    specs = [(f"blocks.{i}", "Block", (4, 8, 8), 100.0) for i in range(4)]
    timing = {f"blocks.{i}": 5.0 for i in range(4)}
    timing["blocks.2"] = 25.0        # five times the forward: not the same computation
    _, fams = detect(specs, timing, min_members=1)
    assert sorted(len(f) for f in fams) == [1, 3]


def test_different_input_shapes_are_not_congruent():
    specs = [("a", "Block", (4, 8, 8), 100.0), ("b", "Block", (4, 16, 16), 100.0)]
    _, fams = detect(specs, {"a": 5.0, "b": 5.0}, min_members=1)
    assert all(f.kind != "congruent" or len(f) == 1 for f in fams)


# ---------------------------------------------------------------- tier 2

def test_a_halving_stage_stack_is_one_scaled_family():
    # CosmoFlow's conv_seq: five levels, each a quarter of the one before
    specs = [(f"conv.{i}", "Stage", (165, 8, 128 >> i), 1600.0 / (4 ** i)) for i in range(5)]
    _, fams = detect(specs, {f"conv.{i}": 8.0 / (2 ** i) for i in range(5)})
    assert len(fams) == 1
    f = fams[0]
    assert f.kind == "scaled" and len(f) == 5
    assert not f.exact


def test_scaled_members_rebuild_their_own_numbers_from_the_representative():
    specs = [(f"conv.{i}", "Stage", (165, 8, 128 >> i), 1600.0 / (4 ** i)) for i in range(5)]
    _, fams = detect(specs, {f"conv.{i}": 8.0 / (2 ** i) for i in range(5)})
    f = fams[0]
    # the representative sits at the family's median; a member four times its size is worth
    # four times the saving, and that ratio -- not a count -- is what transfers
    assert f.memory_scale("conv.0") == pytest.approx(f._retained[0] / f.retained_mib)
    assert f.memory_scale(f.representative) == pytest.approx(1.0)
    assert f.time_scale(f.representative) == pytest.approx(1.0)
    assert f.memory_scale("not.a.member") == 1.0


def test_an_outlier_is_not_a_progression():
    # four leaves near 30 MiB and one 37 GB container: same class, same rank, no progression
    specs = [(f"s.{i}", "Sequential", (3, 8, 8), 30.0) for i in range(4)]
    specs.append(("big", "Sequential", (3, 8, 8), 37000.0))
    _, fams = detect(specs, {**{f"s.{i}": 1.0 for i in range(4)}, "big": 300.0}, min_members=1)
    assert sorted(len(f) for f in fams) == [1, 4]
    assert next(f for f in fams if len(f) == 1).members == ("big",)


def test_a_generic_class_is_not_a_computation():
    # two `Sequential`s on the same rank doing entirely different work: Enformer's stem against
    # its transformer. Only their contents tell them apart.
    specs = [("stem", "Sequential", (3, 8, 8), 100.0, (10, 100)),
             ("stem.0", "Conv1d", (3, 8, 8), 10.0, (11, 20)),
             ("trunk", "Sequential", (3, 8, 8), 400.0, (200, 300)),
             ("trunk.0", "Attention", (3, 8, 8), 40.0, (210, 220))]
    _, fams = detect(specs, {"stem": 5.0, "stem.0": 1.0, "trunk": 5.0, "trunk.0": 1.0},
                     min_members=2)
    assert all({"stem", "trunk"} - set(f.members) for f in fams), \
        "a Conv1d stage and an Attention stage are not one family"


# ---------------------------------------------------------------- containment

def test_a_container_never_shares_a_family_with_what_runs_inside_it():
    # Enformer aliases its stages: `_trunk` holds the modules also reachable as `stem` and
    # `transformer`, so no path prefix relates them -- only the execution window does
    specs = [("_trunk", "Stage", (3, 8, 8), 900.0, (10, 400)),
             ("stem", "Stage", (3, 8, 8), 300.0, (20, 100)),
             ("transformer", "Stage", (3, 8, 8), 600.0, (110, 390))]
    prof, fams = detect(specs, {"_trunk": 30.0, "stem": 10.0, "transformer": 20.0}, min_members=2)
    members = {p for f in fams for p in f.members}
    assert "_trunk" not in members
    assert {"stem", "transformer"} <= members


def test_nest_tree_reads_containment_from_the_window_not_the_path():
    prof = LifetimeProfile(build([("_trunk", "S", (3, 8, 8), 9.0, (10, 400)),
                                  ("stem", "S", (3, 8, 8), 3.0, (20, 100))]))
    parent, kids = F.nest_tree(prof.calls)
    assert parent["stem"] == "_trunk"
    assert kids["_trunk"] == ("stem",)


# ---------------------------------------------------------------- transfer

def test_congruent_lets_one_rejection_answer_for_the_whole_stack():
    specs = [(f"blocks.{i}", "Block", (4, 8, 8), 100.0) for i in range(8)]
    _, fams = detect(specs, {f"blocks.{i}": 5.0 for i in range(8)})
    idx = F.index(fams)
    assert F.congruent(idx, "blocks.0", "blocks.6")
    assert not F.congruent(idx, "blocks.0", "nowhere")


def test_coverage_counts_each_saved_block_once():
    specs = [(f"blocks.{i}", "Block", (4, 8, 8), 100.0) for i in range(4)]
    prof, fams = detect(specs, {f"blocks.{i}": 5.0 for i in range(4)})
    cov = F.coverage(fams, prof)
    assert cov["covered_mib"] == pytest.approx(400.0)
    assert cov["covered_frac"] == pytest.approx(1.0)
    assert cov["congruent"] == 1 and cov["scaled"] == 0
