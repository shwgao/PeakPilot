"""Allocation-lifetime model on a hand-built step: A, B, C in sequence, backward in reverse."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from peaktriage.plan.lifetime_model import LifetimeProfile  # noqa: E402

M = 1024 ** 2


def step(bwd_transient=20, early_input=0):
    """Each block: 1 MiB output, 9 MiB saved, 5 MiB forward transient; backward
    allocates `bwd_transient` MiB, then frees what the block kept. With
    `early_input`, C also reads a tensor made just before it and freed right
    after the forward, which nothing saves."""
    ev, calls, saved = [], [], []
    addr = [1000]

    def alloc(t, size):
        addr[0] += 1
        ev.append(["alloc", addr[0] * M, size * M, t, []])
        return addr[0] * M

    def free(t, a, size):
        ev.append(["free_requested", a, size * M, t, []])
        ev.append(["free_completed", a, size * M, t, []])

    blocks = {}
    extra = None
    for name, t0 in (("A", 10), ("B", 20), ("C", 30)):
        if name == "C" and early_input:
            extra = alloc(29, early_input)
        out = alloc(t0 + 1, 1)
        kept = alloc(t0 + 2, 9)
        tmp = alloc(t0 + 3, 5)
        free(t0 + 4, tmp, 5)
        calls.append({"path": name, "name": "Blk", "phase": "forward", "t_in_us": t0, "t_out_us": t0 + 10,
                      "mem_in": 0, "mem_out": 0, "outputs": [[out, M]],
                      "inputs": [[extra, early_input * M]] if (name == "C" and extra) else []})
        saved.append({"t_us": t0 + 2, "phase": "forward", "scope": name, "scopes": ["", name],
                      "shape": [2, 16, 16], "dtype": "torch.float32", "cuda": True,
                      "ptr": kept, "nbytes": 9 * M, "unpack_us": {"A": 71, "B": 61, "C": 51}[name]})
        blocks[name] = (out, kept)
    calls.append({"path": "", "name": "Model", "phase": "forward", "t_in_us": 10, "t_out_us": 40,
                  "mem_in": 0, "mem_out": 0, "outputs": [[blocks["C"][0], M]]})
    if extra:
        free(41, extra, early_input)
    loss = alloc(41, 10)
    free(42, loss, 10)
    for name, t0 in (("C", 50), ("B", 60), ("A", 70)):
        g = alloc(t0 + 2, bwd_transient)
        free(t0 + 3, g, bwd_transient)
        free(t0 + 4, blocks[name][1], 9)
        free(t0 + 5, blocks[name][0], 1)
    phases = [{"name": "forward", "t_in_us": 10, "t_out_us": 40}, {"name": "loss", "t_in_us": 40, "t_out_us": 45},
              {"name": "backward", "t_in_us": 50, "t_out_us": 80}]
    return {"meta": {}, "peak": {"clean_bytes": 150 * M, "recorded_bytes": 150 * M},
            "baseline_bytes": 100 * M, "events": ev, "calls": calls, "saved": saved, "phases": phases}


def nograd():
    ev, calls = [], []
    for i, (name, t0) in enumerate((("A", 10), ("B", 20), ("C", 30))):
        a = (2000 + i) * M
        ev.append(["alloc", a, 6 * M, t0 + 1, []])
        ev.append(["free_completed", a, 6 * M, t0 + 2, []])
        calls.append({"path": name, "name": "Blk", "phase": "forward", "t_in_us": t0, "t_out_us": t0 + 10})
    return {"meta": {}, "peak": {"clean_bytes": 106 * M, "recorded_bytes": 106 * M},
            "baseline_bytes": 100 * M, "events": ev, "calls": calls, "saved": [], "phases": []}


def test_replay_and_masses():
    p = LifetimeProfile(step(), nograd())
    assert p.replay_peak == pytest.approx(150.0)
    assert not p.notes
    a = p.scopes["A"]
    assert a.retained == pytest.approx(9.0)          # output excluded
    assert a.growth_train == pytest.approx(15.0)
    assert a.growth_nograd == pytest.approx(6.0)
    assert (a.t_r, a.t_end) == (71, 74)


def test_checkpoint_frees_the_stored_span_but_not_inside_its_own_backward():
    p = LifetimeProfile(step(), nograd())
    assert p.predict([{"kind": "checkpoint", "path": "A"}])["predicted_saving_mib"] == pytest.approx(9.0)
    assert p.predict([{"kind": "checkpoint", "path": "C"}])["predicted_saving_mib"] == pytest.approx(0.0)
    both = p.predict([{"kind": "checkpoint", "path": "A"}, {"kind": "checkpoint", "path": "B"}])
    assert both["predicted_saving_mib"] == pytest.approx(18.0)


def test_rebuild_binds_when_the_backward_transient_is_small():
    p = LifetimeProfile(step(bwd_transient=0), nograd())
    # peak is now the loss spike at 140; checkpointing A, B, C removes 27 there,
    # and C's rebuild (130 - 9 - 18 + 15 = 118) becomes the highest point
    pred = p.predict([{"kind": "checkpoint", "path": x} for x in "ABC"])
    assert pred["binding"]["kind"] == "rebuild"
    assert pred["predicted_saving_mib"] == pytest.approx(150 - 118 - 10)   # replay peak here is 140


def test_chunked_holds_the_backward_one_chunk_at_a_time():
    p = LifetimeProfile(step(), nograd())
    pred = p.predict([{"kind": "chunked", "path": "C", "chunks": 2}])
    # C's backward held 9 kept + 20 transient -> 14.5; B's backward at 140 binds
    assert pred["predicted_saving_mib"] == pytest.approx(10.0)


def test_sdpa_removes_blocks_sized_like_a_saved_square_tensor():
    p = LifetimeProfile(step(), nograd())
    pred = p.predict([{"kind": "sdpa", "path": "C"}])
    assert pred["predicted_saving_mib"] == pytest.approx(9.0)


def test_checkpoint_keeps_an_input_the_original_freed_after_the_forward():
    p = LifetimeProfile(step(early_input=4), nograd())
    assert p.scopes["C"].inputs
    # the 4 MiB input now lives until C's backward is done, through C's 150 MiB peak
    assert p.predict([{"kind": "checkpoint", "path": "C"}])["predicted_saving_mib"] == pytest.approx(-4.0)


def test_nested_or_unknown_members_are_refused():
    p = LifetimeProfile(step(), nograd())
    assert not p.predict([{"kind": "checkpoint", "path": ""}, {"kind": "checkpoint", "path": "A"}])["valid"]
    assert not p.predict([{"kind": "checkpoint", "path": "Z"}])["valid"]
