"""The report page: what fills the memory adds up, and the page is written from the records alone."""
import json

import pytest
from test_lifetime_model import step

from peaktriage.cli import main
from peaktriage.plan.lifetime_model import LifetimeProfile
from peaktriage.report import Step, collect

PROGRAM = "def get_model(): ...\n_PT_KERNELS = []\n_PT_ACTIONS = [{'kind': 'chunked', 'path': 'B', 'chunks': 2}]\n"


def record(name="p0_original.py", **kw):
    r = step(**kw)
    r["meta"] = {"model_file": f"/anywhere/{name}", "gpu": "a GPU"}
    return r


def test_memory_by_kind_adds_up_to_the_recorded_curve():
    r = record()
    s = Step(r)
    model = LifetimeProfile(r)
    assert s.live == pytest.approx(model.live.tolist())
    for i, total in enumerate(s.live):
        assert sum(row[i] for row in s.kinds.values()) == pytest.approx(total)
    assert min(min(row) for row in s.kinds.values()) >= -1e-6


def test_modules_hold_what_they_allocated_for_backward():
    s = Step(record())
    tree = s.tree()
    assert [row[:3] for row in tree] == [["", "Model", -1], ["A", "Blk", 0], ["B", "Blk", 0], ["C", "Blk", 0]]
    held = s.per_module({row[0]: i for i, row in enumerate(tree)})
    assert held[2][0] == 10 and held[2][2] == 5         # 1 output + 9 saved; 5 only during the forward
    assert held[0][0] == sum(held[i][0] for i in (1, 2, 3))


def test_a_wrapped_module_counts_as_the_module_it_wraps():
    r = record()
    for c in r["calls"]:
        if c["path"] == "B":
            c["path"] = "B._checkpoint_wrapped_module.inner"
    s = Step(r)
    assert s.per_module({"": 0, "A": 1, "B": 2, "C": 3})[2][0] == 10


@pytest.fixture
def folder(tmp_path):
    for name, d in (("p0_original.py", "s0_original"), ("r1_trial1.py", "trial1")):
        (tmp_path / d).mkdir()
        (tmp_path / d / "train.json").write_text(json.dumps(record(name)))
    (tmp_path / "programs").mkdir()
    (tmp_path / "programs" / "r1_trial1.py").write_text(PROGRAM)
    original = {"program": "out/programs/p0_original.py", "measure": {"peak_mib": 50.0, "step_ms": 90.0}}
    trial = {"trial": 1, "program": "out/programs/r1_trial1.py", "outcome": "accepted", "predicted_peak_mib": 41.0,
             "measure": {"peak_mib": 40.0, "step_ms": 95.0}, "dropped": [],
             "added": [{"label": "chunked:2", "paths": ["B"], "actions": [{"kind": "chunked", "path": "B", "chunks": 2}]}]}
    (tmp_path / "flow.json").write_text(json.dumps({
        "model": "</script>", "batch_size": 2, "mode": "descend", "original": original, "trials": [trial],
        "log": [{"step": "trial1.plan"}], "final": {"program": trial["program"], "measure": trial["measure"]}}))
    return tmp_path


def test_report_needs_only_the_records(folder, capsys):
    assert main(["report", str(folder)]) == 0
    page = (folder / "report.html").read_text()
    assert "/*DATA*/" not in page and page.count("</script>") == 1      # data cannot end the script
    data = collect(folder)
    assert [s["kind"] for s in data["steps"]] == ["original", "trial"]
    last = data["steps"][1]
    assert last["returned"] and last["accepted"] and last["added"] == last["rewrites"] == [["chunked:2", "B"]]
    assert last["curve"]["x"] == sorted(last["curve"]["x"]) and "peak" in last["curve"]
    assert main(["report", str(folder / "missing")]) == 2


def test_memory_left_from_the_measurement_is_not_counted():
    assert Step(record(), start_mib=60).live[0] == pytest.approx(Step(record()).live[0] - 40)


def test_a_rewritten_module_that_leaves_no_trace_gets_its_turn_in_backward():
    r = record()
    r["saved"] = [s for s in r["saved"] if s["scope"] != "B"]        # B is recomputed: nothing is seen of it
    assert Step(r).running(63) == (1, "C")
    s = Step(r, rewritten=["B"])
    assert [s.running(t) for t in (63, 73)] == [(1, "B"), (1, "A")]


def test_after_a_recompute_it_is_the_recomputed_module_that_runs_backward():
    r = record()
    r["saved"] = [s for s in r["saved"] if s["scope"] == "A"]
    r["calls"].append({"path": "B._checkpoint_wrapped_module.inner", "name": "Inner", "phase": "backward",
                       "t_in_us": 61, "t_out_us": 62})
    s = Step(r, rewritten=["B", "C"])
    assert [s.running(t) for t in (52, 61.5, 63)] == [(1, "C"), (2, "B.inner"), (1, "B")]
