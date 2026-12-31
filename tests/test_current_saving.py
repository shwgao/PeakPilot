"""Before a trial, `descend` asks the current program's own profile whether the rewrite would help.
That profile has no no-grad view. When the peak is inside the module's own forward, the answer is
then zero for want of data, and the search used to drop the rewrite and stop early."""
import json
from types import SimpleNamespace

import pytest

from peaktriage.flow import Flow

M = 1024 ** 2


def record(kept):
    """One module S. With `kept` its forward holds two 40 MiB tensors until the backward pass; without,
    it frees the first before it allocates the second."""
    ev, t = [], [10]

    def add(action, address, mib):
        t[0] += 1
        ev.extend([kind, address, mib * M, t[0], []] for kind in
                  (["alloc"] if action == "alloc" else ["free_requested", "free_completed"]))
        return t[0]

    t_in = t[0]
    a = add("alloc", 1, 40)
    if not kept:
        add("free", 1, 40)
    b = add("alloc", 2, 40)
    if not kept:
        add("free", 2, 40)
    t_out = t[0] = t[0] + 1
    calls = [{"path": p, "name": "S", "phase": "forward", "depth": d, "t_in_us": t_in, "t_out_us": t_out, "mem_in": 0,
              "mem_out": 0, "inputs": [], "outputs": [], "input_shapes": [[4, 8]]} for d, p in enumerate(("", "s"))]
    saved, phases = [], [{"name": "forward", "t_in_us": t_in, "t_out_us": t_out}]
    if kept:
        start = t[0] = t[0] + 1
        saved = [{"t_us": at, "phase": "forward", "scope": "s", "scopes": ["", "s"], "shape": [4, 8],
                  "dtype": "torch.float32", "cuda": True, "ptr": ptr, "nbytes": 40 * M, "unpack_us": start}
                 for at, ptr in ((a, 1), (b, 2))]
        add("free", 2, 40)
        add("free", 1, 40)
        phases.append({"name": "backward", "t_in_us": start, "t_out_us": t[0]})
    peak = (80 if kept else 40) * M
    return {"meta": {}, "peak": {"clean_bytes": peak, "recorded_bytes": peak}, "baseline_bytes": 0,
            "trace_truncated": False, "phases": phases, "calls": calls, "saved": saved, "events": ev, "timing": None}


@pytest.mark.parametrize("recorded", [True, False])
def test_a_zero_for_want_of_data_is_asked_again(tmp_path, recorded):
    (tmp_path / "train.json").write_text(json.dumps(record(kept=True)))
    log, asked = [], []
    flow = Flow.__new__(Flow)
    flow.log = lambda step, **row: log.append((step, row))

    def profile_nograd(step, program, d):
        asked.append(program)
        if recorded:
            (d / "nograd.json").write_text(json.dumps(record(kept=False)))
        return recorded

    flow.profile_nograd = profile_nograd
    rewrite = SimpleNamespace(label="chunked:2", paths=["s"],
                              action_dicts=lambda: [{"kind": "chunked", "path": "s", "chunks": 2}])
    saving = flow.current_saving(tmp_path, "p.py", [rewrite], eps=8)
    assert asked == ["p.py"]
    if recorded:
        assert saving == pytest.approx(40) and log[0][0] == "descend.recheck"
        assert flow.current_saving(tmp_path, "p.py", [rewrite], eps=60) == pytest.approx(40)
        assert asked == ["p.py"]                       # recorded once, not again
    else:
        assert saving == pytest.approx(0) and not log
