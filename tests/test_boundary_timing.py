"""Boundary timings must include the last asynchronous GPU work in a scope."""

import pytest
from torch import nn

from peaktriage.profile import hooks


@pytest.mark.parametrize("phase", ["forward", "backward", "recompute"])
def test_end_timestamp_follows_gpu_completion(monkeypatch, phase):
    model = nn.Sequential(nn.ReLU())
    recorder = hooks.BoundaryRecorder(device="cpu")
    recorder.register(model)
    module = model[0]
    clock = [1.0]
    monkeypatch.setattr(hooks.time, "perf_counter", lambda: clock[0])
    if phase == "backward":
        recorder._bwd_pre(module, ())
    else:
        recorder.current_phase = "backward" if phase == "recompute" else "forward"
        recorder._pre(module, ())

    def complete_pending_work():
        clock[0] += 5.0
        return 0.0

    # Emulate the CUDA synchronization inside the existing peak read without
    # requiring wall-clock sleeps or launching another GPU measurement.
    monkeypatch.setattr(recorder, "_read_peak", complete_pending_work)
    if phase == "backward":
        recorder._bwd_post(module, (), ())
        record = recorder.backward[-1]
    else:
        recorder._post(module, (), None)
        record = recorder.recompute[-1] if phase == "recompute" else recorder.roots[-1]
    assert record.t_out - record.t_in == 5.0
    recorder.remove()
