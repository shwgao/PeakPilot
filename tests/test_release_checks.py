"""Regression tests for rewrites, cached measurements and final validation.

Controller tests inject synthetic GPU measurements to exercise real search decisions on CPU.
"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from peaktriage import flow
from peaktriage.api import load_model
from peaktriage.plan.lifetime_select import Candidate
from peaktriage.report import attempts
from peaktriage.strategy.index_pool import apply_index_pool
from peaktriage.strategy.mask_act import apply_mask_act
from peaktriage.verify import check
from torch import nn

LINEAR = """
import os
import torch
from torch import nn
class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)
    def forward(self, x):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=os.getenv("PT_AMP") == "bf16"):
            return self.fc(x)
def get_model(): return Toy()
def get_inputs(b): return torch.randn(b, 4), [0], True
"""

POOL = """
import torch
from torch import nn
class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool1d(3, stride=2)
        self.a = nn.Parameter(torch.tensor(1.0))
    def forward(self, x): return self.pool(x * self.a)
def get_model(): return Toy()
def get_inputs(b): return torch.arange(1., 6.).view(1, 1, 5).repeat(b, 1, 1), [0], True
"""

COUNTER = """
import torch
from torch import nn
class Count(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.register_buffer("updates", torch.tensor(0))
    def forward(self, x):
        if self.training:
            self.updates.add_(1)
        return self.fc(x).relu()
def get_model(): return nn.Sequential(Count())
def get_inputs(b): return torch.randn(b, 4), [0], True
"""


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(check, "_CACHE_ON", True)
    monkeypatch.setattr(check, "_CACHE_HITS", [])
    monkeypatch.setenv("PT_AMP", "off")
    monkeypatch.setenv("PEAKTRIAGE_CONTRACT_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("PT_AMP_VALIDATE", raising=False)


def source(folder, name, body):
    path = folder / (name + ".py")
    path.write_text(body)
    return str(path)


def generate(folder, body, action):
    src = source(folder, "base", body)
    controller = flow.Flow.__new__(flow.Flow)
    controller.out, controller.original, controller.timers = folder, src, flow.Timers()
    return src, controller.write_program("generated", [], [action])


def contract(src, candidate, steps=3):
    return check.run_contract(src, candidate, batch_size=4, device="cpu", steps=steps)


def test_identical_models_pass(tmp_path):
    src = source(tmp_path, "base", LINEAR)
    assert contract(src, src).accepts_at("L4")
    assert contract(src, src).accepts_at("L4")
    assert {"state", "trajectory3"} <= set(check._CACHE_HITS)


def test_generated_pool_on_same_shape_unseen_values(tmp_path):
    src, prog = generate(tmp_path, POOL, {"kind": "index_pool", "path": "pool"})
    result = contract(src, prog, steps=20)
    assert result.accepts_at("L4")
    grads = []
    for f in (src, prog):
        model = load_model(f)
        model(torch.tensor([[[1.0, 2.0, 3.0, 2.0, 1.0]]]).repeat(4, 1, 1)).sum(dim=-1).mean().backward()
        grads.append(model.a.grad.item())
    assert grads[0] == grads[1], (result.highest_passed(), grads)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_pool_accumulates_overlapping_windows(ndim):
    layer = getattr(nn, f"MaxPool{ndim}d")(3, stride=2)
    x = torch.zeros((1, 1) + (5,) * ndim)
    x[(0, 0) + (2,) * ndim] = 1.0
    x.requires_grad_()
    reference = torch.autograd.grad(layer(x).sum(), x)[0]
    apply_index_pool(layer)
    actual = torch.autograd.grad(layer(x).sum(), x)[0]
    assert torch.equal(actual, reference), (actual.sum().item(), reference.sum().item())


def test_leaky_relu_negative_slope():
    layer = nn.LeakyReLU(-0.1)
    x = torch.tensor([-2.0, 0.0, 3.0], requires_grad=True)
    expected = torch.autograd.grad(layer(x).sum(), x)[0]
    apply_mask_act(layer)
    got = torch.autograd.grad(layer(x).sum(), x)[0]
    assert torch.equal(expected, got), (expected, got)


def test_l3_rejects_changed_integer_state(tmp_path):
    src, prog = generate(tmp_path, COUNTER, {"kind": "checkpoint", "path": "0"})
    result = contract(src, prog)
    assert not result.get("L3").passed
    assert not result.accepts_at("L4")


def test_nonfinite_training_is_not_a_pass(tmp_path):
    src = source(
        tmp_path, "nonfinite", LINEAR.replace("return self.fc(x)", 'return self.fc(x) * float("nan")')
    )
    result = contract(src, src)
    assert not result.accepts_at("L4"), (result.highest_passed(), result.get("L4").detail)


def test_warm_cache_agrees_with_cold_after_precision_change(tmp_path, monkeypatch):
    src = source(tmp_path, "base", LINEAR)
    cand = source(tmp_path, "fp32", LINEAR.replace('os.getenv("PT_AMP") == "bf16"', "False"))
    assert contract(src, cand).accepts_at("L4")
    monkeypatch.setenv("PT_AMP", "bf16")
    warm = contract(src, cand)
    monkeypatch.setattr(check, "_CACHE_ON", False)
    cold = contract(src, cand)
    if not cold.get("L0").passed or cold.accepts_at("L4"):
        pytest.skip("No CPU BF16 difference detected on this machine")
    assert warm.highest_passed() == cold.highest_passed()


def test_check_exit_status(tmp_path):
    src = source(tmp_path, "base", LINEAR)
    cand = source(tmp_path, "wrong", LINEAR.replace("return self.fc(x)", "return self.fc(x) * 2"))
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "peaktriage",
            "check",
            src,
            cand,
            "--device",
            "cpu",
            "--batch-size",
            "4",
            "--steps",
            "3",
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert "L2 FAIL" in run.stdout, run.stderr or run.stdout
    assert run.returncode != 0, run.stdout


def test_report_when_trial_limit_precedes_next_stage():
    record = {
        "original": {"program": "p0.py", "measure": {}},
        "stage_results": [
            {"stage": 1, "attempts": [{"program": "p1.py"}]},
            {"stage": 2, "of": 4, "result": "trial_budget_exhausted"},
        ],
    }
    assert [a["program"] for a in attempts(record)] == ["p0.py", "p1.py"]


@pytest.fixture
def simulated_search(monkeypatch, tmp_path):
    """Exercise Flow's actual return logic with a single measured candidate."""
    orig = source(tmp_path, "original", LINEAR)
    baseline = {"peak_mib": 10000.0, "step_ms": 100.0}
    measured = {"peak_mib": 8800.0, "step_ms": 110.0}
    candidate = Candidate("checkpoint", (("checkpoint", "fc", 1, False),), 10.0)
    proposal = {
        "members": [candidate],
        "peak": 8800.0,
        "gain_mib": 1200.0,
        "added_ms": 10.0,
        "added": [candidate],
        "dropped": [],
    }
    planner = SimpleNamespace(
        timing={},
        prof=SimpleNamespace(recompute_floor=lambda: {"floor_mib": 0.0}),
        descend=lambda *a, **kw: {"rungs": [proposal], "stop": "max_trials"},
        cause={"label": "test", "window": []},
    )
    from peaktriage.plan import family

    monkeypatch.setattr(family, "detect", lambda *a: [])

    def prepare(self, records):
        self.state["original"] = {"program": orig, "measure": baseline}
        return orig, baseline, orig, tmp_path, baseline, [], [], planner

    def measure_profile(self, step, program, d):
        (d / "measure.json").write_text(json.dumps(measured))
        return True

    def run(check_passes, *options):
        monkeypatch.setattr(flow.Flow, "prepare", prepare)
        monkeypatch.setattr(flow.Flow, "candidate_pool", lambda *a: [candidate])
        monkeypatch.setattr(flow.Flow, "measure_profile", measure_profile)
        monkeypatch.setattr(flow.Flow, "planner", lambda *a: (planner, {}))
        monkeypatch.setattr(flow.Flow, "measure", lambda *a: False)
        monkeypatch.setattr(flow.Flow, "blocked_levers", lambda *a: [])
        monkeypatch.setattr(
            flow.Flow,
            "contract",
            lambda *a, sub="short": {"passed": sub == "short" or check_passes, "levels": []},
        )
        status = flow.main(
            [
                "descend",
                "--name",
                "mini",
                "--original",
                orig,
                "--out-dir",
                str(tmp_path),
                "--batch-size",
                "4",
                "--max-trials",
                "1",
                "--long-check",
                "final",
                *options,
            ]
        )
        data = json.loads((tmp_path / "flow.json").read_text())
        return status, data.get("final") or {}

    return run, measured


def test_failed_full_check_cannot_be_a_successful_return(simulated_search):
    run, measured = simulated_search
    code, final = run(False)
    assert code != 0 or final.get("measure") != measured, (code, final.get("contract_long"))


def test_slowdown_limit_also_applies_to_unkept_candidates(simulated_search):
    run, measured = simulated_search
    # The 200 MiB saving exceeds 64 MiB but falls below 5% of the 10,000 MiB headroom.
    measured.update(peak_mib=9800.0, step_ms=200.0)
    code, final = run(True, "--max-slowdown", "0.15")
    assert code == 0
    assert final["measure"]["step_ms"] <= 115.0, final["measure"]


def test_dropping_base_action_invalidates_old_measurement(tmp_path, monkeypatch):
    """Synthetic GPU process. Only the program using mask_act saves 10 MiB."""
    from peaktriage.report import rewrites

    src = source(
        tmp_path,
        "original",
        LINEAR.replace("self.fc =", "self.act = nn.ReLU()\n        self.fc =").replace(
            "return self.fc(x)", "return self.act(self.fc(x))"
        ),
    )
    args = SimpleNamespace(
        name="test",
        batch_size=2,
        original=src,
        shared_dir=None,
        out_dir=str(tmp_path),
        budget_mib=None,
        budget_pct=None,
        budget_above_start_mib=None,
        stages=4,
        final_contract_steps=3,
        contract_steps=2,
        pool="full",
        measure_steps=10,
        envelope="off",
        l2_envelope=None,
    )
    run = flow.Flow(args)
    run.rng_tree = "skip"
    planner = SimpleNamespace(
        cause={"label": "test", "window": []},
        prof=SimpleNamespace(clean_peak=1000.0),
        kernel_decisions=list,
        free_kernels=lambda rows: {"applied": [], "skipped": []},
    )
    monkeypatch.setattr(run, "planner", lambda *a: (planner, {}))
    run._free_groups = {"activation": [{"path": "act"}]}
    monkeypatch.setattr(run, "free_base_actions", lambda *a: ([{"kind": "mask_act", "path": "act"}], {}))

    def fake_gpu(cmd, **kwargs):
        output = Path(cmd[cmd.index("--out") + 1])
        payload = {}
        if "--program" in cmd:
            prog = Path(cmd[cmd.index("--program") + 1])
            payload = {"peak_mib": 990.0 if rewrites(prog) else 1000.0, "step_ms": 10.0}
        if "--candidate" in cmd:
            payload = {"levels": [{"level": "L3", "passed": True, "skipped": False, "detail": ""}]}
        output.write_text(json.dumps(payload))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(flow.subprocess, "run", fake_gpu)
    _, _, prog, _, measurement, _, _, _ = run.prepare([])
    expected = 990.0 if rewrites(Path(prog)) else 1000.0
    assert measurement["peak_mib"] == expected, (rewrites(Path(prog)), measurement)


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("batched", [False, True])
def test_index_pool_weighted_noncontiguous(ndim, batched):
    layer = getattr(nn, f"MaxPool{ndim}d")(3, stride=1, padding=1, ceil_mode=True)
    shape = ((2, 3) if batched else (3,)) + (5,) * ndim
    value = torch.arange(5.).sub(2).abs().neg().expand(shape)
    x = value.detach().requires_grad_()
    y = layer(x)
    weights = torch.arange(y.numel(), dtype=y.dtype).reshape(y.shape)
    expected = torch.autograd.grad(y, x, weights)[0]
    apply_index_pool(layer)
    actual = layer(x)
    torch.testing.assert_close(actual, y)
    torch.testing.assert_close(torch.autograd.grad(actual, x, weights)[0], expected)


def test_boolean_and_integer_buffers_are_exact(tmp_path):
    code = LINEAR.replace("self.fc = ", """self.register_buffer("ready", torch.tensor(True))
        self.register_buffer("counter", torch.tensor(2**40))
        self.fc = """)
    base = source(tmp_path, "base", code)
    for i, altered in enumerate((code.replace("tensor(True)", "tensor(False)"),
                                code.replace("2**40", "2**40 + 1"),
                                code.replace("tensor(True)", "tensor(1)"))):
        candidate = source(tmp_path, f"changed{i}", altered)
        assert not contract(base, candidate).get("L3").passed


def test_nonfinite_gradient_cannot_be_hidden_by_optimizer(tmp_path):
    src = source(tmp_path, "bad_grad", LINEAR + """
def get_optimizer(model):
    model.fc.weight.register_hook(lambda grad: grad * float("inf"))
    return None
""")
    result = contract(src, src)
    assert not result.get("L4").passed
    assert "non-finite gradient" in result.get("L4").detail


def test_nonfinite_original_loss_is_reported(tmp_path):
    src = source(tmp_path, "bad_reference", LINEAR + """
def get_loss(output): return output.mean() + float("nan")
""")
    candidate = source(tmp_path, "base", LINEAR)
    result = contract(src, candidate)
    assert not result.get("L4").passed
    assert "bad_reference.py" in result.get("L4").detail
    json.dumps(result.to_dict(), allow_nan=False)


def test_seed_python_and_numpy_and_detect_extra_draw(tmp_path):
    code = "import random\nimport numpy as np\n" + LINEAR.replace(
        "return self.fc(x)", "return self.fc(x) + random.random() + float(np.random.rand())"
    )
    src = source(tmp_path, "seeded", code)
    assert contract(src, src).accepts_at("L4")
    changed = source(tmp_path, "extra_draw", code.replace(
        "return self.fc(x)", "random.random()\n            return self.fc(x)"
    ))
    assert not contract(src, changed).get("L3").passed


def test_budget_never_returns_failed_or_unchecked_candidate():
    controller = flow.Flow.__new__(flow.Flow)
    controller.args = SimpleNamespace(max_long_checks=1)
    controller.trials = 2
    controller.budget_bytes = 100
    controller.observed = [
        dict(program="bad", peak_bytes=50, step_ms=1, short_check={"passed": True},
             long_check={"passed": False}, trial=1),
        dict(program="rejected", peak_bytes=60, step_ms=2, short_check={"passed": False},
             long_check=None, trial=2),
    ]
    assert controller.finalize("original", "base")["returned"] is None
    controller.observed.append(dict(program="good", peak_bytes=120, step_ms=3, short_check=None,
                                    long_check={"passed": True}, trial=3))
    result = controller.finalize("original", "base")
    assert result["returned"]["program"] == "good"
    assert result["over_budget"]


def test_show_hides_failed_program(tmp_path, capsys):
    from peaktriage.cli import show
    measure = {"peak_mib": 50, "step_ms": 10}
    (tmp_path / "flow.json").write_text(json.dumps({
        "original": {"measure": measure},
        "final": {"measure": measure, "program": "do_not_use.py", "contract_long": {"passed": False}}
    }))
    assert show(tmp_path) != 0
    captured = capsys.readouterr()
    assert "do_not_use.py" not in captured.out and "FAILED" in captured.out
