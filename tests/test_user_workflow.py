"""What the guide promises: a model file's settings are read, a returned program computes the
original's gradients, checkpoints interchange, and `show` prints a result. CPU only."""
import json

import pytest
import torch

from peaktriage.api import load_model, load_plain_state_dict, plain_state_dict
from peaktriage.cli import main, show
from peaktriage.contract import load_model_module
from peaktriage.flow import Flow, Timers, model_settings

MODEL = '''
import torch
from torch import nn

CHECK_STEPS = 25
KERNELS = [{"variant": "split_projection", "paths": ["pool"], "gain_mib": 10.0, "extra_ms": -1.0, "correct": True}]


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        return x + self.mlp(self.norm(x))


class MyModel(nn.Module):
    def __init__(self, dim=32):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, 16, dim))
        self.blocks = nn.ModuleList(Block(dim) for _ in range(3))
        self.pool = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.head = nn.Linear(dim, 10)

    def forward(self, inputs):
        x, labels = inputs
        x = x + self.pos
        for block in self.blocks:
            x = block(x)
        x = self.pool(x[:, :1], x, x)[0][:, 0]
        return nn.functional.cross_entropy(self.head(x), labels)


def get_model():
    return MyModel()


def get_inputs(batch_size):
    return (torch.randn(batch_size, 16, 32), torch.randint(0, 10, (batch_size,))), [0, 1], True


def get_loss(output):
    return output
'''
ACTIONS = [{"kind": "checkpoint", "path": "blocks.0"}, {"kind": "chunked", "path": "blocks.1", "chunks": 2},
           {"kind": "sac", "path": "blocks.2.mlp", "save_set": "matmul"}]
KERNELS = [{"strategy": "kernel_sub", "boundary": "pool", "variant": "split_projection"}]


@pytest.fixture
def programs(tmp_path):
    src = tmp_path / "small_model.py"
    src.write_text(MODEL)
    flow = Flow.__new__(Flow)
    flow.original, flow.out, flow.timers = str(src), tmp_path, Timers()
    return str(src), flow.write_program("p1", KERNELS, ACTIONS)


def grads(model, batch):
    model(batch).backward()
    return {k.replace("_checkpoint_wrapped_module.", ""): p.grad for k, p in model.named_parameters()}


def test_settings_are_read_without_running_the_file(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("raise RuntimeError('must not run')\n" + MODEL)
    assert model_settings(f)["CHECK_STEPS"] == 25
    assert model_settings(f)["KERNELS"][0]["paths"] == ["pool"]
    f.write_text("def get_model(): ...\n")
    assert model_settings(f) == {}


def test_program_matches_the_original_and_checkpoints_interchange(programs):
    src, prog = programs
    torch.manual_seed(0)
    original, rewritten = load_model(src), load_model(prog)
    assert set(plain_state_dict(rewritten)) == set(original.state_dict())
    assert set(rewritten.state_dict()) != set(original.state_dict())          # why the helpers exist
    load_plain_state_dict(rewritten, original.state_dict())
    batch = load_model_module(src).get_inputs(4)[0]
    a, b = grads(original, batch), grads(rewritten, batch)
    assert a.keys() == b.keys()
    for k in a:
        assert torch.allclose(a[k], b[k], rtol=1e-4, atol=1e-6), k
    load_model(src).load_state_dict(plain_state_dict(rewritten))              # and back


def test_loading_reports_unknown_and_missing_names(programs):
    model = load_model(programs[1])
    state = plain_state_dict(model)
    state["nonsense"] = state.pop("pos")
    with pytest.raises(RuntimeError, match="nonsense") as e:
        load_plain_state_dict(model, state)
    assert "pos" in str(e.value)


def test_check_accepts_the_program_and_rejects_a_changed_model(programs, tmp_path, capfd):
    src, prog = programs
    common = ["--batch-size", "4", "--steps", "3", "--device", "cpu"]
    assert main(["check", src, prog, *common]) == 0
    assert "highest_passed=L4" in capfd.readouterr().out
    wrong = tmp_path / "wrong.py"
    wrong.write_text(MODEL.replace("return x + self.mlp", "return x + 1.01 * self.mlp"))
    assert main(["check", src, str(wrong), *common]) == 1
    out = capfd.readouterr().out
    assert "L2 FAIL" in out and "highest_passed=L4" not in out


def test_show_prints_the_result(tmp_path, capsys):
    (tmp_path / "flow.json").write_text(json.dumps({
        "budget_mib": 60.0, "original": {"measure": {"peak_mib": 100.0, "step_ms": 90.0}},
        "final": {"measure": {"peak_mib": 50.0, "step_ms": 100.0}, "meets_budget": True, "program": "p.py",
                  "contract_long": {"passed": True, "steps": 25},
                  "plan": [{"label": "checkpoint", "paths": ["blocks.0"]}]}}))
    assert show(tmp_path) == 0
    out = capsys.readouterr().out
    assert "50.0% of the memory, 90.0% of the speed" in out and "met" in out and "passed (25" in out
    assert show(tmp_path / "missing") == 2


def test_optimize_refuses_a_missing_file(capsys):
    assert main(["optimize", "nowhere.py", "--batch-size", "2"]) == 2
    assert "no such model file" in capsys.readouterr().err
