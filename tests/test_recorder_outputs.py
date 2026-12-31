"""What the recorder says each module returned."""

import pytest
import torch
import torch.nn as nn

from peaktriage.profile.hooks import BoundaryRecorder, output_mb

MB = 1024.0 ** 2


class MultiOp(nn.Module):
    """No child modules, three operations -- Enformer's GELU."""

    def forward(self, x):
        return torch.sigmoid(1.702 * x) * x


class Net(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.act = MultiOp()
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        return self.head(self.act(self.lin(x)))


def test_the_profiler_records_what_each_boundary_returned():
    model = Net()
    rec = BoundaryRecorder(device="cpu")
    rec.register(model)
    x = torch.randn(8, 64, requires_grad=True)
    with rec.phase("forward"):
        y = model(x)
    with rec.phase("backward"):
        y.square().mean().backward()
    rec.remove()

    got = {}

    def walk(nodes):
        for n in nodes:
            got[n.key.path] = n.own_output_mb
            walk(n.children)

    walk(rec.roots)
    assert set(got) == {"lin", "act", "head"}
    assert got["lin"] == pytest.approx(8 * 64 * 4 / MB)
    assert got["act"] == pytest.approx(8 * 64 * 4 / MB)
    assert got["head"] == pytest.approx(8 * 1 * 4 / MB)
    assert all(v >= 0 for v in got.values())


def test_output_bytes_count_each_tensor_once_and_walk_containers():
    t = torch.zeros(256, 1024)                      # 1 MB
    assert output_mb(t) == pytest.approx(1.0)
    assert output_mb((t, t)) == pytest.approx(1.0)          # same tensor twice
    assert output_mb({"a": t, "b": torch.zeros(256, 1024)}) == pytest.approx(2.0)
    assert output_mb([t, [torch.zeros(256, 1024)]]) == pytest.approx(2.0)
    assert output_mb(None) == 0.0 and output_mb("x") == 0.0
