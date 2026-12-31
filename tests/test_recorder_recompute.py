"""A checkpointed region's forward re-runs during backward must not land in
the forward tree.

Non-reentrant checkpoint re-runs the region's forward when backward first
needs a saved tensor, and stops that re-run with an exception once it has
what it needs. Recorded through the ordinary forward hooks, every re-run
became a second node for the same path, the interrupted ones never closed, and
each later re-run nested under the stale one: Enformer's post-checkpoint tree
had 231 duplicated paths and a root "holding" more than the measured peak.
CPU is enough to reproduce the structure; only the memory numbers need a GPU.
"""

import os
import sys

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from peaktriage.profile.hooks import BoundaryRecorder  # noqa: E402


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.lin(x))


class Net(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d) for _ in range(3)])
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        x = self.blocks[0](x)
        x = checkpoint(self.blocks[1], x, use_reentrant=False)
        x = checkpoint(self.blocks[2], x, use_reentrant=False)
        return self.head(x)


def _paths(nodes, out):
    for n in nodes:
        out.append(n.key.path)
        _paths(n.children, out)
    return out


def _step(rec, model):
    x = torch.randn(4, 8, requires_grad=True)
    with rec.phase("forward"):
        y = model(x)
    with rec.phase("loss"):
        loss = y.square().mean()
    with rec.phase("backward"):
        loss.backward()


def test_recompute_reruns_stay_out_of_the_forward_tree():
    torch.manual_seed(0)
    model = Net()
    rec = BoundaryRecorder(device="cpu")
    rec.register(model)
    _step(rec, model)
    rec.remove()

    paths = _paths(rec.roots, [])
    assert len(paths) == len(set(paths)), sorted(p for p in paths if paths.count(p) > 1)
    assert set(paths) == {"blocks.0", "blocks.0.lin", "blocks.0.act",
                          "blocks.1", "blocks.1.lin", "blocks.1.act",
                          "blocks.2", "blocks.2.lin", "blocks.2.act", "head"}
    assert not rec.stack and rec.depth == 1, "a re-run left the forward stack open"
    assert rec.current_phase == "forward"

    # the re-runs are recorded, flat, and only for the checkpointed blocks
    rerun = {r.key.path for r in rec.recompute}
    assert rerun and rerun <= {"blocks.1", "blocks.1.lin", "blocks.1.act",
                               "blocks.2", "blocks.2.lin", "blocks.2.act"}, rerun
    assert "blocks.0.lin" not in rerun and "head" not in rerun
    assert rec.coverage()["recompute_boundaries_fired"] == len(rec.recompute)
    # the forward tree fired once per module in the forward, no more
    assert rec.coverage()["forward_boundaries_fired"] == 10


def test_without_checkpoint_nothing_is_a_recompute():
    model = Net()
    model.forward = lambda x, m=model: m.head(m.blocks[2](m.blocks[1](m.blocks[0](x))))
    rec = BoundaryRecorder(device="cpu")
    rec.register(model)
    _step(rec, model)
    rec.remove()
    assert rec.recompute == [] and rec.coverage()["recompute_boundaries_fired"] == 0
    paths = _paths(rec.roots, [])
    assert len(paths) == 10 and len(set(paths)) == 10
