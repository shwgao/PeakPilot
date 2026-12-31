"""Runtime rewrites must reach the module the forward actually calls."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from peaktriage.strategy.recompute import _PeakTriageRecompute  # noqa: E402
from peaktriage.strategy.runtime_wrap import ChunkRecompute, apply_action  # noqa: E402


class Aliased(torch.nn.Module):
    """Enformer's shape: `stem` is registered twice and forward runs the trunk."""

    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.GELU())
        self.head = torch.nn.Linear(8, 1)
        self._trunk = torch.nn.Sequential(self.stem, self.head)

    def forward(self, x):
        return self._trunk(x)


def test_checkpoint_replaces_every_reference():
    model = Aliased()
    apply_action(model, {"kind": "checkpoint", "path": "stem"})
    assert isinstance(model.stem, _PeakTriageRecompute)
    assert model._trunk[0] is model.stem
    x = torch.randn(3, 4, requires_grad=True)
    model(x).sum().backward()
    assert model.stem._checkpoint_wrapped_module[0].weight.grad is not None


def test_chunked_matches_the_original_output_and_keeps_identity():
    torch.manual_seed(0)
    attn = torch.nn.MultiheadAttention(8, 2, batch_first=True)
    holder = torch.nn.Module()
    holder.attn = attn
    q, x = torch.randn(5, 1, 8), torch.randn(5, 3, 8)
    ref, _ = attn(q, x, x)
    apply_action(holder, {"kind": "chunked", "path": "attn", "chunks": 2})
    assert isinstance(holder.attn, ChunkRecompute)
    out, _ = holder.attn(q, x, x)
    assert torch.allclose(out, ref, atol=1e-6)
