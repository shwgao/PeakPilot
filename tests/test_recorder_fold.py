"""A parent's own high-water mark survives its children's peak resets.

The recorder resets the CUDA peak counter at every boundary entry. Before the
fold, a temporary a parent allocated and freed before calling its child was
erased by the child's reset, the parent's local_peak read the child's, and
the hook peak came in under the clean peak. Needs a GPU: the numbers are the
allocator's.
"""

import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from peaktriage.profile.hooks import BoundaryRecorder  # noqa: E402

MB = 1024 ** 2
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class Parent(nn.Module):
    def __init__(self):
        super().__init__()
        self.child = nn.Linear(256, 256)

    def forward(self, x):
        tmp = torch.empty(64 * MB // 4, device=x.device)   # 64 MiB, freed before the child
        tmp.zero_()
        del tmp
        return self.child(x)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.parent = Parent()

    def forward(self, x):
        return self.parent(x)


@needs_cuda
def test_parent_temporary_is_the_witness_and_the_peaks_agree():
    dev = "cuda:0"
    model = Net().to(dev)
    x = torch.randn(4, 256, device=dev)
    # warm up: the first matmuls allocate cuBLAS/cuBLASLt workspaces (64 MiB on
    # an H100) through the caching allocator, and they stay resident
    model(x).sum().backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    model(x).sum().backward()
    torch.cuda.synchronize(dev)
    clean = torch.cuda.max_memory_allocated(dev) / MB
    model.zero_grad(set_to_none=True)

    rec = BoundaryRecorder(device=dev)
    rec.register(model)
    torch.cuda.reset_peak_memory_stats(dev)
    with rec.phase("forward"):
        y = model(x)
    with rec.phase("loss"):
        loss = y.sum()
    with rec.phase("backward"):
        loss.backward()
    rec.remove()
    assert rec.peak_witness.path == "parent"
    assert rec.peak_phase == "forward"
    assert abs(rec.global_peak - clean) < 1.0
    parent = rec.roots[0]
    child = parent.children[0]
    # the parent's window saw the 64 MiB temporary; the child's window did not
    assert parent.local_peak - child.local_peak > 60.0
    assert child.local_peak - max(child.mem_in, child.mem_out) < 2.0


@needs_cuda
def test_rng_draws_are_recorded_per_boundary():
    dev = "cuda:0"

    class Drop(nn.Module):
        def forward(self, x):
            return torch.nn.functional.dropout(x, 0.5, training=True)

    class Net2(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(8, 8)
            self.d = Drop()

        def forward(self, x):
            return self.d(self.a(x))

    model = Net2().to(dev)
    rec = BoundaryRecorder(device=dev)
    rec.register(model)
    with rec.phase("forward"):
        model(torch.randn(4, 8, device=dev))
    rec.remove()
    nodes = {n.key.path: n for n in rec.roots}
    assert nodes["d"].rng_draws != 0          # >0, or -1 when the generator has no offset API
    if nodes["d"].rng_draws > 0:
        assert nodes["a"].rng_draws == 0
