"""A recompute must not advance a BatchNorm's running statistics.

torch.utils.checkpoint runs the wrapped forward again during backward, so a
norm layer in the scope updates twice per step. On Enformer that is what stood
between the loop and the budget: every scope worth recomputing outside the
transformer contains a BatchNorm1d, the contract refused each at L3, and the
run stopped at 31.0 GB. With the scopes recomputed soundly the same model
reaches 19238 MB at 505 ms against 445, verified to L4.

The two failure modes below were both measured before they were fixed, and both
are silent -- the program runs and produces plausible numbers either way.
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from peaktriage.strategy.recompute import _PeakTriageRecompute  # noqa: E402


class Block(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.bn = nn.BatchNorm1d(d)
        self.act = nn.GELU()
        self.lin = nn.Linear(d, d)

    def forward(self, x):
        return self.lin(self.act(self.bn(x)))


def step(model, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(16, 8, requires_grad=True)
    out = model(x)
    out.square().mean().backward()
    return out, x.grad


def stats(bn):
    return (bn.running_mean.clone(), bn.running_var.clone(),
            int(bn.num_batches_tracked))


def test_running_statistics_end_the_step_where_the_plain_model_leaves_them():
    torch.manual_seed(1)
    plain = Block()
    torch.manual_seed(1)
    wrapped_inner = Block()
    wrapped = _PeakTriageRecompute(wrapped_inner)
    plain.train()
    wrapped.train()

    for i in range(3):
        step(plain, seed=i)
        step(wrapped, seed=i)
        pm, pv, pn = stats(plain.bn)
        wm, wv, wn = stats(wrapped_inner.bn)
        assert pn == wn == i + 1, (pn, wn)
        assert torch.equal(pm, wm), (i, pm, wm)
        assert torch.equal(pv, wv), (i, pv, wv)


def test_the_wrapper_recomputes_rather_than_storing():
    """It must really be a checkpoint: the inner forward runs twice per step."""
    calls = []
    inner = Block()

    class Counting(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            calls.append(1)
            return self.m(x)

    w = _PeakTriageRecompute(Counting(inner))
    w.train()
    step(w)
    assert len(calls) == 2, calls


def test_outputs_and_gradients_are_unchanged():
    torch.manual_seed(1)
    plain = Block().train()
    torch.manual_seed(1)
    inner = Block().train()
    wrapped = _PeakTriageRecompute(inner)
    o1, g1 = step(plain, seed=7)
    o2, g2 = step(wrapped, seed=7)
    assert torch.allclose(o1, o2, atol=1e-6)
    assert torch.allclose(g1, g2, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(plain.named_parameters(), inner.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6)


def test_a_scope_without_running_statistics_is_left_alone():
    m = nn.Sequential(nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 8))
    w = _PeakTriageRecompute(m).train()
    assert w._pt_stateful() == []
    step(w)


def test_inference_does_not_checkpoint():
    inner = Block().eval()
    w = _PeakTriageRecompute(inner)
    with torch.no_grad():
        y = w(torch.randn(4, 8))
    assert y.shape == (4, 8)


def test_the_wrapped_child_keeps_the_conventional_name():
    """The contract strips `_checkpoint_wrapped_module` when it aligns names,
    so parameters keep matching the original's after the rewrite."""
    from peaktriage.verify.check import _WRAPPER_SEGMENTS, align
    w = _PeakTriageRecompute(Block())
    names = [n for n, _ in w.named_parameters()]
    assert all(n.startswith("_checkpoint_wrapped_module.") for n in names)
    assert "_checkpoint_wrapped_module" in _WRAPPER_SEGMENTS
    plain = {n: None for n, _ in Block().named_parameters()}
    mapping = align(plain, {n: None for n in names})
    assert mapping is not None
    assert mapping["bn.weight"] == "_checkpoint_wrapped_module.bn.weight"


def test_nesting_one_recompute_inside_another_keeps_the_statistics():
    """Once the peak moves into a scope's rebuild, the only thing left to make
    cheaper is inside that rebuild, so these nest. Without the class-wide
    counter the inner instance snapshots during the outer's recompute, when the
    statistics are already a step ahead, and restores that: Enformer's
    `stem.1.fn` inside `stem` reached 15796 MB and failed L3 on
    stem.1.fn.0.running_mean."""

    class Outer(nn.Module):
        def __init__(self, d=8):
            super().__init__()
            self.inner = Block(d)
            self.tail = nn.Linear(d, d)

        def forward(self, x):
            return self.tail(self.inner(x))

    torch.manual_seed(3)
    plain = Outer().train()
    torch.manual_seed(3)
    nested = Outer()
    nested.inner = _PeakTriageRecompute(nested.inner)
    wrapped = _PeakTriageRecompute(nested).train()

    for i in range(3):
        step(plain, seed=i)
        step(wrapped, seed=i)
        pm, pv, pn = stats(plain.inner.bn)
        wm, wv, wn = stats(nested.inner._checkpoint_wrapped_module.bn)
        assert pn == wn == i + 1, (i, pn, wn)
        assert torch.equal(pm, wm), (i, pm, wm)
        assert torch.equal(pv, wv), (i, pv, wv)
    assert _PeakTriageRecompute._pt_recomputing == 0
