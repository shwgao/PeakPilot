"""The output-activated LayerNorm must return the original's numbers, not merely similar ones.

The rewrite frees the normalization's input and rebuilds it in the backward from the output,
so its whole claim is that the gradients are the ones autograd would have produced. These
compare against an untouched copy of the same module on the same data, at float32 and float64
and over the shapes real models use (a transformer's (B, L, D), a 4-D feature map
normalised over two trailing dims, and affine turned off).
"""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from peaktriage.strategy.output_act import apply_output_act


def _both(shape, normalized_shape, dtype=torch.float32, affine=True, bias=True, seed=0):
    torch.manual_seed(seed)
    ref = nn.LayerNorm(normalized_shape, elementwise_affine=affine, bias=bias).to(dtype)
    got = nn.LayerNorm(normalized_shape, elementwise_affine=affine, bias=bias).to(dtype)
    got.load_state_dict(ref.state_dict())
    if affine:
        # a weight of exactly one hides a division bug; give it something to divide by
        with torch.no_grad():
            ref.weight.uniform_(0.5, 1.5)
            if bias:
                ref.bias.uniform_(-0.5, 0.5)
        got.load_state_dict(ref.state_dict())
    ref.train(); got.train()
    apply_output_act(got)

    x = torch.randn(*shape, dtype=dtype, requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    g = torch.randn(*shape, dtype=dtype)

    y1 = ref(x); y1.backward(g)
    y2 = got(x2); y2.backward(g)
    return (ref, got, y1, y2, x, x2, g)


CASES = [
    ("transformer (B, L, D)", (4, 16, 32), 32),
    ("one long row", (2, 128), 128),
    ("two trailing dims", (3, 5, 8, 6), (8, 6)),
]


@pytest.mark.parametrize("name,shape,ns", CASES)
def test_output_and_gradients_match_the_unmodified_module(name, shape, ns):
    ref, got, y1, y2, x, x2, _ = _both(shape, ns, dtype=torch.float64)
    assert torch.equal(y1, y2), f"{name}: the forward is meant to be the module's own"
    assert torch.allclose(x.grad, x2.grad, rtol=0, atol=1e-10), name
    assert torch.allclose(ref.weight.grad, got.weight.grad, rtol=0, atol=1e-10), name
    assert torch.allclose(ref.bias.grad, got.bias.grad, rtol=0, atol=1e-10), name


def test_float32_matches_within_its_own_precision():
    ref, got, y1, y2, x, x2, _ = _both((4, 16, 32), 32, dtype=torch.float32)
    assert torch.equal(y1, y2)
    assert torch.allclose(x.grad, x2.grad, rtol=1e-5, atol=1e-6)
    assert torch.allclose(ref.weight.grad, got.weight.grad, rtol=1e-5, atol=1e-5)


def test_without_affine_parameters():
    ref, got, y1, y2, x, x2, _ = _both((4, 16, 32), 32, dtype=torch.float64, affine=False)
    assert torch.equal(y1, y2)
    assert torch.allclose(x.grad, x2.grad, rtol=0, atol=1e-10)


def test_without_a_bias():
    ref, got, y1, y2, x, x2, _ = _both((4, 16, 32), 32, dtype=torch.float64, bias=False)
    assert torch.equal(y1, y2)
    assert torch.allclose(x.grad, x2.grad, rtol=0, atol=1e-10)
    assert torch.allclose(ref.weight.grad, got.weight.grad, rtol=0, atol=1e-10)


def test_the_output_is_not_written_into():
    """The output belongs to whoever comes next; the backward rebuilds into a temporary."""
    torch.manual_seed(0)
    m = nn.LayerNorm(32).double()
    with torch.no_grad():
        m.weight.uniform_(0.5, 1.5)
        m.bias.uniform_(-0.5, 0.5)
    m.train()
    apply_output_act(m)
    x = torch.randn(4, 16, 32, dtype=torch.float64, requires_grad=True)
    y = m(x)
    keep = y.detach().clone()
    y.backward(torch.randn_like(y))
    assert torch.equal(y.detach(), keep), "the backward wrote over its own output"


def test_eval_mode_and_no_grad_fall_back_to_the_module():
    torch.manual_seed(0)
    m = nn.LayerNorm(32).double()
    m.train()
    apply_output_act(m)
    x = torch.randn(2, 32, dtype=torch.float64)
    with torch.no_grad():
        a = m(x)
    m.eval()
    b = m(x)
    ref = nn.LayerNorm(32).double()
    ref.load_state_dict(m.state_dict())
    assert torch.equal(a, ref(x))
    assert torch.equal(b, ref(x))


def test_applying_twice_is_a_no_op():
    m = nn.LayerNorm(8)
    apply_output_act(m)
    first = m.forward
    apply_output_act(m)
    assert m.forward == first


def test_a_module_that_is_neither_is_refused():
    with pytest.raises(ValueError):
        apply_output_act(nn.Linear(4, 4))
