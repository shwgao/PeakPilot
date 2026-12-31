"""Optional integration check for the JIT extension on a CUDA development host."""
import os

import pytest
import torch

from peaktriage.strategy.conv_algo import apply_conv_cap


@pytest.mark.skipif(os.getenv("PEAKTRIAGE_TEST_CONV") != "1" or not torch.cuda.is_available(),
                    reason="requires CUDA toolkit, cuDNN 9, Ninja and PEAKTRIAGE_TEST_CONV=1")
def test_conv_cap_forward_and_backward():
    torch.manual_seed(0)
    mod = torch.nn.Conv2d(3, 8, 3, padding=1).cuda()
    x = torch.randn(2, 3, 16, 16, device="cuda", requires_grad=True)
    grad = torch.randn(2, 8, 16, 16, device="cuda")
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        expected = mod(x)
        grads = torch.autograd.grad(expected, (x, *mod.parameters()), grad)
        apply_conv_cap(mod)
        actual = mod(x)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        for a, b in zip(torch.autograd.grad(actual, (x, *mod.parameters()), grad), grads):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_overlapping_pool_and_negative_slope_cuda():
    from peaktriage.strategy.index_pool import apply_index_pool
    from peaktriage.strategy.mask_act import apply_mask_act
    for ndim in (1, 2, 3):
        layer = getattr(torch.nn, f"MaxPool{ndim}d")(3, stride=2)
        x = torch.zeros((1, 1) + (5,) * ndim, device="cuda")
        x[(0, 0) + (2,) * ndim] = 1.0
        x.requires_grad_()
        expected = torch.autograd.grad(layer(x).sum(), x)[0]
        apply_index_pool(layer)
        torch.testing.assert_close(torch.autograd.grad(layer(x).sum(), x)[0], expected)
    layer = torch.nn.LeakyReLU(-0.1)
    x = torch.tensor([-3.0, 0.0, 1.0], device="cuda", requires_grad=True)
    expected = torch.autograd.grad(layer(x).sum(), x)[0]
    apply_mask_act(layer)
    torch.testing.assert_close(torch.autograd.grad(layer(x).sum(), x)[0], expected)
