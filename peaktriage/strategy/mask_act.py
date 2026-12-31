"""Keep a piecewise-linear activation's input sign mask instead of its tensor.

ReLU and LeakyReLU need one bit per element for their backward -- which side of zero each
element fell on -- and PyTorch keeps the whole float tensor for it. Saving the comparison
instead makes that four times smaller (torch.bool is a byte per element; a real bit-packed mask
would be 32x, at the cost of packing and unpacking work).

    relu        grad_x = grad_y * (y > 0)
    leaky_relu  grad_x = grad_y where x > 0, grad_y * negative_slope elsewhere

A negative slope makes the output sign ambiguous, so save the input sign for both.

It pays only where nothing else keeps that tensor: a ReLU output that the next convolution also
needs in float stays in float, and Scope.packed_only_here is what says so. The module object
stays in place (its `forward` is replaced), so parameter names, module paths and the profiler's
hooks are unchanged.
"""

import types

import torch
import torch.nn as nn

# activations whose backward is a function of the sign alone
ACT_TYPES = (nn.ReLU, nn.ReLU6, nn.LeakyReLU)
KEEP_FRACTION = 0.25          # torch.bool is one byte against a four-byte float


class _MaskedActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, base_forward, slope):
        y = base_forward(x)
        # With a negative slope both branches can produce positive outputs.
        ctx.save_for_backward(x > 0)
        ctx.slope = float(slope)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        (mask,) = ctx.saved_tensors
        if ctx.slope == 0.0:
            return grad_y * mask, None, None
        # one tensor, like ATen's own leaky_relu_backward. Writing `torch.where(mask, grad_y,
        # grad_y * slope)` costs two: the scaled copy and the result, and on CosmoFlow those two
        # 10,560 MiB temporaries ate most of what the mask saved.
        out = torch.empty_like(grad_y)
        torch.mul(grad_y, ctx.slope, out=out)
        torch.where(mask, grad_y, out, out=out)      # elementwise: reading out[i] to write out[i]
        return out, None, None


def _forward(self, x):
    if not torch.is_grad_enabled():
        return self._peaktriage_base_forward(x)
    slope = float(getattr(self, "negative_slope", 0.0))
    if isinstance(self, nn.ReLU6):
        # clamped above as well: the sign is not enough to know where the gradient is zero
        return self._peaktriage_base_forward(x)
    return _MaskedActivation.apply(x, self._peaktriage_base_forward, slope)


def apply_mask_act(module: nn.Module) -> None:
    """Replace this activation's forward with the mask-keeping one, in place."""
    if type(module) not in (nn.ReLU, nn.LeakyReLU):
        raise ValueError(f"mask_act expects ReLU or LeakyReLU, got {type(module).__name__}")
    if getattr(module, "_peaktriage_base_forward", None) is not None:
        return
    if getattr(module, "inplace", False):
        # an in-place activation writes into its input's buffer; the mask would free nothing and
        # the buffer's other readers would see a tensor autograd no longer tracks
        raise ValueError("mask_act expects an out-of-place activation")
    module._peaktriage_base_forward = types.MethodType(type(module).forward, module)
    module.forward = types.MethodType(_forward, module)
