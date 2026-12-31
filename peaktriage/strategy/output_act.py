"""Back-propagate a normalization from its output, so its input need not be kept.

A BatchNorm in training mode computes

    xhat = (x - mean) * invstd,   y = weight * xhat + bias

and PyTorch's backward asks for `x`. Everything it needs follows from `y`:

    xhat = (y - bias) / weight

and the gradient is invstd * (g - mean(g) - xhat * mean(g * xhat)) with g = grad_y * weight, so
the input can be freed at the end of the forward and the backward works from the output. The
forward itself is the module's own, unchanged, so the output and the running statistics are bit
for bit the original's. This is MONeT's OutputActBatchNorm (monet/lm_ops/bn.py, `OutputStorage`) written
against public ATen ops.

It only pays when the normalization's OUTPUT is kept for backward by something else anyway (the
activation or convolution that follows). Two things make it inapplicable, and both are caught
rather than approximated:

  * an in-place op downstream overwrites `y` (ResNet's `ReLU(inplace=True)` right after a
    BatchNorm) -- autograd's version counter then raises in the backward, so the program fails
    the contract's L0 instead of returning a wrong gradient;
  * a weight at or near zero makes the division by `weight` meaningless -- the forward checks
    and falls back to the unmodified module for that step.

The module object stays in place (its `forward` is replaced on the instance), so parameter
names, module paths and profiler hooks are exactly the original's.
"""

import types

import torch
import torch.nn as nn

NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
LAYER_NORM_TYPES = (nn.LayerNorm,)
MIN_WEIGHT = 1e-6          # below this, (y - bias) / weight cannot be trusted
# rebuild the input and call ATen's fused backward (fast), or work from xhat directly (slower,
# one temporary fewer). Both are checked by the contract; the fused one is the default.
FUSED_BACKWARD = True


class _OutputActBatchNorm(torch.autograd.Function):
    """The module's own forward; a backward that rebuilds what it needs from the output.

    The forward is the unmodified `nn.BatchNorm*.forward`, so the output, the kernel it came
    from and the running statistics are exactly the original's (an L3 buffer check sees no
    difference). Only the gradient is computed differently: from `xhat = (y - bias) / weight`
    instead of from the stored input.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, eps, base_forward, running_mean, running_var):
        dims = [0] + list(range(2, x.dim()))
        # the statistics the forward normalised with; the module computes them too but does not
        # hand them out, and they are C numbers against an activation of millions
        var, mean = torch.var_mean(x, dims, correction=0)
        invstd = (var + eps).rsqrt()
        y = base_forward(x)
        ctx.save_for_backward(y, weight, bias, invstd, mean)
        ctx.dims, ctx.eps = dims, eps
        ctx.running = (running_mean, running_var)
        return y

    @staticmethod
    def backward(ctx, grad_y):
        y, weight, bias, invstd, mean = ctx.saved_tensors
        dims = ctx.dims
        shape = [1, -1] + [1] * (y.dim() - 2)
        if FUSED_BACKWARD and weight is not None:
            # rebuild the input and hand it to the kernel autograd would have used: one
            # full-size temporary that lives only for this call
            x = (y - bias.view(shape) if bias is not None else y.clone())
            x = x.mul_((1.0 / (weight * invstd)).view(shape)).add_(mean.view(shape))
            rm, rv = ctx.running
            gi, gw, gb = torch.ops.aten.native_batch_norm_backward(
                grad_y, x, weight, rm, rv, mean, invstd, True, ctx.eps,
                [ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]])
            return gi, gw, gb, None, None, None, None
        # y belongs to whoever comes next: never write into it
        xhat = y - bias.view(shape) if bias is not None else y.clone()
        if weight is not None:
            xhat = xhat.div_(weight.view(shape))
        grad_xhat = grad_y * weight.view(shape) if weight is not None else grad_y
        grad_weight = (grad_y * xhat).sum(dims) if ctx.needs_input_grad[1] else None
        grad_bias = grad_y.sum(dims) if ctx.needs_input_grad[2] else None
        grad_x = None
        if ctx.needs_input_grad[0]:
            # d/dx of ((x - mean) * invstd * weight + bias), with mean and var themselves
            # functions of x: invstd * (g - mean(g) - xhat * mean(g * xhat)), g = grad_xhat
            mean_g = grad_xhat.mean(dims, keepdim=True)
            mean_gx = (grad_xhat * xhat).mean(dims, keepdim=True)
            grad_x = (grad_xhat - mean_g - xhat * mean_gx).mul_(invstd.view(shape))
        return grad_x, grad_weight, grad_bias, None, None, None, None


class _OutputActLayerNorm(torch.autograd.Function):
    """The same trade for a LayerNorm, over the normalized dimensions instead of the batch.

    Which axes are reduced is all that separates the two: a LayerNorm normalises over the last
    `len(normalized_shape)` dimensions, so

        xhat = (x - mean) * rstd,   y = xhat * weight + bias

    with mean and rstd per row rather than per channel, and the same rearrangement gives back
    xhat = (y - bias) / weight and then x = xhat / rstd + mean.

    Cheaper here than for BatchNorm: `torch.native_layer_norm` is exactly what `F.layer_norm`
    calls and it *returns* mean and rstd, so the forward is the module's own computation and the
    statistics come out of it rather than from a second pass over x. The two saved tensors are a
    scalar per row against an activation of millions.

    Reached by the gate this strategy was hiding behind: `norm_candidates` asked for BATCH_COUPLED,
    which names the BatchNorms, and so offered nothing on the LayerNorm models. Normalising over
    the batch axis is what makes `chunked` unsafe; being able to rebuild the input from the output
    is arithmetic, and holds here too. What that opens, on the conditions the strategy already
    applies: SimMIM 2,356 MiB over 19 scopes, Aurora 1,784 over
    100, ClimaX 1,737 over 17, SAM 1,366 over 18, and Enformer 595 on top of the 5,512 its
    BatchNorms already gave.

    Walrus is the one that looks like it should be here and is not: its 3,072 MiB sits in 15
    `RMSGroupNorm` scopes, its own class, and all 48 of its LayerNorms fail the conditions. A
    root-mean-square norm has no mean to add back and would be a third backward, not this one.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, eps, normalized_shape):
        y, mean, rstd = torch.native_layer_norm(x, normalized_shape, weight, bias, eps)
        ctx.save_for_backward(y, weight, bias, mean, rstd)
        ctx.normalized_shape = normalized_shape
        return y

    @staticmethod
    def backward(ctx, grad_y):
        y, weight, bias, mean, rstd = ctx.saved_tensors
        ns = ctx.normalized_shape
        # y belongs to whoever comes next: never write into it. One full-size temporary, alive
        # only for this call, carries the rebuild.
        x = y - bias if bias is not None else y.clone()
        if weight is not None:
            x = x.div_(weight)
        # native_layer_norm already returns mean and rstd with the reduced dims kept as 1s
        # (input (B, L, D) over (D,) gives (B, L, 1)), so they broadcast as they are
        x = x.div_(rstd).add_(mean)
        gi, gw, gb = torch.ops.aten.native_layer_norm_backward(
            grad_y, x, ns, mean, rstd, weight, bias,
            [ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]])
        return gi, gw, gb, None, None


def _forward(self, x):
    if not (self.training and torch.is_grad_enabled()):
        return self._peaktriage_base_forward(x)
    if self.weight is not None and bool((self.weight.detach().abs() < MIN_WEIGHT).any()):
        # the reconstruction divides by the weight; fall back for this step
        return self._peaktriage_base_forward(x)
    return _OutputActBatchNorm.apply(x, self.weight, self.bias, self.eps, self._peaktriage_base_forward,
                                     self.running_mean, self.running_var)


def _forward_ln(self, x):
    if not (self.training and torch.is_grad_enabled()):
        return self._peaktriage_base_forward(x)
    if self.weight is not None and bool((self.weight.detach().abs() < MIN_WEIGHT).any()):
        return self._peaktriage_base_forward(x)
    return _OutputActLayerNorm.apply(x, self.weight, self.bias, self.eps,
                                     tuple(self.normalized_shape))


def apply_output_act(module: nn.Module) -> None:
    """Replace this normalization's forward with the output-activated one, in place."""
    if isinstance(module, NORM_TYPES):
        new = _forward
    elif isinstance(module, LAYER_NORM_TYPES):
        new = _forward_ln
    else:
        raise ValueError("output_act_norm expects a BatchNorm or LayerNorm module, "
                         f"got {type(module).__name__}")
    if getattr(module, "_peaktriage_base_forward", None) is not None:
        return
    module._peaktriage_base_forward = types.MethodType(type(module).forward, module)
    module.forward = types.MethodType(new, module)
