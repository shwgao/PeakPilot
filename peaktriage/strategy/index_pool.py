"""Keep a max pooling's argmax instead of its input.

`max_pool2d`/`max_pool3d` keep the whole input tensor so their backward can find, for every
output element, which input element it came from. The pooling kernel already computes exactly
that as indices, and ATen will return them (`return_indices=True`). With the indices in hand the
backward adds contributions from all windows sharing a maximum and the input is not needed:

    grad_input = zeros(input_shape).scatter_add_(2, indices, grad_output)      per (N, C)

For a 2x2x2 window the indices are one eighth as many elements as the input; as int64 that is a
quarter of the input's bytes (CosmoFlow: 13,200 MiB kept becomes 3,300).

The values are the same ones ATen's own backward scatters, so the gradient is unchanged. The
module object stays in place (its `forward` is replaced), so parameter names, module paths and
the profiler's hooks are unchanged.
"""

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

POOL_TYPES = (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d)
_BATCHED_RANK = {nn.MaxPool1d: 3, nn.MaxPool2d: 4, nn.MaxPool3d: 5}
KEEP_FRACTION = 0.25          # int64 indices, one per output element, against a four-byte input

_POOL_FN = {nn.MaxPool1d: F.max_pool1d, nn.MaxPool2d: F.max_pool2d, nn.MaxPool3d: F.max_pool3d}


class _IndexedMaxPool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, pool_fn, kernel, stride, padding, dilation, ceil_mode):
        y, indices = pool_fn(x, kernel, stride, padding, dilation, ceil_mode, True)
        ctx.save_for_backward(indices)
        ctx.shape = x.shape
        ctx.dtype = x.dtype
        return y

    @staticmethod
    def backward(ctx, grad_y):
        (indices,) = ctx.saved_tensors
        n, c = ctx.shape[0], ctx.shape[1]
        grad_x = torch.zeros(ctx.shape, dtype=ctx.dtype, device=grad_y.device)
        grad_x.view(n, c, -1).scatter_add_(2, indices.reshape(n, c, -1), grad_y.reshape(n, c, -1))
        return grad_x, None, None, None, None, None, None


def _forward(self, x):
    # The flattened scatter expects both a batch and a channel dimension.
    if not torch.is_grad_enabled() or self.return_indices or x.ndim != _BATCHED_RANK[type(self)]:
        return self._peaktriage_base_forward(x)
    return _IndexedMaxPool.apply(x, _POOL_FN[type(self)], self.kernel_size, self.stride,
                                 self.padding, self.dilation, self.ceil_mode)


def apply_index_pool(module: nn.Module) -> None:
    """Replace this pooling's forward with the index-keeping one, in place."""
    if type(module) not in POOL_TYPES:
        raise ValueError(f"index_pool expects a MaxPool module, got {type(module).__name__}")
    if getattr(module, "_peaktriage_base_forward", None) is not None:
        return
    module._peaktriage_base_forward = types.MethodType(type(module).forward, module)
    module.forward = types.MethodType(_forward, module)
