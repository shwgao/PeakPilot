"""Cap the cuDNN workspace of one convolution.

PyTorch chooses convolution algorithms for speed and pays whatever workspace they want. On
VGG-16 at batch 176 that is 9,703 MiB in a single backward-weight call -- 56% of the program's
peak -- and no torch.backends switch caps it: cudnn.benchmark off leaves the peak at 17,394 MiB,
deterministic leaves it there too and costs 2% time, benchmark on raises it to 21,200.

`apply_conv_cap(module, limit_mib)` replaces the convolution's forward with one that asks cuDNN
for its algorithms (already ordered by expected time) and runs the first one whose workspace fits
the limit. The module object stays in place, so parameter names, module paths and the profiler's
hooks are unchanged.

The extension is built on first use, against the CUDA and cuDNN headers that come with the
installed torch (its `nvidia/` packages) plus a CUDA toolkit include directory -- the pip CUDA
runtime ships its headers flat, without the `crt/` subdirectory a compile needs. Point
PEAKTRIAGE_CUDA_INCLUDE at a toolkit include directory if the default guesses miss.
"""

import os
import types
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
CONV_TYPES = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
_EXT = None


def _cuda_include():
    from_env = os.environ.get("PEAKTRIAGE_CUDA_INCLUDE")
    if from_env:
        return [from_env]
    guesses = []
    # a CUDA toolkit installed next to the checkout, then the usual system locations
    for parent in [HERE, *HERE.parents]:
        guesses.append(parent / ".baseline-deps" / "cuda-12.4" / "include")
    guesses += [Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "include", Path("/usr/local/cuda/include")]
    found = [str(p) for p in guesses if (p / "crt" / "host_defines.h").exists()]
    if not found:
        raise RuntimeError("no CUDA toolkit include directory with crt/host_defines.h; "
                           "set PEAKTRIAGE_CUDA_INCLUDE")
    return found[:1]


def extension():
    """Build (once) and return the cuDNN workspace-capped convolution extension."""
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        nvidia = Path(torch.__file__).resolve().parent.parent / "nvidia"
        include = [str(nvidia / "cudnn" / "include")] + _cuda_include()
        lib = nvidia / "cudnn" / "lib"
        _EXT = load(name="peaktriage_conv_cap", sources=[str(HERE / "conv_cap.cpp")],
                    extra_cflags=["-std=c++17"], extra_include_paths=include,
                    extra_ldflags=[f"-L{lib}", f"-Wl,-rpath,{lib}", "-l:libcudnn.so.9"], verbose=False)
    return _EXT


class _CappedConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding, dilation, groups, cap_bytes, out_shape):
        ext = extension()
        output = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        ext.convolution_forward(x.contiguous(), weight.contiguous(), output, list(padding), list(stride),
                                list(dilation), groups, cap_bytes)
        if bias is not None:
            output += bias.view([1, -1] + [1] * (output.dim() - 2))
        ctx.save_for_backward(x, weight)
        ctx.conf = (stride, padding, dilation, groups, cap_bytes)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        stride, padding, dilation, groups, cap_bytes = ctx.conf
        ext = extension()
        grad_output = grad_output.contiguous()
        grad_x = grad_w = grad_b = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.empty_like(x)
            ext.convolution_backward_input(grad_output, weight.contiguous(), grad_x, list(padding), list(stride),
                                           list(dilation), groups, cap_bytes)
        if ctx.needs_input_grad[1]:
            grad_w = torch.empty_like(weight)
            ext.convolution_backward_weight(grad_output, x.contiguous(), grad_w, list(padding), list(stride),
                                            list(dilation), groups, cap_bytes)
        if ctx.needs_input_grad[2]:
            grad_b = grad_output.sum([0] + list(range(2, grad_output.dim())))
        return grad_x, grad_w, grad_b, None, None, None, None, None, None


def _output_shape(x, weight, stride, padding, dilation):
    """The convolution's output shape, by the formula -- running the convolution to find out
    would double the forward's work, which is what the first version of this did."""
    spatial = [(x.shape[2 + i] + 2 * padding[i] - dilation[i] * (weight.shape[2 + i] - 1) - 1) // stride[i] + 1
               for i in range(x.dim() - 2)]
    return [x.shape[0], weight.shape[0], *spatial]


def _pair(value, n):
    return list(value) if isinstance(value, (tuple, list)) else [value] * n


def _forward(self, x):
    if (not x.is_cuda or x.dtype != torch.float32 or self.weight.dtype != torch.float32
            or self.padding_mode != "zeros" or isinstance(self.padding, str)
            or x.ndim != self.weight.ndim or torch.is_autocast_enabled() or not torch.is_grad_enabled()):
        return self._peaktriage_base_forward(x)
    n = x.dim() - 2
    stride, padding, dilation = _pair(self.stride, n), _pair(self.padding, n), _pair(self.dilation, n)
    shape = _output_shape(x, self.weight, stride, padding, dilation)
    return _CappedConvolution.apply(x, self.weight, self.bias, stride, padding, dilation,
                                    self.groups, self._peaktriage_cap_bytes, shape)


def apply_conv_cap(module: nn.Module, limit_mib: float = 64.0) -> None:
    """Run this convolution with the fastest cuDNN algorithm whose workspace is at most limit_mib."""
    if type(module) not in CONV_TYPES:
        raise ValueError(f"conv_cap expects a Conv module, got {type(module).__name__}")
    if getattr(module, "_peaktriage_base_forward", None) is not None:
        module._peaktriage_cap_bytes = int(limit_mib * 1024 ** 2)
        return
    module._peaktriage_cap_bytes = int(limit_mib * 1024 ** 2)
    module._peaktriage_base_forward = types.MethodType(type(module).forward, module)
    module.forward = types.MethodType(_forward, module)
