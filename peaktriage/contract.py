"""The model-file contract, and generic traversal of whatever it returns.

A model file must export:

    get_model()               -> nn.Module
    get_inputs(batch_size)    -> (inputs, batch_index, is_batched)

`inputs` may be a tensor, a tuple/list of tensors, a dict, or any nesting of
those.

Optionally a file may export:

    get_loss(output)          -> scalar Tensor
    get_optimizer(model)      -> torch.optim.Optimizer

Both have defaults, but a model whose output needs a real loss (e.g. a dict of
heads) should supply get_loss so the training peak we measure is the training
peak the user actually pays.

Two optional constants, CHECK_STEPS and KERNELS, are described in
`peaktriage.flow.model_settings`.
"""

import importlib.util
import os
import sys
from collections.abc import Mapping
from typing import Any, Callable, Optional

import torch


def seed_everything(seed: int):
    """Python, NumPy (if present) and torch, CPU and CUDA."""
    import random
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % (2 ** 32))
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_module(model_file: str):
    """Import a model file by path, under its own `peaktriage_target_*` name.

    The module IS registered in sys.modules. Dynamo imports a function's
    defining module by name when it traces it, so `torch.compile` applied to
    any submodule of a program loaded without registration dies with
    InternalTorchDynamoError: No module named 'peaktriage_target_enformer'.
    Compile at the root survived only because the root's forward is traced
    from the object.
    """
    model_file = os.path.abspath(model_file)
    name = "peaktriage_target_" + os.path.basename(model_file)[:-3]
    spec = importlib.util.spec_from_file_location(name, model_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {model_file}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    # Search may replace a program with one of the same length within a
    # single timestamp tick. Execute the source that the cache hashed.
    with open(model_file, "rb") as f:
        code = compile(f.read(), model_file, "exec")
    exec(code, module.__dict__)
    for required in ("get_model", "get_inputs"):
        if not hasattr(module, required):
            raise AttributeError(f"{model_file} does not export {required}()")
    return module


def map_tensors(obj: Any, fn: Callable[[torch.Tensor], Any]) -> Any:
    """Apply `fn` to every tensor in an arbitrarily nested container.

    Container types are preserved, including namedtuples.  Non-tensor leaves
    pass through untouched.
    """
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, Mapping):
        # Not just dict: HuggingFace processors return BatchEncoding (a UserDict).  Treating it as an opaque leaf
        # leaves its tensors on the CPU and the model dies on a device mismatch.
        mapped = {k: map_tensors(v, fn) for k, v in obj.items()}
        if type(obj) is dict:
            return mapped
        try:
            return type(obj)(mapped)
        except Exception:
            return mapped
    if isinstance(obj, tuple):
        mapped = [map_tensors(v, fn) for v in obj]
        if hasattr(obj, "_fields"):  # namedtuple
            return type(obj)(*mapped)
        return tuple(mapped)
    if isinstance(obj, list):
        return [map_tensors(v, fn) for v in obj]
    return obj


def iter_tensors(obj: Any):
    """Yield every tensor in an arbitrarily nested container, in order."""
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, Mapping):
        for v in obj.values():
            yield from iter_tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from iter_tensors(v)


def to_device(obj: Any, device: str) -> Any:
    return map_tensors(obj, lambda t: t.to(device))


def call_model(model: torch.nn.Module, inputs: Any):
    """Invoke the model on whatever get_inputs() returned.

    The contract passes the whole container as ONE positional argument: the
    model's forward is `def forward(self, inputs)` and unpacks the tuple itself.
    """
    return model(inputs)


def default_loss(output: Any) -> torch.Tensor:
    """A loss that produces a real backward pass for any output shape.

    Sum of squared means over every tensor leaf that requires grad.  This is not
    the model's true objective, but it touches every output head, so the
    resulting backward graph -- and therefore the memory we measure -- matches
    the real one in structure.  Models that need the true objective should
    export get_loss().
    """
    leaves = [t for t in iter_tensors(output) if t.requires_grad and t.is_floating_point()]
    if not leaves:
        raise ValueError("model output contains no differentiable tensor; export get_loss()")
    return sum(t.float().pow(2).mean() for t in leaves)


def resolve_loss(module) -> Callable[[Any], torch.Tensor]:
    return getattr(module, "get_loss", default_loss)


def resolve_optimizer(module, model: torch.nn.Module) -> Optional[torch.optim.Optimizer]:
    factory = getattr(module, "get_optimizer", None)
    if factory is not None:
        return factory(model)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return None
    return torch.optim.Adam(params, lr=1e-4)


def build_model(module, profiler=None) -> torch.nn.Module:
    """Call get_model(), passing the profiler through when it accepts one."""
    import inspect

    try:
        if profiler is not None and "profiler" in inspect.signature(module.get_model).parameters:
            return module.get_model(profiler=profiler)
    except (TypeError, ValueError):
        pass
    return module.get_model()
