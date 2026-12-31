"""Boundary instrumentation: a real module, not a string template.

The previous harness emitted this logic as a ~300-line f-string with doubled
braces throughout, which is why it was never extended.  Here it is an ordinary
importable module that the runner subprocess imports, so it can be unit-tested
directly.

Two things this adds over the previous version:

1.  **Backward boundaries.**  The old builder registered forward hooks only and,
    in train mode, never called .backward() at all -- so the "training" tree was
    a forward pass with grad enabled.  Measured understatement of the true
    training peak: 0% on Enformer, 7% on CosmoFlow, 17% on SimMIM, and 0%
    attribution of backward memory on all three.  Backward is recorded as a flat
    sequence of intervals keyed to the same boundaries as forward, rather than as
    a fake tree: the autograd engine has no call stack, and inventing a nesting
    for it would be attribution we cannot justify.

2.  **Stable boundary keys.**  The paper claims nodes carry keys that survive a
    rewrite; the old code keyed on the module path alone, which changes the
    moment the agent edits the file.  A key is now
    (kind, qualname, path, source file:line).
"""

import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch


def _no_dynamo(fn):
    """Run this hook eagerly, never as part of a compiled graph.

    A measurement tool must not change which programs are legal. Dynamo traces
    into forward hooks, and the instrumentation does several things it cannot
    represent -- reading torch.cuda counters, walking `model.parameters()` for
    the gradient footprint, taking `id()` of output tensors to count each once.
    With the output walk added, tracing Enformer under `torch.compile` stopped
    at `_grad_now` and the candidate was recorded as did_not_run, when the same
    program profiled fine one commit earlier. Disabling Dynamo here graph-breaks
    at each boundary, which the profiler already forces anyway.
    """
    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    if disable is None:
        disable = getattr(getattr(torch, "_dynamo", None), "disable", None)
    return disable(fn) if disable is not None else fn


# --------------------------------------------------------------------------
# boundary identity
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BoundaryKey:
    """Identity of a code boundary, stable across program rewrites.

    `path` (the nn.Module path) is the volatile part -- an agent that wraps a
    submodule changes it.  `qualname` and `source` survive that, so attribution
    can still be matched across iterations when the path shifts.
    """

    kind: str        # "module" | "function" | "phase"
    qualname: str    # class name for modules, function name otherwise
    path: str        # dotted nn.Module path, "" for the root
    source: str      # "file.py:lineno", "" when unavailable

    def to_dict(self) -> dict:
        return {"kind": self.kind, "qualname": self.qualname,
                "path": self.path, "source": self.source}


def _source_of(cls) -> str:
    try:
        file = inspect.getsourcefile(cls)
        line = inspect.getsourcelines(cls)[1]
        if file:
            return f"{file.rsplit('/', 1)[-1]}:{line}"
    except (OSError, TypeError):
        pass
    return ""


# --------------------------------------------------------------------------
# records
# --------------------------------------------------------------------------

@dataclass
class ForwardNode:
    key: BoundaryKey
    depth: int
    order: int = 0            # completion order, for "what was live before the peak"
    t_in: float = 0.0
    t_out: float = 0.0
    mem_in: float = 0.0      # MB allocated at entry
    mem_out: float = 0.0     # MB allocated at exit
    local_peak: float = 0.0  # MB, CUDA high-water mark over this boundary's window
    subtree_peak: float = 0.0
    own_param_mb: float = 0.0   # non-recursive, so a sum over the tree is the total
    own_buffer_mb: float = 0.0
    # Bytes of the tensors this boundary returns. What a recompute of this
    # boundary CANNOT free: the consumer holds the output either way. -1 means
    # a profile that predates the measurement.
    own_output_mb: float = -1.0
    # Random draws consumed inside this window, read off the CUDA Philox
    # offset (-1 when the generator does not expose it) and a flag for the
    # CPU generator. A functional `F.dropout` in a hand-written forward is
    # invisible to a module walk; this is what executed, not what is declared.
    rng_draws: int = -1
    rng_cpu_changed: bool = False
    children: List["ForwardNode"] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "key": self.key.to_dict(),
            "rng_draws": self.rng_draws,
            "rng_cpu_changed": self.rng_cpu_changed,
            "name": self.key.qualname,
            "module_path": self.key.path,
            "depth": self.depth,
            "order": self.order,
            "start_time": self.t_in,
            "end_time": self.t_out,
            "forward_time": self.t_out - self.t_in,
            "mem_in": self.mem_in,
            "mem_out": self.mem_out,
            "local_peak": self.local_peak,
            "peak_memory": self.subtree_peak,
            "own_param_mb": self.own_param_mb,
            "own_buffer_mb": self.own_buffer_mb,
            "own_output_mb": self.own_output_mb,
            "children": [c.to_dict() for c in self.children],
        }


@dataclass
class BackwardRecord:
    """One module's backward interval.  Flat by design -- see module docstring."""

    key: BoundaryKey
    order: int
    t_in: float = 0.0
    t_out: float = 0.0
    mem_in: float = 0.0
    mem_out: float = 0.0
    local_peak: float = 0.0

    def to_dict(self) -> dict:
        return {
            "key": self.key.to_dict(),
            "module_path": self.key.path,
            "order": self.order,
            "backward_time": self.t_out - self.t_in,
            "mem_in": self.mem_in,
            "mem_out": self.mem_out,
            "local_peak": self.local_peak,
            # backward frees the activations it consumes; negative is normal
            "released": self.mem_in - self.mem_out,
        }


# --------------------------------------------------------------------------
# the recorder
# --------------------------------------------------------------------------

MB = 1024.0 ** 2

_OUTPUT_WALK_LIMIT = 256      # containers deeper or wider than this are rare and not worth the hook time


def output_mb(obj: Any) -> float:
    """Bytes of the tensors a boundary returned, in MB, counting each once.

    This is the half of a boundary's retention that recompute cannot free: the
    caller holds the output whether or not the interior is recomputed. A
    boundary that retains no more than this has nothing to trade -- see
    Attribution.recomputable.
    """
    seen: set = set()
    total = 0.0
    stack = [obj]
    visits = 0
    while stack and visits < _OUTPUT_WALK_LIMIT:
        o = stack.pop()
        visits += 1
        if torch.is_tensor(o):
            if id(o) not in seen:
                seen.add(id(o))
                total += o.numel() * o.element_size() / MB
        elif isinstance(o, (tuple, list)):
            stack.extend(o)
        elif isinstance(o, dict):
            stack.extend(o.values())
    return total


class BoundaryRecorder:
    """Records forward tree + backward intervals + a global peak witness."""

    def __init__(self, device: str = "cuda:0", backward_hooks: bool = True):
        # register_full_backward_hook wraps a module's output in a custom
        # autograd Function, and PyTorch then forbids modifying that output in
        # place. So the instrumentation itself makes in-place rewrites illegal:
        # nn.LeakyReLU(inplace=True) raises under the profiler and runs fine
        # without it, worth 9.3% of CosmoFlow's peak. A measurement tool must not
        # change which programs are legal, so this can be switched off.
        self.backward_hooks = backward_hooks
        self.device = device
        self.cuda = torch.cuda.is_available() and "cuda" in device

        self.roots: List[ForwardNode] = []
        self.stack: List[ForwardNode] = []
        self.depth = 1

        self._fwd_order = 0
        self._static: Dict[int, tuple] = {}   # id(module) -> (own_param_mb, own_buffer_mb)

        self.backward: List[BackwardRecord] = []
        self.phases: List[BackwardRecord] = []
        self._bwd_open: Dict[int, BackwardRecord] = {}
        self._bwd_order = 0

        # Which phase() context is open. A checkpointed region re-runs its
        # forward inside backward, and those re-runs fire the forward hooks
        # again. Recorded as forward-tree nodes they double the checkpointed
        # blocks' mass and, because non-reentrant checkpoint stops the re-run
        # early with an exception once it has what it needs, their post hooks
        # never fire: the node stays open on the stack and every later re-run
        # nests under it. On Enformer after one checkpoint edit the tree had 231
        # duplicated paths, the root "held" 45.9 GB against a 34.4 GB peak, and
        # the wrapper `_trunk` at 78% of that root no longer looked like the
        # whole program, so the planner checkpointed it. Re-runs are kept, flat,
        # in `recompute`, and the forward tree stays the forward.
        self.current_phase: str = "forward"
        self.recompute: List[BackwardRecord] = []
        self._rc_open: Dict[int, BackwardRecord] = {}
        self.n_recompute_fired = 0

        # global high-water mark, plus the innermost boundary that witnessed it
        self.global_peak: float = 0.0
        self.peak_witness: Optional[BoundaryKey] = None
        self.peak_phase: str = ""
        # gradient footprint at the instant of the peak.  Gradients accumulate
        # through backward and are freed by zero_grad(set_to_none=True), so a
        # single end-of-step reading is wrong at both ends: it reports 0 if taken
        # after zero_grad, and the full footprint if taken at the end of backward.
        self.peak_grad_mb: float = 0.0
        self._model = None

        self._keys: Dict[int, BoundaryKey] = {}
        self._handles: List[Any] = []
        # phase() windows currently open, so a boundary reset inside one can
        # credit the phase with the high-water mark it is about to erase
        self._phase_open: List[Any] = []
        self._rng_in: Dict[int, tuple] = {}

        # coverage bookkeeping -> reported as an attribution-quality statistic
        self.n_modules = 0
        self.n_fwd_fired = 0
        self.n_bwd_fired = 0

    # -- memory primitives -------------------------------------------------

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize(self.device)

    def _allocated(self) -> float:
        if not self.cuda:
            return 0.0
        self._sync()
        return torch.cuda.memory_allocated(self.device) / MB

    def _read_peak(self) -> float:
        if not self.cuda:
            return 0.0
        self._sync()
        return torch.cuda.max_memory_allocated(self.device) / MB

    def _reset_peak(self):
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

    def _grad_now(self) -> float:
        if self._model is None:
            return 0.0
        return sum(p.grad.numel() * p.grad.element_size()
                   for p in self._model.parameters() if p.grad is not None) / MB

    def _fold_peak(self):
        """Credit the high-water mark since the last reset to every open window.

        Each boundary resets the CUDA peak counter at entry so that its own
        window reads its own peak. The reset also erases what the enclosing
        windows saw since THEIR last reset: a parent that allocates and frees a
        temporary before calling its child lost that temporary, its local_peak
        read the child's, and the hook peak came in under the clean peak with
        nothing pointing at the boundary responsible. Folding the counter into
        every open window before resetting keeps each window's peak exact over
        its whole span. One extra counter read per boundary entry.
        """
        if not self.cuda:
            return
        peak = self._read_peak()
        for node in self.stack:
            node.local_peak = max(node.local_peak, peak)
        for rec in self._bwd_open.values():
            rec.local_peak = max(rec.local_peak, peak)
        for rec in self._rc_open.values():
            rec.local_peak = max(rec.local_peak, peak)
        for ph in self._phase_open:
            ph.peak = max(ph.peak, peak)

    def _rng_offset(self) -> tuple:
        """(CUDA Philox offset or -1, CPU generator state hash) right now."""
        cuda = -1
        if self.cuda:
            try:
                idx = torch.device(self.device).index or 0
                cuda = int(torch.cuda.default_generators[idx].get_offset())
            except Exception:
                cuda = -1
        try:
            cpu = hash(torch.default_generator.get_state().numpy().tobytes())
        except Exception:
            cpu = 0
        return cuda, cpu

    def _witness(self, peak: float, key: BoundaryKey, phase: str):
        """Record the innermost boundary that saw a new global high-water mark.

        Boundaries close innermost-first, so the first boundary to report a given
        peak value is the tightest code region containing it.  Strict `>` keeps
        that first (innermost) witness rather than letting an ancestor overwrite
        it with the same value.
        """
        if peak > self.global_peak:
            self.global_peak = peak
            self.peak_witness = key
            self.peak_phase = phase
            # only on a new high-water mark, so this walk is rare
            self.peak_grad_mb = self._grad_now()

    # -- forward -----------------------------------------------------------

    @_no_dynamo
    def _pre(self, module, _inputs):
        key = self._keys.get(id(module))
        if key is None:
            return
        if self.current_phase != "forward":
            # A recompute inside backward: a window and a witness, not a tree
            # node. No stack, so a re-run that ends early cannot corrupt it.
            rec = BackwardRecord(key=key, order=len(self.recompute),
                                 mem_in=self._allocated(), t_in=time.perf_counter())
            self._fold_peak()
            self._reset_peak()
            self._rc_open[id(module)] = rec
            return
        self.n_fwd_fired += 1
        params, buffers = self._static.get(id(module), (0.0, 0.0))
        node = ForwardNode(key=key, depth=self.depth,
                           own_param_mb=params, own_buffer_mb=buffers,
                           mem_in=self._allocated(), t_in=time.perf_counter())
        self._rng_in[id(node)] = self._rng_offset()
        self._fold_peak()
        self._reset_peak()
        (self.stack[-1].children if self.stack else self.roots).append(node)
        self.stack.append(node)
        self.depth += 1

    @_no_dynamo
    def _post(self, module, _inputs, _outputs):
        if self.current_phase != "forward":
            rec = self._rc_open.pop(id(module), None)
            if rec is None:
                return
            self.n_recompute_fired += 1
            rec.local_peak = max(rec.local_peak, self._read_peak())
            rec.t_out = time.perf_counter()
            rec.mem_out = self._allocated()
            self._witness(rec.local_peak, rec.key, "recompute")
            self.recompute.append(rec)
            return
        if not self.stack:
            return
        node = self.stack.pop()
        self.depth -= 1
        node.order = self._fwd_order
        self._fwd_order += 1
        # _read_peak synchronizes CUDA. Timestamp afterwards so a leaf's final
        # asynchronous kernels count towards its measured forward cost.
        node.local_peak = max(node.local_peak, self._read_peak())
        node.t_out = time.perf_counter()
        node.mem_out = self._allocated()
        node.own_output_mb = output_mb(_outputs)
        rin = self._rng_in.pop(id(node), None)
        if rin is not None:
            cuda, cpu = self._rng_offset()
            node.rng_draws = (cuda - rin[0]) if (cuda >= 0 and rin[0] >= 0) else -1
            node.rng_cpu_changed = cpu != rin[1]
        self._witness(node.local_peak, node.key, "forward")

    # -- backward ----------------------------------------------------------

    @_no_dynamo
    def _bwd_pre(self, module, _grad_output):
        key = self._keys.get(id(module))
        if key is None:
            return
        rec = BackwardRecord(key=key, order=self._bwd_order,
                             mem_in=self._allocated(), t_in=time.perf_counter())
        self._bwd_order += 1
        self._fold_peak()
        self._reset_peak()
        self._bwd_open[id(module)] = rec

    @_no_dynamo
    def _bwd_post(self, module, _grad_input, _grad_output):
        rec = self._bwd_open.pop(id(module), None)
        if rec is None:
            return
        self.n_bwd_fired += 1
        rec.local_peak = max(rec.local_peak, self._read_peak())
        rec.t_out = time.perf_counter()
        rec.mem_out = self._allocated()
        self._witness(rec.local_peak, rec.key, "backward")
        self.backward.append(rec)

    # -- an explicit boundary for anything outside the model ---------------

    def phase(self, name: str):
        """Context manager wrapping loss / backward / optimizer step.

        Without this, allocations between module boundaries sit outside every
        peak window and the global witness misses them.
        """
        recorder = self

        class _Phase:
            def __enter__(inner):
                inner.key = BoundaryKey("phase", name, name, "")
                inner.prev_phase = recorder.current_phase
                recorder.current_phase = name
                inner.mem_in = recorder._allocated()
                inner.t_in = time.perf_counter()
                inner.peak = 0.0
                recorder._fold_peak()
                recorder._reset_peak()
                recorder._phase_open.append(inner)
                return inner

            def __exit__(inner, *_exc):
                recorder.current_phase = inner.prev_phase
                if inner in recorder._phase_open:
                    recorder._phase_open.remove(inner)
                peak = max(inner.peak, recorder._read_peak())
                mem_out = recorder._allocated()
                recorder._witness(peak, inner.key, name)
                # Phases are boundaries too. Without recording them, a peak that
                # forms between module calls -- in the model's own forward code --
                # names a witness that no boundary list contains, and attribution
                # degrades to peak_type "unknown" with no decomposition.
                recorder.phases.append(BackwardRecord(
                    key=inner.key, order=len(recorder.phases),
                    t_in=inner.t_in, t_out=time.perf_counter(),
                    mem_in=inner.mem_in, mem_out=mem_out, local_peak=peak))
                return False

        return _Phase()

    # -- registration ------------------------------------------------------

    def register(self, model: torch.nn.Module):
        self._model = model
        for path, module in model.named_modules():
            if module is model:
                continue
            self.n_modules += 1
            key = BoundaryKey(kind="module",
                              qualname=type(module).__name__,
                              path=path,
                              source=_source_of(type(module)))
            self._keys[id(module)] = key
            self._static[id(module)] = (
                sum(p.numel() * p.element_size()
                    for p in module.parameters(recurse=False)) / MB,
                sum(b.numel() * b.element_size()
                    for b in module.buffers(recurse=False)) / MB,
            )
            self._handles.append(module.register_forward_pre_hook(self._pre))
            self._handles.append(module.register_forward_hook(self._post))
            # full backward hooks are best-effort: they do not fire for modules
            # whose forward returns non-tensors or mutates inputs in place.  We
            # count what fired so coverage is reported, not assumed.
            if self.backward_hooks:
                try:
                    self._handles.append(module.register_full_backward_pre_hook(self._bwd_pre))
                    self._handles.append(module.register_full_backward_hook(self._bwd_post))
                except (AttributeError, RuntimeError):
                    pass

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # -- results -----------------------------------------------------------

    def coverage(self) -> dict:
        return {
            "modules": self.n_modules,
            "forward_boundaries_fired": self.n_fwd_fired,
            "backward_boundaries_fired": self.n_bwd_fired,
            "backward_coverage": (self.n_bwd_fired / self.n_fwd_fired) if self.n_fwd_fired else 0.0,
            "recompute_boundaries_fired": self.n_recompute_fired,
        }


def propagate_subtree_peak(node: ForwardNode) -> float:
    """Bottom-up max, so peaks are comparable across granularities.

    An internal node's own window is truncated by its children's peak resets, so
    its honest peak is the max over its subtree.
    """
    best = node.local_peak
    for child in node.children:
        best = max(best, propagate_subtree_peak(child))
    node.subtree_peak = best
    return best
