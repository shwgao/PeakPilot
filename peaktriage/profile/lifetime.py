"""Allocation-lifetime profile of one step: every CUDA block, when it lived, and who kept it.

    python -m peaktriage.profile.lifetime --model examples/enformer.py \
        --batch-size 3 --mode train --out life.json [--seed 2701]

Three signals, recorded on the same step and on one clock (unix microseconds):

  allocator   torch.cuda.memory._record_memory_history: every block's alloc and
              free, with its size and the Python frames that asked for it.
  scopes      forward pre/post hooks on every module: entry and exit time, the
              allocated bytes at both, and the storages the call returned.
  saved       saved_tensors_hooks around forward+loss+backward: for each tensor
              autograd keeps, the innermost module that saved it, its storage,
              shape and dtype, and the first time backward unpacked it.

No full backward hook is registered. The window profiler's backward hooks wrap
module outputs in an autograd Function, and on ClimaX that changes which K/V
projection MultiheadAttention runs (identity of key and value is lost): the
forward-end memory moves from 30107 to 35004 MiB. Forward hooks and saved-tensor
hooks return every tensor unchanged. Whether that holds for a given program is
not assumed: the step is also run clean, and the report carries both peaks.

`--mode nograd` records the forward alone under torch.no_grad(), model in train
mode: the growth a scope has when nothing inside it is kept for backward, which
is what a checkpointed scope's own forward costs.

`--timing-steps N` (train mode) adds, after the recorded step, N steps timed
with a CUDA synchronize at every module boundary of the forward -- each
module's inclusive forward ms, summed over its calls in one step, median over
steps -- and N plain steps timed per phase. The recorded step's own timestamps
are not GPU time: kernels run asynchronously and the allocator trace slows it.
"""

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict

import torch

_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from peaktriage.contract import (  # noqa: E402
    build_model, call_model, load_model_module, resolve_loss, resolve_optimizer, to_device,
)
from peaktriage.contract import seed_everything  # noqa: E402
from peaktriage.verify.check import pin_precision  # noqa: E402

MIB = 1024.0 ** 2


def now_us() -> int:
    return time.time_ns() // 1000


def _storages(obj, limit=256):
    """(data_ptr, nbytes) of every CUDA storage in a returned structure, once each."""
    out, seen, stack, visits = [], set(), [obj], 0
    while stack and visits < limit:
        o = stack.pop()
        visits += 1
        if torch.is_tensor(o):
            if o.is_cuda:
                try:
                    st = o.untyped_storage()
                    key = (st.data_ptr(), st.nbytes())
                except (RuntimeError, NotImplementedError):
                    continue
                if key not in seen:
                    seen.add(key)
                    out.append(list(key))
        elif isinstance(o, (tuple, list)):
            stack.extend(o)
        elif isinstance(o, dict):
            stack.extend(o.values())
    return out


class Recorder:
    """Module calls, phases and saved tensors, timestamped in unix microseconds."""

    def __init__(self, model, device):
        self.device = device
        self.calls, self.stack, self.phases, self.saved = [], [], [], []
        self.phase_name = "outside"
        self.handles = []
        for path, module in model.named_modules():
            name = type(module).__name__
            self.handles.append(module.register_forward_pre_hook(self._pre(path, name)))
            self.handles.append(module.register_forward_hook(self._post()))

    def allocated(self) -> int:
        return int(torch.cuda.memory_allocated(self.device))

    def _pre(self, path, name):
        def hook(module, inputs):
            # inputs matter: a checkpoint keeps them alive until its backward
            self.stack.append({"path": path, "name": name, "phase": self.phase_name,
                               "depth": len(self.stack), "t_in_us": now_us(),
                               "mem_in": self.allocated(), "inputs": _storages(inputs),
                               # dim 0 decides how torch.chunk splits: 7 into 2 is 4 + 3
                               "input_shapes": [list(t.shape) for t in inputs if torch.is_tensor(t)][:4]})
        return hook

    def _post(self):
        def hook(module, inputs, output):
            if not self.stack:
                return
            rec = self.stack.pop()
            rec["t_out_us"] = now_us()
            rec["mem_out"] = self.allocated()
            rec["outputs"] = _storages(output)
            self.calls.append(rec)
        return hook

    def phase(self, name):
        rec = self

        class _Phase:
            def __enter__(inner):
                inner.prev = rec.phase_name
                rec.phase_name = name
                inner.row = {"name": name, "t_in_us": now_us(), "mem_in": rec.allocated()}
                return inner

            def __exit__(inner, *_exc):
                inner.row["t_out_us"] = now_us()
                inner.row["mem_out"] = rec.allocated()
                rec.phases.append(inner.row)
                rec.phase_name = inner.prev
                return False

        return _Phase()

    # saved tensors ---------------------------------------------------------
    def pack(self, tensor):
        i = len(self.saved)
        row = {"t_us": now_us(), "phase": self.phase_name,
               "scope": self.stack[-1]["path"] if self.stack else None,
               "scopes": [s["path"] for s in self.stack],
               "shape": list(tensor.shape), "dtype": str(tensor.dtype),
               "cuda": bool(tensor.is_cuda), "ptr": 0, "nbytes": 0, "unpack_us": None}
        if tensor.is_cuda:
            try:
                st = tensor.untyped_storage()
                row["ptr"], row["nbytes"] = st.data_ptr(), st.nbytes()
            except (RuntimeError, NotImplementedError):
                pass
        self.saved.append(row)
        return (i, tensor)

    def unpack(self, packed):
        i, tensor = packed
        row = self.saved[i]
        if row["unpack_us"] is None:
            row["unpack_us"] = now_us()
        return tensor

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


class _StepHooks:
    """Saved-tensor hooks for the step, stepped aside for torch.utils.checkpoint.

    Non-reentrant checkpoint saves its inputs through the default hook stack
    before it installs its own. With any outer hook on that stack the
    recompute no longer sees the inputs' Python identity, and a program that
    branches on it fails: ClimaX's chunked var_agg recomputes MultiheadAttention
    with key is value lost and raises CheckpointError, while the same program
    runs clean without the profiler. So during an outermost forward call to
    checkpoint the profiler's hooks are popped and pushed back after. What
    checkpoint saves inside its region is not kept by the program anyway.
    """

    def __init__(self, rec):
        self.rec, self.depth, self.orig = rec, 0, None

    def __enter__(self):
        import torch.utils.checkpoint as tuc
        self.orig = tuc.checkpoint
        rec, outer = self.rec, self

        def checkpoint(function, *args, **kwargs):
            step_aside = outer.depth == 0 and rec.phase_name in ("forward", "loss")
            if step_aside:
                torch._C._autograd._pop_saved_tensors_default_hooks()
            outer.depth += 1
            try:
                return outer.orig(function, *args, **kwargs)
            finally:
                outer.depth -= 1
                if step_aside:
                    torch._C._autograd._push_saved_tensors_default_hooks(rec.pack, rec.unpack)

        tuc.checkpoint = checkpoint
        torch._C._autograd._push_saved_tensors_default_hooks(rec.pack, rec.unpack)
        return self

    def __exit__(self, *_exc):
        import torch.utils.checkpoint as tuc
        torch._C._autograd._pop_saved_tensors_default_hooks()
        tuc.checkpoint = self.orig
        return False


def _trim(frames, keep_files):
    """The frames a pattern match can use: model source and torch.nn, three at most."""
    out = []
    for f in frames or []:
        name = f.get("filename", "")
        if any(k in name for k in keep_files):
            out.append([name.rsplit("/", 1)[-1], f.get("line"), f.get("name")])
        if len(out) >= 3:
            break
    return out


STEPS_RUN = [0]


def _step(model, inputs, loss_fn, optimizer, train, rec=None):
    STEPS_RUN[0] += 1

    def ph(name):
        return rec.phase(name) if rec is not None else _Null()

    if not train:
        with torch.no_grad():
            with ph("forward"):
                return call_model(model, inputs)
    with ph("forward"):
        output = call_model(model, inputs)
    with ph("loss"):
        loss = loss_fn(output)
    with ph("backward"):
        loss.backward()
    if optimizer is not None:
        with ph("optimizer"):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return output


def _timing(model, inputs, loss_fn, optimizer, steps, device):
    """Inclusive forward ms per module path, and ms per phase of a plain step."""
    per = defaultdict(list)
    cur = defaultdict(float)
    stack, on = [], [False]
    handles = []
    for path, module in model.named_modules():
        def pre(mod, inp, path=path):
            if on[0]:
                torch.cuda.synchronize(device)
                stack.append((path, time.perf_counter()))

        def post(mod, inp, out, path=path):
            if not on[0]:
                return
            torch.cuda.synchronize(device)
            while stack and stack[-1][0] != path:
                stack.pop()
            if stack:
                cur[path] += (time.perf_counter() - stack.pop()[1]) * 1000.0
        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post))
    try:
        for _ in range(steps):
            STEPS_RUN[0] += 1
            cur.clear()
            on[0] = True
            output = call_model(model, inputs)
            on[0] = False
            loss_fn(output).backward()
            if optimizer is not None:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for p, v in cur.items():
                per[p].append(v)
    finally:
        on[0] = False
        for h in handles:
            h.remove()
    phases = defaultdict(list)
    for _ in range(steps):
        STEPS_RUN[0] += 1
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        output = call_model(model, inputs)
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        loss_fn(output).backward()
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        if optimizer is not None:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        t3 = time.perf_counter()
        for k, v in (("forward", t1 - t0), ("loss_backward", t2 - t1), ("optimizer", t3 - t2), ("step", t3 - t0)):
            phases[k].append(v * 1000.0)
    return {"steps": steps,
            "forward_ms": {p: statistics.median(v) for p, v in per.items()},
            "phase_ms": {k: statistics.median(v) for k, v in phases.items()}}


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--mode", choices=["train", "nograd"], default="train")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--max-entries", type=int, default=4_000_000)
    ap.add_argument("--timing-steps", type=int, default=0,
                    help="train mode: time each module's forward over N synchronized steps after recording")
    ap.add_argument("--actions", default="[]",
                    help='JSON list of runtime rewrites to profile, e.g. [{"kind":"checkpoint","path":"stem"}]')
    ap.add_argument("--measure-out", default=None,
                    help="first measure the program hook-free (peak, step time) into this file, in the same "
                         "process, then profile it: one process launch instead of two")
    ap.add_argument("--measure-warmup", type=int, default=3)
    ap.add_argument("--measure-steps", type=int, default=10)
    args = ap.parse_args()

    device = args.device
    torch.cuda.set_device(device)
    pin_precision()
    if args.measure_out:
        from pathlib import Path as _Path
        from peaktriage.profile.measure import SEED, measure_program
        measure_program(args.model, args.batch_size, _Path(args.measure_out), args.measure_warmup,
                        args.measure_steps, SEED if args.seed is None else args.seed)
        torch.cuda.empty_cache()
    if args.seed is not None:
        seed_everything(args.seed)
    module = load_model_module(args.model)
    model = build_model(module).to(device)
    model.train()
    actions = json.loads(args.actions)
    if actions:
        from peaktriage.strategy.runtime_wrap import apply_action
        for a in actions:
            apply_action(model, a)
    inputs, _, _ = module.get_inputs(args.batch_size)
    inputs = to_device(inputs, device)
    loss_fn = resolve_loss(module)
    optimizer = resolve_optimizer(module, model)
    train = args.mode == "train"

    # Optimizer state exists in both modes: the no-grad view is a diagnostic of
    # the same warmed program, not a deployment inference peak.
    for _ in range(max(1, args.warmup)):
        _step(model, inputs, loss_fn, optimizer, True)
    torch.cuda.synchronize(device)

    # clean step: the peak the recorded step must reproduce
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    _step(model, inputs, loss_fn, optimizer, train)
    torch.cuda.synchronize(device)
    clean_peak = torch.cuda.max_memory_allocated(device)

    # recorded step
    rec = Recorder(model, device)
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.memory._record_memory_history(enabled="all", context=None, stacks="python",
                                             max_entries=args.max_entries)
    baseline = int(torch.cuda.memory_allocated(device))
    start_us = now_us()
    try:
        if train:
            with _StepHooks(rec):
                _step(model, inputs, loss_fn, optimizer, True, rec)
        else:
            _step(model, inputs, loss_fn, optimizer, False, rec)
        torch.cuda.synchronize(device)
        end_us = now_us()
        recorded_peak = torch.cuda.max_memory_allocated(device)
        snapshot = torch.cuda.memory._snapshot()
    finally:
        torch.cuda.memory._record_memory_history(enabled=None)
        rec.remove()

    timing = None
    if train and args.timing_steps > 0:
        timing = _timing(model, inputs, loss_fn, optimizer, args.timing_steps, device)

    index = torch.device(device).index or 0
    traces = snapshot.get("device_traces", [])
    keep = [os.path.basename(args.model), "torch/nn/", "transformers/", "timm/"]
    events = []
    for e in (traces[index] if index < len(traces) else []):
        if e.get("action") not in ("alloc", "free_requested", "free_completed"):
            continue
        events.append([e["action"], int(e["addr"]), int(e["size"]), int(e.get("time_us", 0)),
                       _trim(e.get("frames"), keep)])

    payload = {
        "schema": "lifetime-v1",
        "meta": {"model_file": os.path.abspath(args.model), "batch_size": args.batch_size,
                 "mode": args.mode, "device": device, "seed": args.seed, "actions": json.loads(args.actions),
                 "train_steps": STEPS_RUN[0],
                 "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
                 "max_entries": args.max_entries},
        "peak": {"clean_bytes": int(clean_peak), "recorded_bytes": int(recorded_peak),
                 "fidelity": (recorded_peak / clean_peak) if clean_peak else 0.0},
        "baseline_bytes": baseline, "start_us": start_us, "end_us": end_us,
        "trace_truncated": len(events) >= args.max_entries,
        "train_steps": STEPS_RUN[0],
        "phases": rec.phases, "calls": rec.calls, "saved": rec.saved, "timing": timing,
        "events": events,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f)
    print(f"OK mode={args.mode} clean={clean_peak / MIB:.1f} recorded={recorded_peak / MIB:.1f} "
          f"calls={len(rec.calls)} saved={len(rec.saved)} events={len(events)} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
