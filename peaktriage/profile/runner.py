"""Profiled execution, run as a subprocess so each measurement gets a clean CUDA context.

    python -m peaktriage.profile.runner --model examples/climax.py \
        --batch-size 8 --phase train --device cuda:0 --out tree.json

Each run performs three steps on the same process:

  1. warmup      -- materialises optimizer state and lets cuDNN autotune, so the
                    two measured steps below see the same allocator state
  2. clean step  -- no hooks, no peak-counter resets: the *true* peak the user pays
  2b. steady steps -- a few more plain steps with the allocator warm, the median
                    of which is the step time a candidate is charged. One step
                    taken right after empty_cache() pays cudaMalloc for its whole
                    footprint, which is a cost proportional to the peak we are
                    trying to lower, so a single clean step flatters exactly the
                    candidates that reduce memory.
  3. profiled step -- boundary hooks on: the tree, plus a witness-derived peak

Reporting both peaks makes attribution fidelity measurable instead of assumed.
If the witness-derived peak does not match the clean peak, the tree is failing to
cover some part of the step, and we would rather print that than hide it.
"""

import argparse
import json
import os
import sys
import time

import torch

_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from peaktriage.contract import (  # noqa: E402
    build_model, call_model, load_model_module, resolve_loss, resolve_optimizer, to_device,
)
from peaktriage.profile.hooks import BoundaryRecorder, propagate_subtree_peak  # noqa: E402
from peaktriage.contract import seed_everything  # noqa: E402
from peaktriage.verify.check import pin_precision  # noqa: E402

MB = 1024.0 ** 2


def _grad_mb(model) -> float:
    return sum(p.grad.numel() * p.grad.element_size()
               for p in model.parameters() if p.grad is not None) / MB


def _step(model, inputs, loss_fn, optimizer, train: bool, recorder=None, probe=None):
    """One iteration.  Phase boundaries are recorded when a recorder is given."""
    def _phase(name):
        return recorder.phase(name) if recorder is not None else _null()

    if not train:
        with torch.no_grad():
            with _phase("forward"):
                return call_model(model, inputs)

    with _phase("forward"):
        output = call_model(model, inputs)
    with _phase("loss"):
        loss = loss_fn(output)
    with _phase("backward"):
        loss.backward()
    if probe is not None:
        # while gradients are still alive -- zero_grad below frees them
        probe["grad_mb"] = _grad_mb(model)
    if optimizer is not None:
        with _phase("optimizer"):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return output


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--phase", choices=["train", "infer"], default="train")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-backward-hooks", action="store_true",
                    help="skip backward attribution; required to profile in-place rewrites")
    ap.add_argument("--steady-steps", type=int, default=5,
                    help="timed steps for the steady-state step time (0 disables)")
    ap.add_argument("--steady-warm", type=int, default=2,
                    help="untimed steps before the steady-state timing")
    ap.add_argument("--warmup", type=int, default=1,
                    help="untimed steps before the clean measured step")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed Python/NumPy/torch RNGs before building the model and inputs")
    ap.add_argument("--tf32", action="store_true",
                    help="leave TF32 at the framework default instead of pinning it off")
    args = ap.parse_args()

    train = args.phase == "train"
    device = args.device
    if torch.cuda.is_available() and "cuda" in device:
        torch.cuda.set_device(device)
    if not args.tf32:
        pin_precision()
    if args.seed is not None:
        seed_everything(args.seed)

    module = load_model_module(args.model)
    model = build_model(module).to(device)
    model.train() if train else model.eval()

    inputs, batch_index, is_batched = module.get_inputs(args.batch_size)
    inputs = to_device(inputs, device)
    loss_fn = resolve_loss(module)
    optimizer = resolve_optimizer(module, model) if train else None

    # 1. warmup -----------------------------------------------------------
    for _ in range(max(1, args.warmup)):
        _step(model, inputs, loss_fn, optimizer, train)
    torch.cuda.synchronize(device) if torch.cuda.is_available() else None

    # 2. clean measured step ---------------------------------------------
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    _step(model, inputs, loss_fn, optimizer, train)
    torch.cuda.synchronize(device)
    clean_time = time.perf_counter() - t0
    true_peak = torch.cuda.max_memory_allocated(device) / MB
    reserved_peak = torch.cuda.max_memory_reserved(device) / MB
    alloc_retries = int(torch.cuda.memory_stats(device).get("num_alloc_retries", 0))

    # 2b. steady-state step time --------------------------------------------
    # No empty_cache here: the allocator keeps its segments, so these steps pay
    # for the work and not for re-acquiring the footprint.
    steady = []
    steady_peaks = []
    for i in range(args.steady_warm + max(args.steady_steps, 0)):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        t1 = time.perf_counter()
        _step(model, inputs, loss_fn, optimizer, train)
        torch.cuda.synchronize(device)
        if i >= args.steady_warm:
            steady.append(time.perf_counter() - t1)
            steady_peaks.append(torch.cuda.max_memory_allocated(device) / MB)
    steady.sort()
    steady_time = steady[len(steady) // 2] if steady else clean_time
    # The peak a candidate is charged with is the MAX over every hook-free
    # step measured, not the one step after empty_cache() (W29 §3.4).
    clean_peak_only = true_peak
    true_peak = max([true_peak] + steady_peaks)

    # 3. profiled step ----------------------------------------------------
    recorder = BoundaryRecorder(device=device,
                                backward_hooks=not args.no_backward_hooks)
    recorder.register(model)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    build_t0 = time.perf_counter()
    probe = {}
    _step(model, inputs, loss_fn, optimizer, train, recorder=recorder, probe=probe)
    torch.cuda.synchronize(device)
    profiled_time = time.perf_counter() - build_t0
    recorder.remove()

    for root in recorder.roots:
        propagate_subtree_peak(root)

    kids = [n.to_dict() for n in recorder.roots]
    root = {
        "key": {"kind": "module", "qualname": type(model).__name__, "path": "", "source": ""},
        "name": type(model).__name__,
        "module_path": "root",
        "depth": 0,
        # Real endpoints, so the root is a boundary like any other and the
        # partition invariant (sum of own_retained == root net growth) is
        # actually checkable rather than trivially 0 == 0.
        "mem_in": kids[0]["mem_in"] if kids else 0.0,
        "mem_out": kids[-1]["mem_out"] if kids else 0.0,
        "start_time": kids[0]["start_time"] if kids else 0.0,
        "end_time": kids[-1]["end_time"] if kids else 0.0,
        "order": len(kids),
        # The program's output is what its last top-level boundary returned;
        # the root is never a rewrite target anyway (is_whole_program), but a
        # boundary with no output recorded would read as fully recomputable.
        "own_output_mb": kids[-1].get("own_output_mb", -1.0) if kids else -1.0,
        "children": kids,
    }
    root["local_peak"] = max([c["local_peak"] for c in kids], default=0.0)
    root["peak_memory"] = max([c["peak_memory"] for c in kids], default=0.0)

    # Resident state that no forward boundary creates: gradients and optimizer
    # slots.  Measuring these turns what would otherwise sit in an "unexplained"
    # bucket into a named component -- on ClimaX they are 30% of the peak.
    grad_mb = recorder.peak_grad_mb          # at the peak instant
    grad_end_mb = probe.get("grad_mb", 0.0)  # full footprint, for reference
    opt_mb = 0.0
    if optimizer is not None:
        for slots in optimizer.state.values():
            for v in slots.values():
                if torch.is_tensor(v) and v.is_cuda:
                    opt_mb += v.numel() * v.element_size() / MB

    payload = {
        "meta": {
            "model_file": os.path.abspath(args.model),
            "batch_size": args.batch_size,
            "phase": args.phase,
            "device": device,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
            "seed": args.seed,
            "tf32": bool(torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32),
            "warmup_steps": max(1, args.warmup),
            "steady_steps": args.steady_steps,
        },
        "peak": {
            "true_mb": true_peak,
            "clean_step_mb": clean_peak_only,
            "steady_peaks_mb": steady_peaks,
            "reserved_mb": reserved_peak,
            "alloc_retries": alloc_retries,
            "witness_mb": recorder.global_peak,
            # how much of the true peak the boundary windows actually saw
            "attribution_fidelity": (recorder.global_peak / true_peak) if true_peak else 0.0,
            "witness_boundary": recorder.peak_witness.to_dict() if recorder.peak_witness else None,
            "witness_phase": recorder.peak_phase,
        },
        "timing": {
            "boundary_clock": "synchronized_wall",
            "clean_step_s": clean_time,
            "steady_step_s": steady_time,          # median; what a candidate is charged
            "steady_min_s": steady[0] if steady else clean_time,
            "steady_max_s": steady[-1] if steady else clean_time,
            "steady_steps": len(steady),
            "profiled_step_s": profiled_time,
            "instrumentation_overhead": (profiled_time / clean_time - 1.0) if clean_time else 0.0,
        },
        "resident_state": {
            "grad_mb": grad_mb,
            "grad_end_of_backward_mb": grad_end_mb,
            "optimizer_state_mb": opt_mb,
        },
        "coverage": recorder.coverage(),
        "backward": [r.to_dict() for r in recorder.backward],
        "phases": [r.to_dict() for r in recorder.phases],
        # forward re-runs of checkpointed regions during backward; flat, and
        # deliberately not part of the tree (see BoundaryRecorder.current_phase)
        "recompute": [r.to_dict() for r in recorder.recompute],
        "tree": root,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"OK true_peak_mb={true_peak:.1f} step_ms={steady_time * 1000:.0f} "
          f"witness_mb={recorder.global_peak:.1f} "
          f"fidelity={payload['peak']['attribution_fidelity']:.3f} "
          f"bwd_coverage={payload['coverage']['backward_coverage']:.3f} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
