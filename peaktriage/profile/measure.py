"""Peak memory and step time of a program, measured in a fresh process without any hooks.

    python -m peaktriage.profile.measure --program examples/climax.py --batch-size 51 --out measure.json
"""

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Optional

SEED = 2701     # the default for weights, inputs and training randomness


def measure_program(program: str, batch_size: int, out: Optional[Path], warmup: int, steps: int,
                    seed: int = SEED):
    import torch
    from peaktriage.contract import build_model, call_model, load_model_module, resolve_loss, \
        resolve_optimizer, to_device
    from peaktriage.contract import seed_everything
    from peaktriage.verify.check import pin_precision

    torch.cuda.set_device("cuda:0")
    pin_precision()
    seed_everything(seed)
    module = load_model_module(program)
    net = build_model(module).cuda().train()
    inputs = to_device(module.get_inputs(batch_size)[0], "cuda:0")
    loss_fn, opt = resolve_loss(module), resolve_optimizer(module, net)

    ran = [0]

    def step():
        loss_fn(call_model(net, inputs)).backward()
        if opt is not None:
            opt.step()
            opt.zero_grad(set_to_none=True)
        ran[0] += 1

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    peaks, times, reserved, starts, peak_b = [], [], [], [], []
    for _ in range(steps):
        torch.cuda.reset_peak_memory_stats()
        starts.append(torch.cuda.memory_allocated() / 1024 ** 2)
        t0 = time.perf_counter()
        step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
        peak_b.append(int(torch.cuda.max_memory_allocated()))
        peaks.append(peak_b[-1] / 1024 ** 2)
        reserved.append(torch.cuda.max_memory_reserved() / 1024 ** 2)
    result = {"program": program, "batch_size": batch_size, "seed": seed,
              "train_steps": ran[0], "peaks_mib": peaks,
              "peak_mib": max(peaks), "peak_bytes": max(peak_b),
              "reserved_mib": max(reserved),
              "start_mib": max(starts),
              "above_start_mib": max(p - s for p, s in zip(peaks, starts)),
              "step_ms": statistics.median(times), "step_ms_all": times,
              "step_ms_policy": "median of the measured steps",
              "gpu": torch.cuda.get_device_name()}
    if out is not None:
        out.write_text(json.dumps(result, indent=1) + "\n")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--program", required=True)
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    r = measure_program(a.program, a.batch_size, Path(a.out), a.warmup, a.steps, a.seed)
    print(f"peak {r['peak_mib']:.1f} MiB   {r['step_ms']:.1f} ms/step   {r['gpu']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
