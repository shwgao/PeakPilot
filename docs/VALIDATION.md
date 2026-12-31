# Validation of PeakPilot 0.1.0

The following results are single runs on synthetic data, using the example source in this release.
Download the HTML files and open them locally to inspect the measurements, search decisions
and selected programs. Each report includes its data and works offline.

## Full example runs

Linux x86-64, one NVIDIA H200, driver 620.70.10, Python 3.10.14, PyTorch 2.5.1+cu124,
cuDNN 9.1.0, NumPy 2.2.6, timm 1.0.26, torchvision 0.20.1+cu124 and einops 0.8.2.
Both runs used FP32 with TF32 disabled and seed 2701.

```bash
python -m peaktriage optimize examples/climax.py --batch-size 51 --budget-pct 60
python -m peaktriage optimize examples/enformer.py --batch-size 3
```

| Model and report | Peak allocated, MiB | Median step, ms | L4 comparison |
|---|---:|---:|---|
| [ClimaX](reports/climax-h200.html) | 40,695.2 → 23,562.4 | 850.6 → 963.5 | Passed, 100 steps |
| [Enformer](reports/enformer-h200.html) | 41,564.2 → 16,158.9 | 984.8 → 1,093.7 | Passed, 25 steps |

Peak memory is the largest allocation reported by PyTorch over ten measured training steps
after three warm-up steps. The metric excludes memory held by the CUDA context and unused
allocator reserves. Individual timings influence the search. A run on the same hardware may
choose a different program.

- **ClimaX** used a fixed latitude grid and computed the weighted MSE once. The search
  returned `p4_stage3.py`, using 57.9% of the original peak against a 60% budget.
  The two final losses both rounded to 1.00089.
- **Enformer** trained the human prediction head with a Poisson loss. The search evaluated
  14 trials, revisited a lower peak from an earlier trial, then validated the cleaned program
  `c0_cleanup.py`. It used 38.9% of the original peak. The original and rewritten losses
  ended at 0.849577 and 0.849588.

Both programs passed L0–L4. The checker compared 209 parameter gradients for ClimaX
and 243 for Enformer. It also compared Enformer's 42 registered buffers. For Enformer,
the gradient and parameter comparisons used measured variation between repeated original
runs. Gradient comparisons can also use the per-parameter tolerance measurements.
The L4 loss trajectory must independently meet the fixed tolerances. See the
[checker](../peaktriage/verify/check.py) and [tolerances](../peaktriage/verify/contract.py).

Neither model supplies a real-data L5 evaluation. These checks do not establish forecasting
or gene expression accuracy. The results cover single-GPU training, with no distributed
or mixed-precision performance claim.

## Checks for contributors

The Linux/CUDA test suite passed 141 tests on a Tesla V100-SXM3-32GB with driver 580.196.11,
including the optional compiled cuDNN extension. With CUDA disabled, 137 passed and four
GPU-specific tests were skipped. See [Contributing](../CONTRIBUTING.md) for commands.

[The small V100 run](reports/tiny-v100.html) used batch size 8, two trials and a three-step
check. The peak fell from 297.5 to 153.4 MiB. The returned program was checked separately,
trained for two steps and saved. Both the original and the rewritten model loaded the same
checkpoint. The short run exercises the workflow without requiring a large accelerator.

## Identifying the run

The implementation fingerprint recorded for these searches was
`b355d8a63805c258ebec353c7d94fb788ec3977552939e15d520cecc1362de42`.
It covers the Python and C++ sources under `peaktriage/`. Each run also records its
model file hash, batch size, environment and seed in `runs/NAME/setup.json`.
The archived [tutorial](TUTORIAL.md) uses earlier workloads and different hardware.
