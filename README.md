# PeakPilot

PeakPilot profiles a PyTorch training step and looks for ways to lower peak GPU memory.
It tries changes such as activation checkpointing and batch chunking, measures their
memory and step time, then compares the chosen program with your original model.
A search can return the original unchanged, miss a budget, or reject every rewrite.

**Start here** · [User guide](docs/USER_GUIDE.md) · [Illustrated tutorial](docs/TUTORIAL.md) ·
[Validation results](docs/VALIDATION.md) · [Contributing](CONTRIBUTING.md)

![A previous ClimaX run showing allocated memory before and after optimization](docs/images/memory-step-4.png)

## Install from source

For optimization use Linux, an NVIDIA GPU, and a driver compatible with CUDA 12.4.
The reference setup uses Python 3.10 and PyTorch 2.5.1. The original training step
must fit on the GPU. Run the examples from the root of the checkout or unpacked
source distribution. The wheel contains the library, CLI and report resources.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check
```

The Python package and CLI retain the name `peaktriage`. The optional convolution
workspace cap also needs a [CUDA development environment](docs/USER_GUIDE.md#3-read-the-result).
For CPU-only development, see [Contributing](CONTRIBUTING.md).

## Try a small model

[The small example](examples/tiny.py) uses synthetic data and requires only PyTorch
and the library. Model files and generated programs execute Python code. Use files
you trust and keep generated folders private if your model is private.

**On CPU**, check the original against itself and train two steps.

```bash
python -m peaktriage check examples/tiny.py examples/tiny.py --batch-size 1 --steps 2 --device cpu
python -m examples.train examples/tiny.py --batch-size 1 --steps 2 --device cpu --save tiny.pt
```

**On CUDA**, try a short search, inspect its report and list the programs it tried.

```bash
python -m peaktriage optimize examples/tiny.py --batch-size 8 --max-trials 2 --check-steps 3
python -m peaktriage show runs/tiny/max-trials-2-final-contract-steps-3 --all
```

Open `report.html` in the result folder or download the [small example report](docs/reports/tiny-v100.html). Three steps exercise the workflow.
For a training decision, rerun without `--check-steps 3` and verify on representative
batches. Read the **full check** line before using a rewritten program. A failed check
returns a nonzero status. If a budget is missed, the CLI says `NOT met` and can still
return a valid program. An unchanged result has no rewrite to check.

## Larger synthetic workloads

| Workload | Command |
|---|---|
| [ClimaX](examples/climax.py) · latitude-weighted MSE over five fields | `python -m peaktriage optimize examples/climax.py --batch-size 51 --budget-pct 60` |
| [Enformer](examples/enformer.py) · Poisson loss on the human prediction head | `python -m peaktriage optimize examples/enformer.py --batch-size 3` |

These settings target a large GPU. Use smaller batches if necessary. `--budget-pct 60`
asks for the fastest validated program within 60% of the original peak. Use
`--budget-mib 24000` for a fixed limit. Omit the budget to search for a low peak.
The search samples candidates and can give different results across devices and runs.

On one NVIDIA H200 we measured the following results using the commands above.

| Model and offline report | Peak memory, MiB | Step time, ms | Full check |
|---|---:|---:|---|
| [ClimaX](docs/reports/climax-h200.html) | 40,695.2 → 23,562.4 | 850.6 → 963.5 | Passed, 100 steps |
| [Enformer](docs/reports/enformer-h200.html) | 41,564.2 → 16,158.9 | 984.8 → 1,093.7 | Passed, 25 steps |

Read the [validation notes](docs/VALIDATION.md) for hardware, settings and tolerances.
The [tutorial](docs/TUTORIAL.md) and [archived report](docs/example-report.html) show
earlier H100 runs with a squared scalar loss for ClimaX and a trunk-only Enformer.

## Use your own model

Define `get_model()` and `get_inputs(batch_size)` in one file. Pass the entire input
container to `forward(self, inputs)` as one argument. The example below expects
`MyModel` to return a scalar training loss.

```python
import torch
from my_package import MyModel

def get_model():
    return MyModel()

def get_inputs(batch_size):
    images = torch.randn(batch_size, 3, 384, 384)
    labels = torch.randint(0, 1000, (batch_size,))
    return (images, labels), [0, 1], True

def get_loss(output):
    return output
```

```bash
python -m peaktriage optimize my_model.py --batch-size 8 --budget-mib 20000
```

Use the path on the `program` line in your training loop. To exercise it on synthetic
inputs, use [examples/train.py](examples/train.py), which respects `get_optimizer`
and `get_loss`.

```python
import torch
from peaktriage.api import load_model, plain_state_dict

model = load_model("path/to/returned_program.py").cuda().train()
# Train with your data, optimizer and loss.
torch.save(plain_state_dict(model), "checkpoint.pt")
```

The [guide](docs/USER_GUIDE.md) covers cache controls, mixed precision, checkpoint
loading and the validation levels. Checks compare seeded runs at the chosen shapes.
They cannot establish task accuracy or equivalence on every input. This release
contains the optimizer and examples. It does not include a full paper reproduction suite.

## License and citation

See [LICENSE](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md) and
[CITATION.cff](CITATION.cff).
