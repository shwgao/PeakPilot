# User guide

How to use PeakPilot on your own model. Start with the [README](../README.md) if you have not installed
it yet, and with the [tutorial](TUTORIAL.md) to see what a search does. Run all commands from the repository's root folder. See [tiny](../examples/tiny.py), [ClimaX](../examples/climax.py) and [Enformer](../examples/enformer.py) for complete examples.

1. [Write the model file](#1-write-the-model-file)
2. [Run it](#2-run-it)
3. [Read the result](#3-read-the-result)
4. [Train with the result](#4-train-with-the-result)
5. [Options](#5-options)
6. [Mixed precision](#6-mixed-precision)
7. [Several GPUs](#7-several-gpus)
8. [Troubleshooting](#8-troubleshooting)
9. [Limits](#9-limits)

## 1. Write the model file

PeakPilot imports your Python file and runs it in multiple processes. It copies the source into
generated programs. Use trusted code, keep private files out of public run folders and use
synthetic inputs if you do not need real data.

| Function | Required | Returns |
|---|---|---|
| `get_model()` | yes | the model, an `nn.Module` |
| `get_inputs(batch_size)` | yes | `(inputs, batch_index, is_batched)` |
| `get_loss(output)` | no | a scalar loss, computed from what the model returned |
| `get_optimizer(model)` | no | the optimizer; default is Adam |

**Inputs.** `inputs` can be a tensor, or any nesting of tuples, lists and dicts. Use random data with the
real shapes and types. The current search does not use the last two values; return the positions of the
inputs that have a batch dimension, and `True`. Put the batch in dimension 0, because PeakPilot may
split it there.

**One argument.** The model is called as `model(inputs)`, with everything in one argument. If your model
takes several, wrap it:

```python
class Adapter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        images, mask = inputs
        return self.model(images, mask=mask)
```

**Loss.** Use your real loss, either inside the model or in `get_loss`. Without one, PeakPilot uses the
sum of the mean squares of differentiable floating outputs. If your forward already returns
a scalar objective, define `def get_loss(output): return output` to avoid squaring it.
The default objective can have a different memory footprint from your own training loop.

**Optimizer.** Use the one you train with. Its state counts toward the peak.

### Example with a Hugging Face model

Install `transformers` separately if using this adapter. It builds a model from its configuration.

```python
import torch
from transformers import AutoModelForCausalLM, GPT2Config

class Adapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = AutoModelForCausalLM.from_config(GPT2Config())

    def forward(self, batch):
        return self.model(**batch, use_cache=False).loss

def get_model():
    return Adapter()

def get_inputs(batch_size):
    ids = torch.randint(0, 50257, (batch_size, 1024))
    return {"input_ids": ids, "labels": ids}, [0, 1], True

def get_loss(output):
    return output
```

### Optional settings

Two constants in the model file change how PeakPilot treats it. Most models need neither.

- **`CHECK_STEPS = 25`** compares 25 training steps in the full check instead of 100. Use it when two
  runs of your original model already drift apart. `examples/enformer.py` has one.
- **`KERNELS = [...]`** lists kernel replacements you have measured yourself. PeakPilot does not look for
  them. `examples/climax.py` has one, for an `nn.MultiheadAttention` module.

### Rules that avoid surprises

- **Imports.** Modules next to your file are found while PeakPilot runs. Put other folders on
  `PYTHONPATH`. PeakPilot copies your file into its result folder, so relative imports (`from . import`)
  and paths built from `__file__` break.
- **File name.** Do not use the name of an installed package. `timm.py` would hide `timm`.
- **Repeatable.** With the same random seed, the file must build the same weights and inputs.
- **Pretrained weights.** Load them inside `get_model()`. The rewrites are applied afterwards.

## 2. Run it

```bash
python -m peaktriage optimize MODEL_FILE --batch-size N [options]
```

| Goal | Options |
|---|---|
| The lowest peak it can reach | none |
| Fit a memory limit | `--budget-mib 20000` |
| Fit a share of the original peak | `--budget-pct 60` |

With a budget, PeakPilot chooses the fastest validated program it found that fits.
If no validated candidate meets the budget, it marks the result over budget.
Without a budget it looks for the lowest peak. The search is limited by its trial
and check counts.

Leave room below your GPU's capacity. The peak is what PyTorch allocates; the CUDA context and
fragmentation come on top.

The command profiles the original, measures gradient tolerances and rewrite costs on
your GPU, then searches. If a tolerance or cost measurement is unavailable, the CLI
points to a log and continues with the available information. The tolerance measurement
can compare gradients from different PyTorch backends. Detailed per-parameter floors
are saved in `tolerance.json`.

**The original model must run once on your GPU.** If it does not fit, optimize at a smaller batch size,
then measure the result at the size you want:

```bash
python -m peaktriage measure PROGRAM.py --batch-size 16
```

**Results** go into `runs/`, in a folder named after the model file. The first three steps are shared by
every search on that model; each set of options then has its own folder:

```
runs/my_model/
  s0_original/        profile of the original
  tolerance.json      gradient tolerance
  cost.json           cost of each rewrite
  budget-mib-20000/   one search
  lowest/             a search without options
```

**Stopping and resuming.** Repeat the same command to restart the search with reusable
completed steps. Each step checks its input, configuration and output fingerprints.
Do not run concurrent searches in the same results folder. `--no-cache` forces a new
measurement and recomputes validation references, including when imported helpers,
datasets or external weights have changed. Their contents are outside the model file
fingerprint. Use a fresh `--name` as well if you want to retain an older run.

The setup record includes the model path and contents, batch size, GPU, seed, timing
steps, training and validation precision, library code and runtime versions. Use another
`--name` when they change. Reference tensors can be large and are stored separately in
`$XDG_CACHE_HOME/peaktriage/contract` (by default `~/.cache/peaktriage/contract`).
Set `PEAKTRIAGE_CONTRACT_CACHE` to a private writable directory or to `off`. Changing
`--name` alone does not clear references. Only reuse caches created by trusted runs.

To choose a GPU, set `CUDA_VISIBLE_DEVICES=1` before the command. Keep other jobs off that GPU, or the
timings will be wrong.

## 3. Read the result

The command ends with a summary. To see it again:

```bash
python -m peaktriage show runs/my_model/budget-mib-20000
python -m peaktriage show runs/my_model/lowest --all        # every program it accepted on the way
```

**To see what happened and why**, open `report.html` in the same folder with a browser. It shows every step
of the search, what fills the memory during a training step, and the execution tree. The
[tutorial](TUTORIAL.md) explains how to read it. To write it again, also on a computer without a GPU:

```bash
python -m peaktriage report runs/my_model/budget-mib-20000
```

| Line | Meaning |
|---|---|
| `returned` | peak memory and step time of the returned program |
| `budget … NOT met` | nothing that passed the check fits. You get the lowest-peak program that passed |
| `full check` | `passed` for a validated rewrite or `not needed` for an unchanged model |
| `stopped` | why a search without a budget ended |
| `program` | the file to use, followed by the rewrites in it |

`--all` also lists intermediate programs for a search without a budget. Some may have
only a short check. Use a rewrite only after its full check passes. When a final check
fails, the search can test other candidates. If no usable result remains, `optimize`
exits with a nonzero status. A validated program can still exceed a requested budget.
In automation inspect `final.meets_budget` in `flow.json` when using a budget.

Reasons for stopping:

| Reason | Meaning |
|---|---|
| `no_candidate_saves_eps`, `floor_reached` | nothing left to gain |
| `max_trials`, `max_minutes` | a limit was reached; raise it to continue looking |
| `consecutive_rejections` | several attempts in a row failed or did not help |

The rewrites:

| Name | What it does |
|---|---|
| `checkpoint` | drops a module's activations and recomputes them in the backward pass |
| `sac` | recomputes only the cheap operations and keeps the expensive results |
| `chunked:N` | runs a module on N slices of the batch, one at a time |
| `output_act_norm`, `mask_act`, `index_pool` | keep a smaller tensor for the backward pass of normalization, activation and pooling |
| `conv_cap` | limits the scratch memory of supported FP32 convolutions with a compiled extension |

**Optional convolution support.** To try `conv_cap`, install `python -m pip install '.[conv]'`
for Ninja. You also need a C++17 compiler, CUDA Toolkit headers matching PyTorch,
and the cuDNN 9 headers and `libcudnn.so.9` from the Linux CUDA wheel dependencies.
If needed, set `PEAKTRIAGE_CUDA_INCLUDE` to the toolkit include directory containing
`crt/host_defines.h`. Building happens on first use. Without these prerequisites,
a candidate needing the extension can fail. Use `--pool checkpoint_based` to restrict
the search to checkpointing and chunking.

Other files in the folder: `report.html` (the page described above), `flow.json` (every decision and measurement), `programs/` (all generated
programs) and one `.log` next to each step's output.

## 4. Train with the result

The returned file is your model file with a short block at the end that applies the rewrites. Install the
package in your training environment or keep this repository on `PYTHONPATH`:

```bash
export PYTHONPATH=/path/to/PeakPilot:$PYTHONPATH
```

```python
from peaktriage.api import load_model, plain_state_dict, load_plain_state_dict

model = load_model("runs/my_model/lowest/programs/r5_trial7.py").cuda().train()
```

Train with your own data, loss and optimizer. For inference use `model.eval()` together
with `torch.no_grad()`. Calling `eval()` by itself leaves autograd enabled, so a backward
pass may still recompute activations. The example training script uses the optimizer
from the model file, or Adam by default. Its saved checkpoint contains model state only.

**Checkpoints.** Wrapped modules add a segment to parameter names, so use the helpers:

```python
torch.save(plain_state_dict(model), "ckpt.pt")           # original names
load_plain_state_dict(model, torch.load("ckpt.pt", weights_only=True))      # from the original model or a rewritten one
```

**Submodules.** `model.blocks[3]` may now be a wrapper. The module you wrote is at
`model.blocks[3]._checkpoint_wrapped_module`.

**Check a program yourself**, for example after editing it:

```bash
python -m peaktriage check my_model.py PROGRAM.py --batch-size 8 --steps 20
```

| Level | Compares |
|---|---|
| L0 | the candidate produces a finite loss and runs backward |
| L1 | outputs |
| L2 | gradients of every parameter |
| L3 | floating buffers within tolerance, integer and boolean buffers exactly, and random states |
| L4 | loss and parameters over several training steps |

`highest_passed=L4` means the seeded comparison reached L4. The optional L5 metric
requires `get_eval_batch` and `get_metric`. Read the level results and exit status.
`check` exits with status 1 on a failed comparison. The default check runs 20 steps.
Use `--seed` and `--steps` to match a search. The standalone check does not load a
search's measured tolerance floors by default, so it can be stricter. Add
`--device cpu` for a small CPU check or `--no-cache` for fresh references. The seeded
comparison does not measure accuracy on real data.

## 5. Options

Add these to `python -m peaktriage optimize`.

| Option | Use |
|---|---|
| `--max-trials N` | how many programs to try (16 without a budget, 8 with one) |
| `--pool checkpoint_based` | use only checkpointing, selective checkpointing and chunking |
| `--chunks 2 4` | which chunk counts to try (default 2 3 4 8) |
| `--check-steps N` | training steps in the full check (100 unless the model sets `CHECK_STEPS`) |
| `--no-cache` | repeat measurements and reference checks |
| `--seed N` | initialize Python, NumPy and PyTorch random generators (default 2701) |
| `--measure-steps N` | timed steps per program (default 10) |
| `--name NAME`, `--out FOLDER` | where the results go (default `runs/` and the model file's name) |

Only without a budget:

| Option | Use |
|---|---|
| `--max-slowdown 0.15` | reject programs more than 15% slower than the original |
| `--max-minutes N` | time limit for the search (default 120) |
| `--eps-mib N` | the smallest saving worth a step (default 64) |

Only with a budget: `--stages N` sets how many steps lead down to it (default 4).

All options: `python -m peaktriage.flow descend --help`, or `run --help` with a budget.

## 6. Mixed precision

By default PeakPilot runs your model in FP32, with TF32 turned off. If you train with autocast, put it
inside the model file so the profile matches your training, and let the environment switch it:

```python
import contextlib, os

def forward(self, inputs):
    amp = os.environ.get("PT_AMP") == "bf16"
    with torch.autocast("cuda", dtype=torch.bfloat16) if amp else contextlib.nullcontext():
        ...
```

```bash
PT_AMP=bf16 PT_AMP_VALIDATE=off python -m peaktriage optimize my_model.py --batch-size 8 --name my_model_bf16
```

Memory and time are then measured in BF16, while the checks run in FP32, where their tolerances apply.
This only checks the FP32 path. Run `PT_AMP=bf16 python -m peaktriage check ...`
on the actual training path as well and verify your own accuracy metrics. Set
`PT_AMP=bf16` again when you train. The example files do not enable autocast automatically.

## 7. Several GPUs

PeakPilot plans on one GPU. Use the batch size of one GPU, load the returned model, then wrap it:

```python
model = FSDP(load_model(PROGRAM).cuda())
```

This is the integration order used in earlier FSDP experiments. Multi-GPU training with
FSDP or DDP is outside the single-GPU validation of this release. Planning requires
the original model to fit on one GPU.

## 8. Troubleshooting

| Problem | What to do |
|---|---|
| `the original model did not run` | Read the logs in `runs/NAME/s0_original/`. Usually an import error, a wrong `forward` signature, or out of memory |
| `forward() missing … argument` | The model gets one argument. Use the adapter in section 1 |
| `ModuleNotFoundError` for your own code | Install it, or add its folder to `PYTHONPATH` |
| `model output contains no differentiable tensor` | Add `get_loss` |
| The original runs out of memory | Use a smaller batch size, as in section 2 |
| `budget … NOT met` | The search depends on measured timings, so a tight budget can be missed. Search without a budget, list the programs with `show --all`, and check the one you choose with the command in section 4 |
| Every attempt fails the check | Compare the original with itself using the command in section 4. If that fails, the model is not repeatable: look for unseeded randomness or state kept between steps |
| The peak barely moves | Parameters, gradients and optimizer state may dominate. PeakPilot reduces what the forward and backward passes hold |
| `was measured with a different …` | The model file, batch size or GPU changed. Use `--name`, or remove the old folder |
| `Missing key(s)` when loading a checkpoint | Use `load_plain_state_dict` |

## 9. Limits

- Single-GPU planning on CUDA. CPU works only for the tests and small checks.
- Module-level rewrites need submodules. A model written as one large `forward` offers little to work on.
- PeakPilot does not search for kernel replacements; it applies the ones listed in `KERNELS`.
- The program was checked at the input shapes you gave. Check again if you train at other shapes.
