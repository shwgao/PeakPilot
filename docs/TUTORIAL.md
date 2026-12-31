# Tutorial: watch PeakPilot lower a peak

> **Archived H100 examples.** The report and images use earlier workloads. ClimaX squared
> its scalar loss and Enformer measured the trunk. The current files train with a fixed
> latitude grid and a human prediction head, respectively. The diagrams explain the
> search, and the numbers apply only to the runs shown. See [validation results](VALIDATION.md) for the current examples.

This tutorial follows one real run on [ClimaX](../examples/climax.py), from the first measurement to the
returned program. You will see where the peak comes from, which module causes it, and what each rewrite
changes.

**You do not need a GPU to follow it.** Download [`example-report.html`](example-report.html) and open it
in a browser. It is the report of this run, and every picture below comes from it.

To make your own, run the search. It writes `report.html` into the result folder when it ends:

```bash
python -m peaktriage optimize examples/climax.py --batch-size 51 --budget-pct 60
```

You can also write it again later, on any computer that has the result folder:

```bash
python -m peaktriage report runs/climax/budget-pct-60
```

## 1. Find the peak

Training needs the most memory at one moment. That moment decides whether the model fits on your GPU.

![Memory of the original model and of step 3](images/memory-step-3.png)

Look at the left curve, the original model. The colors show what is in memory:

- **Blue** is kept for the backward pass. It grows during the forward pass and shrinks during the
  backward pass.
- **Orange** is temporary: needed for a moment, then freed.
- **Gray** is there all the time: weights, optimizer state and inputs.

The peak of 40,695 MiB is a narrow orange spike early in the forward pass. Point at it and the report names
the module that is running: `var_agg`. The gray bands show when `var_agg` runs, first forward, then
backward.

So saving memory in the other modules alone would not help much. The spike has to go down.

## 2. Find the module in the execution tree

The execution tree lists the modules in the order they run, with the memory of each.

![Execution tree of step 4](images/tree.png)

| Column | Meaning |
|---|---|
| Kept for the backward pass | what the module leaves in memory after it has run |
| Held at the peak | how much of that is still there when the peak is reached |
| Temporary | what it needs only while it runs forward |
| Forward, ms | how long it runs in the original model |

In the original, `var_agg` keeps 14,969 MiB. All eight transformer blocks together keep 13,072 MiB. It
also needs 9,507 MiB of temporary memory. One module causes most of the problem.

The labels next to a module are the rewrites applied to it. Click a row to mark it on the curves, or click a
curve to find the module in the tree. Similar modules in a row, such as the 48 `token_embeds`, are folded
into one line; click it to open them.

## 3. Follow the search

![Peak and step time of each step](images/search.png)

Use **Previous** and **Next** in the report to go through the steps. This run took four:

| Step | What PeakPilot did | Peak | Why the peak moved |
|---|---|---|---|
| 0 | Measured the original | 40,695 MiB | The spike in `var_agg` |
| 1 | Applied rewrites that cost almost no time | 38,063 MiB | `split_projection` removes the temporary spike in `var_agg`, which keeps more instead. The peak is now at the end of the forward pass |
| 2 | `sac` on the eight blocks | 36,186 MiB | The blocks keep less, so `var_agg` is the highest point again |
| 3 | `checkpoint` on `var_agg`, instead of step 2 | 31,558 MiB | `var_agg` keeps nothing, but is computed again in the backward pass, and the peak is now there |
| 4 | `chunked:2` on `var_agg`, instead of `checkpoint` | 23,562 MiB | `var_agg` runs on half of the batch at a time, so it needs half of the temporary memory |

Step 3 shows why the order matters. In the picture in section 1, compare the two curves: the blue area is
much smaller, but a new spike stands in the backward pass. `checkpoint` saves what is *kept*. It cannot
lower what a module needs *while it runs*. Chunking can:

![Memory of the original model and of step 4](images/memory-step-4.png)

There are now two smaller spikes for each pass, one per half of the batch. The peak is under the budget
of 24,417 MiB, so the search stops.

The short lines next to the dots are the peaks PeakPilot predicted before it ran each program. It uses the
prediction to choose what to try, and the measurement to decide.

A hollow dot is a program that was not accepted. This run has none. Without a budget the search goes on
until it finds nothing better, and usually has several.

## 4. Decide whether to use the result

| | Original | Returned |
|---|---|---|
| Peak memory | 40,695 MiB | 23,562 MiB (57.9%) |
| Step time | 896 ms | 1,005 ms (89.1% of the speed) |
| Full check | | passed, 100 training steps |

The full check trains the original and the returned program side by side and compares them. Use a program
only if it passed. The [user guide](USER_GUIDE.md#4-train-with-the-result) shows how to train with it.

## 5. Compare with a different model

[Enformer](../examples/enformer.py) has no spike. Its peak is the blue area itself:

![Memory of Enformer, original and returned](images/memory-enformer.png)

Here `checkpoint` on many modules is enough, and nothing has to be chunked. The peak falls from 41,456 to
15,987 MiB. To try the current example on your GPU, run

```bash
python -m peaktriage optimize examples/enformer.py --batch-size 3
```

When you open the report of your own model, start with the same question: is the peak a spike or a
plateau?

- **A narrow orange spike** belongs to one module. Look for `chunked:N` or a kernel replacement there.
- **A broad blue area** is spread over many modules. Look for `checkpoint` and `sac`.
- **A high gray base** is weights and optimizer state. PeakPilot does not reduce these.
