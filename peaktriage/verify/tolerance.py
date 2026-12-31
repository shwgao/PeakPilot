"""How far apart two numerically valid float computations of one model's gradients already are.

    python -m peaktriage.verify.tolerance --original examples/climax.py --batch-size 51 \
        --out runs/climax/tolerance.json

The contract's L2 judges a rewrite's gradients against the reference program's own run-to-run
difference, which on a deterministic GPU program is near zero. That floor is not the floor of
"the same gradient computed a different but equally valid way". This measures that: eager
against eager with cuDNN disabled (PyTorch's own kernels) and against eager in float64, both
from the same weights, inputs and seed, reported the way the contract reports L2
(max |a - b| / max|b| per parameter, the largest over parameters).
"""

import argparse
import json
import os
from pathlib import Path

import torch

from peaktriage.contract import (
    build_model, call_model, load_model_module, map_tensors, resolve_loss, seed_everything,
)

from peaktriage.profile.measure import SEED


def grads(model, inputs, loss_fn, state, seed=SEED):
    """The gradients one backward leaves, for the parameters that got one.

    Not every parameter does. A head the loss does not reach, a frozen tensor, a buffer-like
    parameter -- and most real models have some. The contract's own L2 compares the gradients that exist, and so
    does this.
    """
    for p in model.parameters():
        p.grad = None
    model.load_state_dict(state)
    seed_everything(seed)
    loss_fn(call_model(model, inputs)).backward()
    return {n: p.grad.detach().float().clone()
            for n, p in model.named_parameters() if p.grad is not None}


def norms(a, b):
    """Per-parameter norm of the disagreement, in the shape the contract's floors already take.

    `peaktriage.verify.check._self_noise` returns exactly this for the reference against itself,
    and `_judge` applies it per tensor. A scalar cannot do that job: the at-scale relative error
    is a max over parameters and one parameter with no scale sets it for the whole model, which
    is how SAM's measured 2.0 and Enformer's self-repeat of 1.31 arise. A floor per parameter is
    what the machinery wants and what a rewrite should be judged against.
    """
    return {n: float((a[n].float() - b[n].float()).norm()) for n in b if n in a}


def compare(a, b):
    """The largest relative disagreement over the parameters both sides computed.

    Reported the way the contract reports L2: max |a - b| / max|b| per parameter, the largest over
    parameters. A parameter only one side has is not a disagreement about a number, so it is left
    out rather than counted as total.
    """
    shared = [n for n in b if n in a]
    if not shared:
        return {"max_relative": None, "worst_param": None, "median_relative": None, "params": 0}
    rows = sorted(({"param": n,
                    "relative": float((a[n] - b[n]).abs().max() / (b[n].abs().max() + 1e-30))}
                   for n in shared), key=lambda r: -r["relative"])
    return {"max_relative": rows[0]["relative"], "worst_param": rows[0]["param"],
            "median_relative": sorted(r["relative"] for r in rows)[len(rows) // 2],
            "params": len(rows)}


def envelope(model_file, batch, want_float64=False, seed=SEED):
    """How far the same gradient lands when it is computed a different, equally valid way.

    Each alternative is an arm, and each arm is attempted on its own. A model that defeats one
    still gets an envelope from the others, and the record says which ran -- the first run of
    this lost every number to a single arm's failure.

    The arms:
      eager_repeat       the same computation twice. Not an alternative: this is the floor the
                         contract currently judges against, measured so the two can be compared.
      eager_no_cudnn     PyTorch's own kernels instead of cuDNN's. Moves convolutions; on a
                         model with few, it will say so by coming out near zero.
      eager_deterministic  deterministic algorithms, which replace the reductions whose order is
                         otherwise unspecified. Costs nothing and reaches past convolutions.
      eager_float64      the same arithmetic at double precision. The most convincing arm and
                         the one that cannot run here: these models peak near 40 GiB in float32,
                         so float64 needs the card twice over. Off unless asked for.
    """
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    seed_everything(seed)
    module = load_model_module(model_file)
    model = build_model(module).cuda().train()
    loss_fn = resolve_loss(module)
    seed_everything(seed)
    from peaktriage.verify.check import _draw_inputs
    inputs = _draw_inputs(module, batch, "cuda:0", seed=seed)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    g1 = grads(model, inputs, loss_fn, state, seed)

    out = {"model": model_file, "batch_size": batch, "seed": seed,
           "params_with_grad": len(g1), "params_total": sum(1 for _ in model.parameters())}

    floors = {}

    def arm(name, run, contributes=True):
        try:
            torch.cuda.empty_cache()
            g = run()
            out[name] = compare(g, g1)
            if contributes:
                for k, v in norms(g, g1).items():
                    floors[k] = max(floors.get(k, 0.0), v)
        except Exception as exc:
            out[name] = {"error": f"{type(exc).__name__}: {exc}"[:220], "max_relative": None}

    # the repeat is reported for comparison and does NOT widen the floor: the contract
    # already measures that one itself, when a level fails
    arm("eager_repeat", lambda: grads(model, inputs, loss_fn, state, seed), contributes=False)

    def no_cudnn():
        torch.backends.cudnn.enabled = False
        try:
            return grads(model, inputs, loss_fn, state, seed)
        finally:
            torch.backends.cudnn.enabled = True
    arm("eager_no_cudnn", no_cudnn)

    def deterministic():
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            return grads(model, inputs, loss_fn, state, seed)
        finally:
            torch.use_deterministic_algorithms(False)
    arm("eager_deterministic", deterministic)

    if want_float64:
        def f64():
            model.double()
            try:
                state64 = {k: (v.double() if v.is_floating_point() else v) for k, v in state.items()}
                # `map_tensors` touches only tensors; ClimaX's inputs carry the variable NAMES
                # beside the fields, and a plain tree_map calls is_floating_point() on a string
                i64 = map_tensors(inputs,
                                  lambda t: t.double() if t.is_floating_point() else t)
                return grads(model, i64, loss_fn, state64, seed)
            finally:
                model.float()
        arm("eager_float64", f64)

    # The envelope is the widest valid disagreement observed. `eager_repeat` is excluded: it is
    # the same computation, and using it would reproduce the floor this measurement exists to
    # replace.
    arms = [k for k in ("eager_no_cudnn", "eager_deterministic", "eager_float64") if k in out]
    wide = [(out[k]["max_relative"], k) for k in arms if out[k].get("max_relative") is not None]
    out["envelope"] = max(wide)[0] if wide else None
    out["envelope_from"] = max(wide)[1] if wide else None
    out["arms_ran"] = [k for k in arms if out[k].get("max_relative") is not None]
    out["floors"] = floors
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--original", required=True, help="the model file")
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--out", required=True,
                    help="per-parameter tolerances; the full report goes beside it as *-report.json")
    ap.add_argument("--float64", action="store_true",
                    help="also run the double-precision arm; needs about twice the memory")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    r = envelope(args.original, args.batch_size, want_float64=args.float64, seed=args.seed)
    floors = r.pop("floors")
    out.with_name(out.stem + "-report.json").write_text(json.dumps(r, indent=1) + "\n")
    out.write_text(json.dumps(floors, indent=1) + "\n")
    print(f"tolerance measured for {len(floors)} parameters from {', '.join(r['arms_ran']) or 'nothing'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
