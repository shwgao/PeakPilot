"""Measure what a rewrite costs in step time, per (family, strategy), in one process.

    python -m peaktriage.plan.measure_cost --original examples/enformer.py --batch-size 3 \
        --profile runs/enformer/s0_original --out runs/enformer/cost.json

Why measure at all
------------------
The planner charges a rewrite `COST_SCALE[kind] * forward_ms`, and five of its seven kinds have
never been fitted to anything.  Against the descent's own record the guess is not close:

    CosmoFlow  chunked:4               predicted +288.1 ms   measured  -9.6 ms
    ClimaX     chunked:2               predicted +228.9 ms   measured  +6.7 ms
    SimMIM     chunked:2 x4            predicted +127.0 ms   measured +16.2 ms
    Enformer   checkpoint_depth3:43    predicted +144.1 ms   measured +35.2 ms
    ClimaX     sac:conv                predicted   +1.0 ms   measured +17.5 ms

and a calibration fitted retrospectively over 88 stages shows why no
constant can fix it: per model the same scale runs from -0.40 on CosmoFlow to 1.29 on VGG-16,
and `chunked` leaves a 27 ms mean residual with a 165 ms worst case.  The variance is between
models and between scopes within a model, not around a global mean.

Why it is affordable
--------------------
Two facts, both measured.

*Step time is additive over disjoint scopes.*  In the recorded descents the per-action increment
stayed flat as the plan grew: SAM's eighth through fifteenth same-family checkpoints added
8.3, 7.3, 6.6, 6.1, 5.5, 6.7, 8.8, 8.3 ms with seven already in place.  So one program can carry
several rewrites at once and the measurement still speaks about each of them.

*A family is one computation.*  So the unknown is not one number per candidate action but one per
(family, strategy) cell -- Enformer's 350 scopes become 16 actionable families -- and a cell is
applied to every member at once, which is also the only way some of these effects clear the noise
floor at all.  The original programs' ten-step spreads are 0.4% on Enformer but 1.6% on CosmoFlow,
where a single `index_pool` moves 5-17 ms against 110 ms of jitter; applying the family together
multiplies the signal by the member count against the same jitter.

What this does NOT claim: multiplexing does not make the number of runs smaller than the number
of unknowns.  Families make the number of unknowns small; grouping buys signal-to-noise and
amortizes the process, the CUDA context, the inputs and the warm-up across the whole design.

The fit
-------
With `s_c` the summed profiled forward time of the members a cell touches, row `i` of the design
gives

    dt_i  =  sum_c  A[i,c] * x_c  +  e,       A[i,c] = s_c if cell c is in row i else 0

and `x_c` is the unitless scale to charge that cell -- exactly what `COST_SCALE` is, but per
family and measured.  Least squares, not non-negative least squares: a negative scale is a real
answer here.  CosmoFlow's `mask_act` and `index_pool` both measured *faster* than the original,
and forcing them to zero would throw that away.

The report also fits the cheaper separable model `x_c = k_kind * f_family` and states its
residual, so the next run can tell from data whether per-family costs are worth measuring or a
per-strategy constant would have done.
"""

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

from peaktriage.profile.measure import SEED

# rewrites that change which tensor is kept rather than whether it is recomputed
STORAGE_KINDS = ("output_act_norm", "mask_act", "index_pool")


# ------------------------------------------------------------------ cells

def cells_for(planner, fams, parent, kinds, min_retained_mib):
    """One cell per (family, strategy) the strategy engine would actually offer.

    Eligibility is not re-derived here: a cell exists only where `Planner` already generated a
    candidate with no blockers, so every precondition the engine encodes -- batch coupling, state
    writes, RNG draws, in-place clobbering -- still governs what is measured.
    """
    from peaktriage.plan import family as F

    idx = F.index(fams)
    rows = []
    rows += planner.checkpoint_candidates()
    rows += planner.norm_candidates()
    rows += planner.swap_candidates()
    rows += planner.sac_candidates()
    try:
        rows += planner.conv_cap_candidates()
    except Exception as exc:                    # the cuDNN workspace cap needs a built extension
        rows.append({"candidate": None, "blockers": [f"conv_cap_unavailable:{exc}"]})

    by_cell = {}
    for r in rows:
        c = r.get("candidate")
        if c is None or r.get("blockers"):
            continue
        # the parameter stays in the key: two chunks and four are not one cost, and the
        # planner asks for them by the same name
        kind = c.label if c.label.startswith("chunked:") else c.label.split(":")[0]
        if kinds and kind.split(":")[0] not in kinds:
            continue
        if len(c.paths) != 1:                   # composites are combinations of cells, not cells
            continue
        fam = idx.get(c.paths[0])
        if fam is None:
            continue
        # How much is at stake is not the same question for the two kinds of rewrite. A recompute
        # frees what its own scope retains. A storage-form rewrite frees a tensor the scope did
        # not keep -- its input, kept by whoever produced it -- so the scope's retention reads as
        # zero. Filtering both on family retention is how Enformer's fourteen output-activated
        # normalizations, worth 5,511 MiB, drop out of the design before it starts. The candidate
        # generator already computed `frees_mib` for exactly this question.
        at_stake = r.get("frees_mib") if kind in STORAGE_KINDS else max(fam._retained or [0.0])
        if (at_stake or 0.0) < min_retained_mib:
            continue
        by_cell.setdefault((fam.key, kind), {"family": fam, "kind": kind, "members": [],
                                             "frees_mib": 0.0})
        by_cell[(fam.key, kind)]["members"].append(c)
        by_cell[(fam.key, kind)]["frees_mib"] += float(r.get("frees_mib") or 0.0)

    cells = []
    for (fkey, kind), v in sorted(by_cell.items()):
        fam = v["family"]
        paths = [c.paths[0] for c in v["members"]]
        fwd = sum(planner.forward_ms(p) or 0.0 for p in paths)
        if fwd <= 0.0:
            continue
        cells.append({"id": f"{fkey}|{kind}", "family": fkey, "kind": kind, "name": fam.name,
                      "family_kind": fam.kind, "paths": paths, "forward_ms": fwd,
                      "storage": kind in STORAGE_KINDS, "frees_mib": v["frees_mib"],
                      "retained_mib": sum(fam.memory_scale(p) * fam.retained_mib for p in paths),
                      "actions": [d for c in v["members"] for d in c.action_dicts()]})
    # storage-form cells first, whatever their size: their measurement is what decides the free
    # base, and a cap chosen for the recompute cells must not quietly take that decision away
    cells.sort(key=lambda c: (not c["storage"], -max(c["frees_mib"], c["retained_mib"])))
    return cells


def conflicts(a, b, parent):
    """Two cells conflict when one's scope encloses the other's: the rewrites would nest."""
    from peaktriage.plan import family as F
    return any(p == q or F.contains(parent, p, q) or F.contains(parent, q, p)
               for p in a["paths"] for q in b["paths"])


def design(cells, parent, group_size):
    """Rows of non-conflicting cells, cyclic so each cell meets different company.

    One row per cell keeps the system square before the rank check; a cell that stays linearly
    dependent on the others gets its own single-cell row appended, because an unidentified cell is
    worse than an extra six seconds.
    """
    import numpy as np

    n = len(cells)
    rows, seen = [], set()

    def add(picked):
        key = frozenset(picked)
        if key not in seen:
            seen.add(key)
            rows.append(sorted(picked))

    for i in range(n):
        picked = [i]
        for off in range(1, n):
            j = (i + off) % n
            if len(picked) >= group_size:
                break
            if all(not conflicts(cells[j], cells[k], parent) for k in picked):
                picked.append(j)
        add(picked)
    # cells of one family differ only in strategy and so share their scopes: they always conflict,
    # and the cyclic rows around them collapse onto each other. Deduplicating is what keeps a
    # heavily-conflicting model from paying for the same measurement several times.

    def matrix(rs):
        A = np.zeros((len(rs), n))
        for i, r in enumerate(rs):
            for j in r:
                A[i, j] = cells[j]["forward_ms"]
        return A

    A = matrix(rows)
    if n and np.linalg.matrix_rank(A) < n:
        # a cell the design cannot separate is worth its own six seconds
        for j in range(n):
            add([j])
        A = matrix(rows)
    # A design with as many rows as unknowns fits exactly and reports a zero residual whatever the
    # truth is -- CosmoFlow's four cells in four rows looked perfect and had checked nothing.
    # Extra combinations cost one measurement each and are what make the residual mean something.
    for stride in (2, 3):
        if len(rows) >= n + 2:
            break
        for i in range(n):
            picked = [i]
            for off in range(stride, n, stride):
                j = (i + off) % n
                if len(picked) >= max(2, group_size - 1):
                    break
                if all(not conflicts(cells[j], cells[k], parent) for k in picked):
                    picked.append(j)
            if len(picked) > 1:
                add(picked)
            if len(rows) >= n + 2:
                break
    return rows, matrix(rows)


# ------------------------------------------------------------------ measuring

class Harness:
    """One process, one CUDA context, one input batch; a fresh model for every row.

    The model is rebuilt rather than unwrapped.  `apply_action` mutates modules in place and has
    no inverse, and a half-removed wrapper would quietly poison every later row -- the kind of
    error that shows up as a plausible number.  A rebuild costs seconds; a wrong cost scale costs
    the search.
    """

    def __init__(self, source, batch_size, warmup, steps, seed=SEED):
        import torch
        from peaktriage.contract import load_model_module, to_device
        from peaktriage.contract import seed_everything
        from peaktriage.verify.check import pin_precision

        torch.cuda.set_device("cuda:0")
        pin_precision()
        seed_everything(seed)
        self.torch = torch
        self.module = load_model_module(str(source))
        self.inputs = to_device(self.module.get_inputs(batch_size)[0], "cuda:0")
        self.warmup, self.steps, self.seed = warmup, steps, seed
        self.gpu = torch.cuda.get_device_name()

    def time_actions(self, actions):
        from peaktriage.contract import build_model, call_model, resolve_loss, resolve_optimizer
        from peaktriage.contract import seed_everything
        from peaktriage.strategy.runtime_wrap import apply_action

        torch = self.torch
        seed_everything(self.seed)
        net = build_model(self.module).cuda().train()
        failed = []
        for a in actions:
            try:
                apply_action(net, a)
            except Exception as exc:
                failed.append({"action": a, "error": f"{type(exc).__name__}: {exc}"[:200]})
        loss_fn, opt = resolve_loss(self.module), resolve_optimizer(self.module, net)

        def step():
            loss_fn(call_model(net, self.inputs)).backward()
            if opt is not None:
                opt.step()
                opt.zero_grad(set_to_none=True)

        try:
            for _ in range(self.warmup):
                step()
            torch.cuda.synchronize()
            times, peaks = [], []
            for _ in range(self.steps):
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                step()
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
                peaks.append(torch.cuda.max_memory_allocated() / 1024 ** 2)
            out = {"step_ms": statistics.median(times), "step_ms_all": times,
                   "peak_mib": max(peaks), "failed": failed}
        except Exception as exc:
            out = {"error": f"{type(exc).__name__}: {exc}"[:300], "failed": failed}
        del step
        net = opt = loss_fn = None
        # a module and its hooks reference each other, so dropping the last name does not free
        # the parameters until the cycle is collected. Without this each row left about 412 MiB
        # of the previous model behind on ClimaX, every reported peak was that much too high, and
        # a long design on a large model would have run the card out of memory.
        gc.collect()
        torch.cuda.empty_cache()
        return out


# ------------------------------------------------------------------ fit

def fit(A, dt, cells):
    import numpy as np

    x, *_ = np.linalg.lstsq(A, np.asarray(dt), rcond=None)
    pred = A @ x
    resid = np.asarray(dt) - pred
    # A scale is per profiled forward millisecond, which is the right shape for a recompute and
    # a misleading one for a storage rewrite: CosmoFlow's pooling index costs 40.8 ms against a
    # 9.1 ms MaxPool forward, so its scale is 4.5 while its actual price is 0.6% of the step.
    # Both are recorded, and it is the absolute one that says whether a rewrite is cheap.
    out = {"scale": {c["id"]: float(v) for c, v in zip(cells, x)},
           "added_ms": {c["id"]: float(v) * c["forward_ms"] for c, v in zip(cells, x)},
           "residual_ms": {"median_abs": float(np.median(np.abs(resid))),
                           "max_abs": float(np.max(np.abs(resid))) if len(resid) else 0.0},
           "rank": int(np.linalg.matrix_rank(A)), "cells": len(cells),
           "rows": int(A.shape[0]), "dof": int(A.shape[0]) - len(cells),
           "cond": float(np.linalg.cond(A)) if len(cells) else None}

    # the cheaper model: one constant per strategy, one factor per family. Reported so the next
    # run can see from data whether the per-cell measurement earned its time.
    kinds = sorted({c["kind"] for c in cells})
    fams = sorted({c["family"] for c in cells})
    if len(cells) > len(kinds) + len(fams):
        logA = np.zeros((len(cells), len(kinds) + len(fams)))
        for i, c in enumerate(cells):
            logA[i, kinds.index(c["kind"])] = 1.0
            logA[i, len(kinds) + fams.index(c["family"])] = 1.0
        pos = np.array([max(v, 1e-6) for v in x])
        y, *_ = np.linalg.lstsq(logA, np.log(pos), rcond=None)
        sep = np.exp(logA @ y)
        out["separable"] = {
            "kind": {k: float(np.exp(y[i])) for i, k in enumerate(kinds)},
            "family": {f: float(np.exp(y[len(kinds) + i])) for i, f in enumerate(fams)},
            "median_rel_error": float(np.median(np.abs(sep - pos) / pos))}
    return out


def load(d: Path):
    from peaktriage.flow import Flow
    from peaktriage.plan.lifetime_model import LifetimeProfile
    train = Flow.normalized(json.loads((d / "train.json").read_text()))
    nograd = Flow.normalized(json.loads((d / "nograd.json").read_text())) \
        if (d / "nograd.json").exists() else None
    timing = {p: {"forward_ms": ms}
              for p, ms in ((train.get("timing") or {}).get("forward_ms") or {}).items()}
    return LifetimeProfile(train, nograd), timing


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--original", required=True, help="the model file")
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--profile", required=True, help="folder with the original's train.json")
    ap.add_argument("--kinds", nargs="*",
                    default=["checkpoint", "chunked", "output_act_norm", "mask_act", "index_pool",
                             "sac"])
    ap.add_argument("--chunks", type=int, nargs="*", default=[2, 4],
                    help="chunk counts to measure; each is its own cell")
    ap.add_argument("--min-retained-mib", type=float, default=16.0)
    ap.add_argument("--max-cells", type=int, default=20)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--rebase-every", type=int, default=4,
                    help="re-measure the untouched program this often, to catch drift")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from peaktriage.plan import family as F
    from peaktriage.plan.lifetime_select import Planner

    prof, timing = load(Path(args.profile))
    fams = F.detect(prof, timing)
    parent, _ = F.nest_tree(prof.calls)
    planner = Planner(prof, {p: {**v, "rng_draws": -1} for p, v in timing.items()},
                      chunks=tuple(args.chunks))
    cells = cells_for(planner, fams, parent, set(args.kinds), args.min_retained_mib)[:args.max_cells]
    if not cells:
        print("no rewrite applies to this model, so there is nothing to measure")
        return 0
    rows, A = design(cells, parent, args.group_size)
    source, batch = args.original, args.batch_size
    name = Path(source).stem
    print(f"{name}: {len(cells)} cells, {len(rows)} rows, batch {batch}")
    for c in cells:
        print(f"  {c['id']:<52} {c['kind']:<16} n={len(c['paths']):<3} "
              f"fwd {c['forward_ms']:8.2f} ms  "
              f"{'frees' if c['storage'] else 'kept '} "
              f"{(c['frees_mib'] if c['storage'] else c['retained_mib']):9.1f} MiB")

    h = Harness(source, batch, args.warmup, args.steps, seed=args.seed)
    base = h.time_actions([])
    if "error" in base:
        print("base failed:", base["error"])
        return 1
    bases = [base["step_ms"]]
    print(f"  base {base['step_ms']:.1f} ms  peak {base['peak_mib']:.0f} MiB  on {h.gpu}")

    measured, dt = [], []
    t_start = time.time()
    for i, r in enumerate(rows):
        if args.rebase_every and i and i % args.rebase_every == 0:
            again = h.time_actions([])
            if "step_ms" in again:
                bases.append(again["step_ms"])
        acts = [a for j in r for a in cells[j]["actions"]]
        got = h.time_actions(acts)
        ref = statistics.median(bases)
        if "error" in got:
            print(f"  row {i:>3} [{','.join(cells[j]['kind'] for j in r)}] FAILED {got['error'][:80]}")
            measured.append({"row": r, "error": got["error"]})
            dt.append(0.0)
            continue
        delta = got["step_ms"] - ref
        dt.append(delta)
        measured.append({"row": r, "cells": [cells[j]["id"] for j in r], "step_ms": got["step_ms"],
                         "base_ms": ref, "added_ms": delta, "peak_mib": got["peak_mib"],
                         "failed": got["failed"]})
        print(f"  row {i:>3} [{','.join(cells[j]['kind'][:6] for j in r)}] "
              f"{got['step_ms']:8.1f} ms  d{delta:+8.2f}  peak {got['peak_mib']:8.0f}"
              f"{'  APPLY-FAILED' if got['failed'] else ''}")

    ok = [i for i, m in enumerate(measured) if "error" not in m]
    result = fit(A[ok], [dt[i] for i in ok], cells)
    minutes = (time.time() - t_start) / 60.0

    ref = statistics.median(bases)
    dof = result["dof"]
    print(f"\n  fit: rank {result['rank']}/{result['cells']}  rows {result['rows']} "
          f"(dof {dof}{'  SATURATED: the residual checks nothing' if dof <= 0 else ''})  "
          f"cond {result['cond']:.1f}  "
          f"residual median {result['residual_ms']['median_abs']:.2f} ms "
          f"max {result['residual_ms']['max_abs']:.2f} ms   [{minutes:.1f} min]")
    for c in cells:
        added = result["added_ms"][c["id"]]
        print(f"  {c['id']:<52} scale {result['scale'][c['id']]:+7.3f}  "
              f"= {added:+8.2f} ms ({added / ref * 100:+6.2f}% of step)  "
              f"(planner charges {_charged(c['kind']):.2f})")
    if "separable" in result:
        print(f"  separable model (one constant per strategy x one factor per family): "
              f"median relative error {result['separable']['median_rel_error'] * 100:.0f}%")
        for k, v in sorted(result["separable"]["kind"].items()):
            print(f"    {k:<20} {v:.3f}")

    blob = {"model": name, "gpu": h.gpu, "batch_size": batch, "seed": args.seed,
            "warmup": args.warmup, "steps": args.steps, "minutes": round(minutes, 2),
            "base_ms": statistics.median(bases), "base_ms_all": bases,
            "cells": [{k: v for k, v in c.items() if k != "actions"} for c in cells],
            "rows": measured, "fit": result}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(blob, indent=1) + "\n")
    print(f"\n{p}")
    return 0


def _charged(kind):
    from peaktriage.plan.lifetime_select import COST_SCALE
    return COST_SCALE.get(kind, 1.0)


if __name__ == "__main__":
    raise SystemExit(main())
