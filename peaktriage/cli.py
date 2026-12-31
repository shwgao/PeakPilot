"""PeakPilot: lower the peak GPU memory of training a PyTorch model.

    python -m peaktriage optimize MODEL_FILE --batch-size N [--budget-mib M | --budget-pct P]
    python -m peaktriage show     RUN_FOLDER
    python -m peaktriage report   RUN_FOLDER
    python -m peaktriage measure  PROGRAM --batch-size N
    python -m peaktriage check    MODEL_FILE PROGRAM --batch-size N
"""

import argparse
import math
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from peaktriage.cache import StepCache, digest, environment, write_json

REPOSITORY = Path(__file__).resolve().parent.parent


# -- optimize ----------------------------------------------------------------------------

def optimize(args, extra) -> int:
    """Profile the original, measure what this GPU and this model allow, then search.

    Everything about one model goes into OUT/NAME: the profile and the two measurements, which
    every search shares, and one folder per search. A step whose result exists is not run again.
    """
    from peaktriage import flow

    source = Path(args.model_file)
    if not source.is_file():
        return stop(f"no such model file: {source}")
    import torch
    if not torch.cuda.is_available():
        return stop("optimize needs an NVIDIA GPU, and PyTorch finds none")

    if "--long-check" in extra or any(x.startswith("--long-check=") for x in extra):
        return stop("optimize always checks its result. Use peaktriage.flow for diagnostic runs")
    name = args.name or source.stem
    if name in (".", "..") or Path(name).name != name:
        return stop("--name must be a single folder name")
    shared = Path(args.out) / name
    shared.mkdir(parents=True, exist_ok=True)
    seed = args.seed if args.seed is not None else flow.SEED
    setup = {**environment(), "seed": seed, "measure_steps": args.measure_steps or 10, "model_sha256": digest(source), "batch_size": args.batch_size,
             "gpu": torch.cuda.get_device_name(), "model_path": str(source.resolve())}
    known = shared / "setup.json"
    if known.exists():
        try:
            old = json.loads(known.read_text())
        except (ValueError, OSError):
            return stop(f"invalid {known}. Choose another --name, or remove that folder to start over")
        changed = [k for k in setup if old.get(k) != setup[k]]
        if changed:
            return stop(f"{shared} was measured with a different {', '.join(changed)}. "
                        f"Choose another --name, or remove that folder to start over")
    write_json(known, setup)

    # the steps run in their own processes, which must find this package and the model's own imports
    paths = [str(REPOSITORY), os.environ.get("PYTHONPATH", ""), str(source.resolve().parent)]
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in paths if p)

    common = ["--name", name, "--original", str(source), "--batch-size", str(args.batch_size),
              "--shared-dir", str(shared)]
    if args.no_cache:
        common.append("--no-cache")
    for option in ("seed", "measure_steps"):
        if (value := getattr(args, option)) is not None:
            common.extend(["--" + option.replace("_", "-"), str(value)])
    print("== 1/4  profile the original", flush=True)
    if flow.main(["descend", *common, "--out-dir", str(shared), "--s0-only"]):
        return stop(f"the original model did not run; see the logs in {shared / 's0_original'}")

    # the check runs at PT_AMP_VALIDATE, so what it tolerates is measured there too
    precision = os.environ.get("PT_AMP_VALIDATE") or os.environ.get("PT_AMP", "")
    step("== 2/4  measure the gradient tolerance", shared / "tolerance.json",
         ["peaktriage.verify.tolerance", "--seed", str(seed), "--original", str(source), "--batch-size", str(args.batch_size)],
         env={**os.environ, "PT_AMP": precision}, force=args.no_cache)
    step("== 3/4  measure the cost of each rewrite", shared / "cost.json",
         ["peaktriage.plan.measure_cost", "--seed", str(seed), "--original", str(source), "--batch-size", str(args.batch_size),
          "--profile", str(shared / "s0_original")], force=args.no_cache)

    options, budget = [], False
    for flag, value in (("--budget-mib", args.budget_mib), ("--budget-pct", args.budget_pct)):
        if value is not None:
            options += [flag, str(int(value)) if value.is_integer() else str(value)]
            budget = True
    for flag, value in (("--max-trials", args.max_trials), ("--final-contract-steps", args.check_steps)):
        if value is not None:
            options += [flag, str(value)]
    options += extra
    folder = shared / (re.sub(r"[^A-Za-z0-9.]+", "-", " ".join(options)).strip("-") or "lowest")
    folder.mkdir(exist_ok=True)
    link = folder / "s0_original"
    if not link.exists():
        link.symlink_to(Path("..") / "s0_original")
    print("== 4/4  search", flush=True)
    mode = ["run"] if budget else ["descend", "--long-check", "final"]
    failed = flow.main([*mode, *common, "--out-dir", str(folder), *options], fresh_baseline=True)
    print()
    failed = show(folder) or failed
    # A failed final check is still useful to inspect. Never present it as a usable result.
    result = folder / "flow.json"
    if result.exists() and json.loads(result.read_text()).get("original"):
        report(folder)
    return failed


def step(title, out: Path, module_and_args, env=None, force=False):
    """A failed optional measurement must never leave stale data for planning."""
    print(title, flush=True)
    cmd = [sys.executable, "-m", *module_and_args, "--out", str(out)]
    cache = StepCache(cmd, out, env or os.environ)
    if not force and cache.valid():
        print(f"reusing {out}")
        return
    cache.reset()
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if proc.returncode == 0 and cache.finish():
        print(f"wrote {out}", flush=True)
    else:
        cache.reset()
        print(f"no result, continuing without it. See {log}", flush=True)


def stop(why: str) -> int:
    print(f"peaktriage: {why}", file=sys.stderr)
    return 2


# -- show --------------------------------------------------------------------------------

def verdict(check) -> str:
    return "not run" if not check else "passed" if check.get("passed") else "FAILED"


def show(folder: Path, every: bool = False) -> int:
    """Print what a search returned. Needs neither a GPU nor PyTorch."""
    file = folder / "flow.json"
    if not file.exists():
        return stop(f"no search result in {folder}")
    flow = json.loads(file.read_text())
    if flow.get("error"):
        return stop(f"the search failed: {flow['error']}; the logs are in {folder}")
    final = flow.get("final")
    if not final:
        return stop(f"{folder} holds no finished search; repeat the optimize command to continue it")
    a, b = flow["original"]["measure"], final["measure"]
    print(f"original    {a['peak_mib']:9.1f} MiB  {a['step_ms']:8.1f} ms/step")
    print(f"returned    {b['peak_mib']:9.1f} MiB  {b['step_ms']:8.1f} ms/step   "
          f"{b['peak_mib'] / a['peak_mib']:.1%} of the memory, {a['step_ms'] / b['step_ms']:.1%} of the speed")
    if flow.get("budget_mib"):
        print(f"budget      {flow['budget_mib']:9.1f} MiB  {'met' if final.get('meets_budget') else 'NOT met'}")
    check = final.get("contract_long")
    steps = f" ({check['steps']} training steps)" if check and check.get("steps") else ""
    if final.get("unchanged"):
        print("full check  not needed (original model unchanged)")
    else:
        print(f"full check  {verdict(check)}{steps}")
    if flow.get("stop"):
        print(f"stopped     {flow['stop']['condition']}")
    usable = final.get("unchanged") or (check or {}).get("passed")
    if usable:
        print(f"program     {final['program']}")
    else:
        print("No validated program. Do not train with this result.", file=sys.stderr)
    for c in final.get("plan") or []:
        print(f"  {c['label']:20s} {', '.join(c['paths'][:4])}{' ...' if len(c['paths']) > 4 else ''}")
    if every:
        print("\n peak MiB   ms/step  full check  program")
        for r in flow.get("rungs") or []:
            print(f"{r['measure']['peak_mib']:9.1f} {r['measure']['step_ms']:9.1f}  "
                  f"{verdict(r.get('contract_long')):10s}  {r['program']}")
    return 0 if usable else 1


# -- report ------------------------------------------------------------------------------

def report(folder: Path) -> int:
    """Write the page that shows how the search went. Needs neither a GPU nor PyTorch."""
    from peaktriage.report import write
    if not (folder / "flow.json").exists():
        return stop(f"no search result in {folder}")
    print(f"report      {write(folder)}")
    return 0


# -- command line ------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m peaktriage", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    o = sub.add_parser("optimize", help="find a version of the model that needs less memory",
                       epilog="Other options are passed to the search: python -m peaktriage.flow descend --help, "
                              "or run --help with a budget.")
    o.add_argument("model_file")
    o.add_argument("--batch-size", type=int, required=True)
    goal = o.add_mutually_exclusive_group()
    goal.add_argument("--budget-mib", type=float, help="return the fastest program whose peak is at most this")
    goal.add_argument("--budget-pct", type=float, help="the same, as a percentage of the original peak")
    o.add_argument("--name", help="name of the result folder (default: the model file's name)")
    o.add_argument("--out", default="runs", help="where result folders go (default: runs)")
    o.add_argument("--no-cache", action="store_true", help="repeat measurements and reference checks")
    o.add_argument("--seed", type=int, help="seed for the search and its correctness checks")
    o.add_argument("--measure-steps", type=int, help="steps to time per program")
    o.add_argument("--max-trials", type=int, help="programs to try (default: 8 with a budget, 16 without)")
    o.add_argument("--check-steps", type=int, help="training steps in the full check (default: 100)")

    s = sub.add_parser("show", help="print the result of a finished search")
    s.add_argument("folder", type=Path)
    s.add_argument("--all", action="store_true", help="also list every program a search without a budget accepted")

    r = sub.add_parser("report", help="write a web page that shows the search, the memory and the execution tree")
    r.add_argument("folder", type=Path)

    m = sub.add_parser("measure", help="measure the peak memory and step time of a program")
    m.add_argument("program")
    m.add_argument("--batch-size", type=int, required=True)

    c = sub.add_parser("check", help="compare a program with the original model")
    c.add_argument("model_file")
    c.add_argument("program")
    c.add_argument("--batch-size", type=int, required=True)
    c.add_argument("--steps", type=int, default=20, help="training steps to compare (default: 20)")
    c.add_argument("--seed", type=int, help="seed used by optimize")
    c.add_argument("--device", default="cuda:0")
    c.add_argument("--no-cache", action="store_true", help="compute a fresh reference")

    args, extra = ap.parse_known_args(argv)
    for name in ("batch_size", "steps", "budget_pct", "budget_mib", "check_steps", "measure_steps"):
        value = getattr(args, name, None)
        if value is not None and (not math.isfinite(value) or value <= 0):
            ap.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.command == "optimize":
        if args.max_trials is not None and args.max_trials < 0:
            ap.error("--max-trials must be nonnegative")
        return optimize(args, extra)
    if extra:
        ap.error(f"unknown option: {' '.join(extra)}")
    if args.command == "show":
        return show(args.folder, args.all)
    if args.command == "report":
        return report(args.folder)
    if args.command == "measure":
        from peaktriage.profile.measure import measure_program
        r = measure_program(args.program, args.batch_size, None, warmup=3, steps=10)
        print(f"peak {r['peak_mib']:.1f} MiB   {r['step_ms']:.1f} ms/step   {r['gpu']}")
        return 0
    from peaktriage.verify import check
    return check.main(["--original", args.model_file, "--candidate", args.program,
                       "--batch-size", str(args.batch_size), "--steps", str(args.steps), "--device", args.device,
                       *(["--seed", str(args.seed)] if args.seed is not None else []),
                       *(["--no-cache"] if args.no_cache else [])])


if __name__ == "__main__":
    raise SystemExit(main())
