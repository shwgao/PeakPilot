"""End-to-end memory optimization of one model, stage by stage, on the GPU.

    python -m peaktriage.flow run --name climax --original examples/climax.py --batch-size 51 \
        --budget-mib 24000 --shared-dir runs/climax --out-dir runs/climax/budget-mib-24000

`python -m peaktriage optimize` runs this for you, with the measurements it needs before it.

Every step that touches the GPU runs in its own subprocess and leaves a file; a
rerun reuses the files that exist, so an interrupted flow resumes.

  0  original  Measure the unmodified program (peak, step time). Profile it:
               allocation lifetimes in training and under no_grad, and
               synchronized per-module forward times. Find the peak's cause.
  1  kernels   Decide every measured kernel rewrite by step time
               (lifetime_select): the faster ones are applied at runtime,
               checked L0-L4 against the original, measured, and profiled. That
               program is the base every stage plans on.
  2  stage k   target_k = peak0 - k/x (peak0 - budget), peak0 the original's
               measured peak. If the current program's measured peak already
               meets it, the stage adds nothing. Otherwise:
                 plan     on the base profile, keeping earlier stages' rewrites
                          (sets of rewrites on one program are what the
                          predictor was validated on); the stage's pure additions
                          are also predicted from the current program's own
                          profile, which is a rewritten program (not validated)
                 write    the stage program: base + every rewrite, applied when
                          the model is built
                 check    L0-L4 against the original; on failure each added
                          member is checked alone, failing ones are blocked, and
                          the stage is planned again
                 measure  peak and step time in a fresh process
                 profile  the stage program, for the next stage and the report
                 retry    once, with the target lowered by the miss, when the
                          measured peak misses the stage target
  3  final     Check the last program over CHECK_STEPS training steps (100 unless
               the model file says otherwise), and measure the original again to
               see how much the step time drifted.
"""

import argparse
import ast
import hashlib
import json
import os
import pprint
import subprocess
import sys
import time
from pathlib import Path

from peaktriage.cache import StepCache, write_json
from peaktriage.profile.measure import SEED

SEG = "_checkpoint_wrapped_module"


def action_id(c) -> str:
    """A candidate's identity: its label and the scopes it edits, order-independent."""
    return c.label + "@" + ",".join(sorted(c.paths))

# kernel variants `strategy.kernels` can apply when the model is built
RUNTIME_KERNELS = ("split_projection", "fused_elementwise")
CHECK_STEPS = 100       # training steps in the full check, unless the model file sets CHECK_STEPS
# Rewrites that can put the peak below the recompute floor, because they do not trade memory for
# recomputation: a chunk runs a fraction of the batch at a time, and a storage-form rewrite keeps
# a smaller tensor. While one of these is still on offer, being at the floor is not being done.
UNDER_FLOOR_KINDS = ("chunked", "mask_act", "index_pool", "output_act_norm")


# -- what the model file says ------------------------------------------------------------

def model_settings(path) -> dict:
    """The optional constants of a model file, read without running it.

      CHECK_STEPS  training steps in the full check; lower it when the original itself does not
                   reproduce its own trajectory for 100 steps
      KERNELS      kernel replacements already measured on this model: a list of dicts with
                   `variant`, `paths`, `gain_mib`, `extra_ms` and `correct`
    """
    out = {}
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("CHECK_STEPS", "KERNELS"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    return out


def rng_draws(tree_file) -> dict:
    """Random numbers each module drew in the profiled step; -1 where it is not known."""
    out = {}

    def walk(node):
        out[node.get("key", {}).get("path", "")] = int(node.get("rng_draws", -1))
        for c in node.get("children", []):
            walk(c)

    walk(json.loads(Path(tree_file).read_text())["tree"])
    return out


# The cost of a run is split into phases that do not overlap, so every second is charged once. The steps below are sequential -- one subprocess or one in-process block at a
# time -- so a single monotonic clock per phase adds up to the wall clock minus what is left in
# `startup_other`.
PHASES = ("profiling", "analysis_planning", "application_generation", "validation",
          "measurement", "startup_other")
POOL_CHOICES = ["full", "checkpoint_based", "operator_specific", "no_output_act_norm", "kernel"]


class Timers:
    """Non-overlapping wall time per phase, on a monotonic clock, with sub-totals."""

    def __init__(self):
        self.total = {k: 0.0 for k in PHASES}
        self.sub = {}
        self.depth = 0
        self.t0 = time.monotonic()

    class _Span:
        def __init__(self, t, phase, sub):
            self.t, self.phase, self.sub = t, phase, sub

        def __enter__(self):
            # a nested span is already inside its parent's charge; charging both would double-count
            self.nested = self.t.depth > 0
            self.t.depth += 1
            self.start = time.monotonic()
            return self

        def __exit__(self, *exc):
            self.t.depth -= 1
            dt = time.monotonic() - self.start
            if self.nested:
                return False
            self.t.total[self.phase] = self.t.total.get(self.phase, 0.0) + dt
            if self.sub:
                key = f"{self.phase}.{self.sub}"
                self.t.sub[key] = self.t.sub.get(key, 0.0) + dt
            return False

    def span(self, phase, sub=None):
        if phase not in PHASES:
            raise ValueError(phase)
        return Timers._Span(self, phase, sub)

    def report(self) -> dict:
        elapsed = time.monotonic() - self.t0
        charged = sum(self.total[k] for k in PHASES if k != "startup_other")
        out = {k: round(v, 3) for k, v in self.total.items() if k != "startup_other"}
        out["startup_other"] = round(max(0.0, elapsed - charged), 3)
        return {"seconds": out, "sub_seconds": {k: round(v, 3) for k, v in sorted(self.sub.items())},
                "elapsed_seconds": round(elapsed, 3), "charged_seconds": round(charged, 3),
                "clock": "time.monotonic, one phase at a time, nested spans charged to the outer one"}


class Flow:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.model = args.name
        # measurements shared by every search on this model: s0_original/, cost.json, tolerance.json
        self.shared = Path(args.shared_dir or args.out_dir)
        self.seed = int(args.seed) if getattr(args, "seed", None) is not None else SEED
        self.timers = Timers()
        # every program this run ever measured, in order: what the common return rule chooses from
        self.observed = []
        self.trials = 0
        self.by_sha = {}                    # program text -> where it was already evaluated
        self.trial_log = self.out / "trials.jsonl"
        self.predictions = self.out / "predictions.jsonl"
        self.train_steps = 0
        self.batch = args.batch_size
        self.original = args.original
        self.rng_tree = None
        self.settings = model_settings(self.original)
        horizon = int(self.settings.get("CHECK_STEPS", CHECK_STEPS))
        args.final_contract_steps = args.final_contract_steps or horizon
        args.contract_steps = args.contract_steps or min(10, horizon)
        # --norm-base asked for every eligible output-activated normalization in the base. That is
        # `--free-base kinds` restricted to one strategy; recorded commands keep working, and the
        # pool still decides which kinds are allowed.
        if getattr(args, "norm_base", False) and getattr(args, "free_base", None) == "measured":
            args.free_base = "kinds"
        self.state_file = self.out / "flow.json"
        self.state = {"model": self.model, "batch_size": self.batch, "budget_mib": args.budget_mib,
                      "seed": self.seed, "stages": args.stages, "contract_steps": args.contract_steps,
                      "args": {k: v for k, v in vars(args).items() if k != "cmd"},
                      "final_contract_steps": args.final_contract_steps, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                      "log": [], "stage_results": []}

    # bookkeeping
    def save(self):
        write_json(self.state_file, self.state)

    def log(self, step, **fields):
        row = {"step": step, "at": time.strftime("%H:%M:%S"), **fields}
        self.state["log"].append(row)
        print(json.dumps(row, default=str)[:400], flush=True)
        self.save()

    def sh(self, step, cmd, out: Path, phase: str = "startup_other", sub: str = None):
        """Run a GPU step in a subprocess unless its output already exists.

        `phase` charges the wall time to one of the overhead study's non-overlapping buckets. A reused
        output costs nothing and is charged nothing.
        """
        t0 = time.time()
        env = dict(os.environ)
        # Mixed-precision runs (the model file reads PT_AMP): measure, profile
        # and plan at the training precision, but run the L0-L4 contract at the precision named by
        # PT_AMP_VALIDATE (normally `off`, i.e. FP32), since its tolerances are FP32 tolerances.
        if os.environ.get("PT_AMP_VALIDATE") and "peaktriage.verify.check" in cmd:
            env["PT_AMP"] = os.environ["PT_AMP_VALIDATE"]
        cache = StepCache(cmd, out, env)
        fresh_s0 = step.startswith("s0.") and getattr(self.args, "fresh_baseline", False)
        if (fresh_s0 or not getattr(self.args, "no_cache", False)) and cache.valid():
            self.log(step, status="reused", out=str(out))
            return True
        cache.reset()
        if getattr(self.args, "no_cache", False):
            env["PEAKTRIAGE_CONTRACT_CACHE"] = "off"
        with self.timers.span(phase, sub):
            proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        (out.parent / (out.name + ".log")).write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
        # check exits 1 for a negative verdict. Its JSON still describes the failed levels.
        completed = proc.returncode == 0 or (proc.returncode == 1 and "peaktriage.verify.check" in cmd)
        ok = completed and cache.finish()
        if ok and proc.returncode == 1:
            ok = json.loads(out.read_text()).get("passed") is False
        if not ok:
            cache.reset()
        if ok:
            # the loops themselves report how many training steps they ran; nothing is inferred
            # from the step's name or its arguments
            try:
                self.train_steps += int(json.loads(out.read_text()).get("train_steps") or 0)
            except Exception:
                pass
        self.log(step, status="ok" if ok else "failed", seconds=round(time.time() - t0, 1), phase=phase,
                 cmd=" ".join(cmd[2:]) if cmd[:2] == [sys.executable, "-m"] else " ".join(cmd), out=str(out),
                 tail=(proc.stdout + proc.stderr).strip().splitlines()[-3:] if not ok else None)
        return ok

    def kernel_records(self) -> list:
        from peaktriage.plan.lifetime_select import KernelRecord
        return [KernelRecord(variant=k["variant"], paths=tuple(k["paths"]), gain_mib=k.get("gain_mib"),
                             extra_ms=k.get("extra_ms"), correct=k.get("correct"), sources=("model file",))
                for k in self.settings.get("KERNELS", [])]

    # GPU steps
    def measure(self, step, program, out):
        return self.sh(step, [sys.executable, "-m", "peaktriage.profile.measure", "--program", program,
                              "--batch-size", str(self.batch), "--out", str(out), "--seed", str(self.seed),
                              "--warmup", "3", "--steps", str(self.args.measure_steps)], out, "measurement")

    def profile(self, step, program, d: Path, nograd: bool = True):
        ok = self.sh(f"{step}.train", [sys.executable, "-m", "peaktriage.profile.lifetime", "--model", program,
                                       "--batch-size", str(self.batch), "--mode", "train", "--seed", str(self.seed),
                                       "--timing-steps", "3", "--out", str(d / "train.json")], d / "train.json",
                     "profiling", "train")
        if not nograd:
            return ok
        return ok and self.profile_nograd(step, program, d)

    def profile_nograd(self, step, program, d: Path):
        """How far each module's forward grows when nothing inside it is kept: what it costs once checkpointed."""
        return self.sh(f"{step}.nograd", [sys.executable, "-m", "peaktriage.profile.lifetime", "--model", program,
                                          "--batch-size", str(self.batch), "--mode", "nograd",
                                          "--seed", str(self.seed), "--out", str(d / "nograd.json")],
                       d / "nograd.json", "profiling", "nograd")

    def measure_profile(self, step, program, d: Path):
        """Measure and profile (training view) in ONE process: the descent needs both for every
        rung it keeps, and the no-grad view only for the base program's kernel decisions."""
        return self.sh(step, [sys.executable, "-m", "peaktriage.profile.lifetime", "--model", program,
                              "--batch-size", str(self.batch), "--mode", "train", "--seed", str(self.seed),
                              "--timing-steps", "3", "--measure-out", str(d / "measure.json"),
                              "--measure-warmup", "3", "--measure-steps", str(self.args.measure_steps),
                              "--out", str(d / "train.json")], d / "train.json", "profiling", "train_and_measure")

    def contract(self, step, program, out, steps, sub: str = "short"):
        cmd = [sys.executable, "-m", "peaktriage.verify.check", "--original", self.original,
               "--candidate", program, "--batch-size", str(self.batch), "--steps", str(steps),
               "--seed", str(self.seed), "--out", str(out)]
        if sub == "short" and getattr(self.args, "short_gate", "L3") == "L3":
            cmd += ["--stop-after", "L3"]      # the trajectory is paid for on the returned program
        floors = self.envelope_floors()
        if floors:
            cmd += ["--envelope-floors", str(floors)]
        ok = self.sh(step, cmd, out, "validation", sub)
        if not ok:
            return {"passed": False, "highest": "none", "levels": []}
        blob = json.loads(out.read_text())
        envelope = self.float_envelope()

        def verdict(l):
            if l["skipped"]:
                return "skip"
            if l["passed"]:
                return "pass"
            # A difference no larger than two numerically valid computations of the same thing
            # already differ by is not the rewrite's fault. L2 and L3 are otherwise judged against
            # the reference program's own run-to-run difference, which on a deterministic program
            # is near zero -- on VGG-16 that floor is 1.6e-6 while eager against eager with cuDNN
            # disabled differs by 6.7e-3, four thousand times more. The tighter number rejects any
            # valid reordering, which is what stops chunked attention on SAM and every batch chunk
            # on VGG-16.
            if envelope is not None and l["level"] == "L2" \
                    and l.get("max_scale_rel_err") is not None and 0 < l["max_scale_rel_err"] <= envelope:
                return "within_envelope"
            return "fail"
        levels = [(l["level"], verdict(l), l["detail"]) for l in blob["levels"]]
        failed = [l for l in levels if l[1] == "fail"]
        # The short check that gates a trial stops at L3; the trajectory is paid for once, on the
        # program that is returned. The recorded stress suite first detected its nine injected
        # faults at L0, L1, L2 and L3 -- 1, 1, 5 and 2 of them -- and none at L4, whose median
        # cost is 24.15 s against 4.30 and 2.09 for L2 and L3.
        need = "L3" if (sub == "short" and getattr(self.args, "short_gate", "L3") == "L3") else "L4"
        reached = any(l[0] == need and l[1] in ("pass", "within_envelope") for l in levels)
        return {"passed": not failed and reached,
                "levels": levels, "steps": steps, "seed": self.seed, "out": str(out),
                "gate": need, "envelope": envelope,
                "highest": blob.get("highest_passed")}

    def envelope_floors(self):
        """The per-parameter file `verify.tolerance` wrote for this model, if any.

        Per parameter, not one number for the model. The at-scale relative error the contract
        reports is a max over parameters, and a parameter whose gradient has almost no magnitude
        sets it for everything: measured that way SAM's envelope came out 2.0 and Enformer
        disagreed with ITSELF by 1.31, either of which as a scalar gate would accept anything.
        The contract's floors have always been per tensor -- see `_self_noise`, whose docstring
        records the same Enformer behaviour -- so the measurement is supplied in that shape.
        """
        if getattr(self.args, "envelope", "measured") != "measured":
            return None
        if hasattr(self, "_env_floors"):
            return self._env_floors
        f = self.shared / "tolerance.json"
        self._env_floors = f if f.exists() else None
        if self._env_floors:
            self.log("contract.envelope_floors", file=str(f),
                     params=len(json.loads(f.read_text())))
        return self._env_floors

    def float_envelope(self):
        """One accepted L2 difference for the whole model, only when --l2-envelope asks for it.

        The measured tolerance is per parameter (`envelope_floors`) and the check applies it
        itself. A single number is a maximum over parameters, so one gradient without a scale
        would widen it for every other: it is never derived automatically.
        """
        return self.args.l2_envelope

    # programs
    def write_program(self, name, kernels, actions) -> str:
        src = Path(self.original).read_text()
        block = (
            "\n\n# ---- PeakPilot: rewrites applied when the model is built ----\n"
            f"_PT_KERNELS = {pprint.pformat(kernels, width=100)}\n"
            f"_PT_ACTIONS = {pprint.pformat(actions, width=100)}\n"
            "_pt_base_get_model = get_model\n\n\n"
            "def get_model():\n"
            "    model = _pt_base_get_model()\n"
            "    for _k in _PT_KERNELS:\n"
            "        from peaktriage.strategy.kernels import apply as _pt_kernel\n"
            "        model = _pt_kernel(model, _k)\n"
            "    if _PT_ACTIONS:\n"
            "        from peaktriage.strategy.runtime_wrap import apply_action as _pt_wrap\n"
            "        for _a in _PT_ACTIONS:\n"
            "            _pt_wrap(model, _a)\n"
            "    return model\n")
        path = self.out / "programs" / f"{name}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.timers.span("application_generation"):
            if not path.exists() or path.read_text() != src + block:
                path.write_text(src + block)
        return str(path)

    # profiles
    @staticmethod
    def normalized(payload):
        """Paths of a wrapped program as the original's: the wrapper stands for the module."""
        calls = []
        for c in payload["calls"]:
            if c["path"].split(".")[-1] == SEG:
                continue
            calls.append({**c, "path": c["path"].replace("." + SEG, "").replace(SEG + ".", "")})
        saved = []
        for r in payload.get("saved", []):
            scopes = [p.replace("." + SEG, "") for p in (r.get("scopes") or []) if p.split(".")[-1] != SEG]
            saved.append({**r, "scopes": scopes})
        timing = payload.get("timing")
        if timing:
            timing = {**timing, "forward_ms": {p.replace("." + SEG, ""): v for p, v in timing["forward_ms"].items()
                                               if p.split(".")[-1] != SEG}}
        return {**payload, "calls": calls, "saved": saved, "timing": timing}

    def load_profile(self, d: Path):
        from peaktriage.plan.lifetime_model import LifetimeProfile
        train = self.normalized(json.loads((d / "train.json").read_text()))
        nograd = self.normalized(json.loads((d / "nograd.json").read_text())) if (d / "nograd.json").exists() else None
        return LifetimeProfile(train, nograd), train

    def current_saving(self, d: Path, program, additions, eps):
        """MiB the current program's own profile says `additions` would save, or None if it cannot say.

        A rung is profiled in training only. Without the no-grad view the model has to assume that a
        rewritten scope's own forward stays as large as it was, so where the peak sits inside that
        forward it answers zero for want of data. Record the view, only when it decides, and ask again.
        """
        acts = [x for c in additions for x in c.action_dicts()]
        pr = self.load_profile(d)[0].predict(acts)
        saving = pr.get("predicted_saving_mib") if pr.get("valid") else None
        if saving is not None and saving < eps and not (d / "nograd.json").exists() \
                and any(x.startswith("no_nograd_view") for x in pr["assumptions"]) \
                and self.profile_nograd(f"{d.name}.profile", program, d):
            pr = self.load_profile(d)[0].predict(acts)
            before, saving = saving, pr.get("predicted_saving_mib") if pr.get("valid") else None
            self.log("descend.recheck", added=[(c.label, c.paths[0]) for c in additions],
                     before=round(before), after=None if saving is None else round(saving))
        return saving

    def planner(self, d: Path, records):
        from peaktriage.plan.lifetime_select import Planner
        prof, train = self.load_profile(d)
        rng = rng_draws(self.rng_tree) if self.rng_tree else {}
        timing = {p: {"forward_ms": ms, "rng_draws": rng.get(p, -1)}
                  for p, ms in ((train.get("timing") or {}).get("forward_ms") or {}).items()}
        return Planner(prof, timing, records, call_ms=self.args.call_ms,
                       chunks=self.args.chunks, predict_mode=self.args.predict, select=self.args.select,
                       cost_model=self.cost_model(prof, timing),
                       flat_scopes=getattr(self.args, "flat_scopes", False)), train

    def cost_model(self, prof, timing):
        """The measured per-(family, strategy) cost scales for this model, when there are any.

        Rebuilt per profile because the families are: an accepted rewrite changes the program, and
        the scopes it leaves are the ones the next plan is priced against.
        """
        if getattr(self.args, "cost_model", "measured") != "measured":
            return None
        from peaktriage.plan import cost_model as CM
        from peaktriage.plan.lifetime_select import COST_SCALE
        gpu = None
        try:
            import torch
            gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
        except Exception:
            pass
        got = CM.for_profile(self.shared / "cost.json", prof, timing, COST_SCALE, gpu=gpu)
        if got is not None:
            # counted across every planner this run builds, and reported at the end: asking a
            # freshly constructed model how many lookups it answered is how the first run
            # recorded {'measured': 0, 'default': 0} for five models that were using it
            self._cost_models = getattr(self, "_cost_models", [])
            self._cost_models.append(got)
            if "cost_model" not in self.state:
                self.state["cost_model"] = got.report()
                self.log("cost_model", **got.report())
        return got

    def cost_model_report(self):
        models = getattr(self, "_cost_models", [])
        if not models:
            return None
        hits = {"measured": 0, "default": 0}
        for m in models:
            for k, v in m.hits.items():
                hits[k] = hits.get(k, 0) + v
        return {**models[0].report(), "lookups": hits, "planners": len(models)}

    # candidates
    def candidate_pool(self, planner) -> list:
        """Every candidate the stages may choose from, and the record of each kind in the state.

        Candidates are always GENERATED in full -- eligibility, blockers and matching are
        identical in every arm -- and only then filtered by `--pool`, so the ablation
        comparison changes the allowed actions and nothing else. The audit written into the
        state checks, by action ID, that the two halves are disjoint and that their union is
        exactly the full pool.

          full               everything below
          checkpoint_based   checkpoint, chunked checkpoint, their sibling/depth composites, and
                             selective checkpointing (class rule and measured per-operator plan)
          operator_specific  kernel substitution, output-activated normalization, activation
                             mask, pooling index, convolution workspace cap. Not called
                             "non-recompute": output-activated normalization rebuilds its input
                             in the backward.
          no_output_act_norm full minus output-activated normalization (the 6.4.2 extension case)
          kernel             kernel substitution only
        """
        pool = self.args.pool
        rows_all = []      # (family, row) for every generated candidate

        def take(family, rows):
            rows_all.extend((family, r) for r in rows)
            return rows

        take("checkpoint_based", planner.checkpoint_candidates())
        splits = take("checkpoint_based", planner.split_candidates() + planner.uniform_candidates())
        if getattr(self.args, "flat_scopes", False):
            # generated like everything else, so the audit lists them, and then withheld: these are
            # the grouped candidates the tree forms from siblings and from a common depth
            for r in splits:
                r["blockers"] = list(r["blockers"]) + ["flat_scopes:grouped_candidate"]
        self.state["split_candidates"] = [{"label": r["candidate"].label, "parent": r.get("parent"),
                                           "members": len(r["candidate"].paths)} for r in splits]
        kern = [{"candidate": c, "blockers": []} for c in planner.kernel_candidates(planner.kernel_decisions())]
        take("operator_specific", kern)
        swaps = take("operator_specific", planner.swap_candidates())
        sacs = take("checkpoint_based", planner.sac_candidates(probe={}))
        self.state["swap_candidates"] = [{"kind": r["candidate"].label, "path": r["candidate"].paths[0],
                                          "frees_mib": r["frees_mib"], "blockers": r["blockers"]}
                                         for r in swaps + sacs]
        norms = take("operator_specific", planner.norm_candidates())
        self.state["norm_candidates"] = [{"path": r["candidate"].paths[0], "frees_mib": r["frees_mib"],
                                          "blockers": r["blockers"]} for r in norms]
        # capping a convolution's cuDNN workspace: written, measured (ResNet-50 reached 6,061 MiB at
        # 6 GB with layer4 capped, against a 6,378 floor without it) and then never reachable,
        # because nothing put it in the pool
        caps = take("operator_specific", planner.conv_cap_candidates())
        self.state["conv_cap_candidates"] = [{"path": r["candidate"].paths[0], "limit_mib": r["limit_mib"],
                                              "largest_transient_mib": round(r["largest_transient_mib"], 1),
                                              "blockers": r["blockers"]} for r in caps]

        cands_all, audit = [], []
        for family, r in rows_all:
            c = r["candidate"]
            allowed = self.pool_allows(pool, family, c.label)
            audit.append({"action_id": action_id(c), "label": c.label, "paths": list(c.paths),
                          "family": family, "eligible": not r["blockers"],
                          "blockers": list(r["blockers"]), "in_pool": allowed})
            if allowed and not r["blockers"]:
                cands_all.append(c)
        # Keep what the pool held but could not build. A descent that ends with nothing left has
        # two very different reasons to: the peak is irreducible, or the one rewrite that reaches
        # it is ineligible -- and the stop record said only the former. See `blocked_levers`.
        self.blocked_pool = [(r["candidate"], tuple(r["blockers"])) for family, r in rows_all
                             if r["blockers"] and self.pool_allows(pool, family, r["candidate"].label)]
        ids = {"checkpoint_based": set(), "operator_specific": set(), "full": set()}
        for family, r in rows_all:
            aid = action_id(r["candidate"])
            ids[family].add(aid)
            ids["full"].add(aid)
        self.state["pool_audit"] = {
            "pool": pool, "actions": audit,
            "n_by_family": {k: len(v) for k, v in ids.items()},
            "halves_disjoint": not (ids["checkpoint_based"] & ids["operator_specific"]),
            "union_is_full": (ids["checkpoint_based"] | ids["operator_specific"]) == ids["full"]}
        self.state["candidates"] = {"n": len(cands_all), "pool": pool,
                                    "by_kind": dict(sorted(__import__("collections").Counter(
                                        c.label.split(":")[0] for c in cands_all).items()))}
        return cands_all

    def blocked_levers(self, planner, limit: int = 8) -> list:
        """What the pool would have been worth if it could be built, and what stopped it.

        UMA ends holding 104 checkpoint candidates priced at exactly zero, and the price is right:
        its forces head runs a backward inside the forward, so every scope's saved tensors are
        unpacked before the peak and none of them is freed there -- `create_graph` keeps the graph
        for the outer backward. What the stop record did not say is what else the pool held and
        what stood on it: `chunked:4` on `net` prices at 29,777 MiB and is blocked on
        `batch_too_small_or_unknown`, because a batch of molecules is one variable-length atom
        list and not a dense axis `torch.chunk` can split. "No candidate saves eps" makes an
        irreducible peak and an unbuildable lever look the same; naming the lever and its blocker
        turns a dead end into the name of the strategy the library is missing.

        Priced against the program the descent stopped on, so the number is what the rewrite would
        be worth *there* and not on s0.
        """
        best = {}
        for c, blockers in getattr(self, "blocked_pool", ()):
            try:
                v = planner.predict(c.actions)
            except Exception:
                continue
            g = v.get("predicted_saving_mib")
            if not v.get("valid") or not g or g <= 0:
                continue
            # one row per strategy and scope, not one per parameter: chunked:8, :4 and :3 on the
            # same path are the same missing lever three times over, and would fill the report
            key = (c.label.split(":")[0], tuple(c.paths))
            row = {"label": c.label, "paths": list(c.paths),
                   "predicted_saving_mib": round(float(g), 1), "blockers": list(blockers)}
            if key not in best or row["predicted_saving_mib"] > best[key]["predicted_saving_mib"]:
                best[key] = row
        out = sorted(best.values(), key=lambda r: -r["predicted_saving_mib"])
        return out[:limit]

    @staticmethod
    def pool_allows(pool: str, family: str, label: str) -> bool:
        if pool == "full":
            return True
        if pool == "no_output_act_norm":
            return not label.startswith("output_act_norm")
        if pool == "checkpoint_based":
            return family == "checkpoint_based"
        if pool == "operator_specific":
            return family == "operator_specific"
        if pool == "kernel":
            return label.startswith("kernel:")
        raise ValueError(f"pool: {pool}")

    # -- the protocol: one trial ledger, one node gate, one return rule ---------------------

    def peak_bytes(self, measure: dict) -> float:
        """Raw bytes, so the budget comparison is never made on a rounded MiB figure."""
        b = measure.get("peak_bytes")
        return float(b) if b is not None else measure["peak_mib"] * 1024.0 ** 2

    def start_trial(self, program, plan, stage, predicted, duplicate=False) -> dict:
        """One new candidate program submitted for evaluation. Failures consume it too.

        A proposal whose program text this run already evaluated is not new: it reuses that
        evaluation, is recorded as a duplicate, and consumes no trial.
        """
        if not duplicate:
            self.trials += 1
        rec = {"trial": None if duplicate else self.trials, "duplicate": duplicate,
               "stage": stage, "program": program, "plan": plan,
               "predicted": predicted, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "t_elapsed_s": round(time.monotonic() - self.timers.t0, 2)}
        with open(self.predictions, "a") as f:
            f.write(json.dumps({**rec, "phase": "before_measurement"}, default=str) + "\n")
        return rec

    def end_trial(self, rec, outcome, measure=None, contract=None, note=None):
        rec.update({"outcome": outcome, "note": note,
                    "measure": {k: measure[k] for k in ("peak_mib", "peak_bytes", "step_ms", "train_steps")
                                if k in measure} if measure else None,
                    "short_check": None if contract is None else
                    {"passed": contract["passed"], "levels": contract.get("levels"),
                     "steps": contract.get("steps")},
                    "seconds": round(time.monotonic() - self.timers.t0, 2) - rec["t_elapsed_s"]})
        with open(self.trial_log, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        if measure:
            self.observe(rec["program"], measure, trial=rec["trial"], plan=rec["plan"],
                         contract=contract, note=outcome)
        return rec

    def observe(self, program, measure, trial=None, plan=None, contract=None, note=""):
        """Every program this run measured, keyed by program TEXT.

        Two attempts can write the same program under two names; they are one program and the
        return rule must not check or count it twice.
        """
        sha = hashlib.sha256(Path(program).read_bytes()).hexdigest()[:16]
        for o in self.observed:
            if o["sha16"] == sha:
                if contract is not None and o["short_check"] is None:
                    o["short_check"] = contract
                return o
        rec = {"program": program, "sha16": sha, "trial": trial, "note": note, "plan": plan or [],
               "peak_mib": measure["peak_mib"], "peak_bytes": self.peak_bytes(measure),
               "step_ms": measure["step_ms"], "short_check": contract, "long_check": None,
               # wall clock since the run started, so time to the first validated fit can be
               # read off afterwards without re-deriving it from phase totals
               "at_s": round(time.monotonic() - self.timers.t0, 3)}
        self.observed.append(rec)
        return rec

    def make_gate(self, planner, cands_all, gap):
        """The node-selection entry point , or None when the search is ungated."""
        arm = getattr(self.args, "node_rank", "off")
        if arm == "off":
            self.state["node_gate"] = {"arm": "off"}
            return None
        from peaktriage.plan.node_rank import NodeGate
        gate = NodeGate(arm, k=self.args.node_shortlist, rng_seed=self.args.rank_seed)
        with self.timers.span("analysis_planning", "node_ranking"):
            gate.refresh(planner, cands_all, gap, "initial")
            served = gate.serve_next()
        self.state["node_gate"] = gate.state()
        self.log("node_gate", arm=arm, eligible=len(gate.order), served=served,
                 shortlist=self.args.node_shortlist, rank_seed=self.args.rank_seed)
        self.dump_rankings(gate)
        return gate

    def dump_rankings(self, gate):
        for i, snap in enumerate(gate.snapshots):
            f = self.out / f"ranking-{i:02d}.json"
            if not f.exists():
                f.write_text(json.dumps(snap, indent=1, default=str) + "\n")

    def live_cands(self, cands_all, blocked, gate):
        cands = [c for c in cands_all if (c.label, tuple(c.paths)) not in blocked]
        return cands if gate is None else gate.allowed(cands)

    def long_check(self, obs, p0):
        """The seeded check at the model's calibrated horizon, once per program."""
        if obs["long_check"] is not None:
            return obs["long_check"]
        if obs["program"] == p0:
            obs["long_check"] = {"passed": True, "note": "unmodified program", "steps": 0}
            return obs["long_check"]
        tag = Path(obs["program"]).stem
        d = self.out / "final"
        d.mkdir(exist_ok=True)
        t = time.monotonic()
        obs["long_check"] = self.contract(f"final.long.{tag}", obs["program"],
                                          d / f"contract_long_{tag}.json",
                                          self.args.final_contract_steps, sub="long")
        obs["long_check_s"] = round(time.monotonic() - t, 3)
        return obs["long_check"]

    def finalize(self, p0, base_prog):
        """The return rule, identical in every arm.

        Of the programs this run actually measured, return the FASTEST one that fits the budget
        and passes the check at the calibrated horizon. When none does, return the validated
        program with the lowest peak and mark it over-budget. `success_at` is separate: the
        first trial whose program both fits and passes that check, which is not in general the
        one returned.
        """
        a = self.args
        # a program the 10-step check already rejected is not a candidate for the long one: it is
        # known wrong, and spending a horizon-length check on it would only cost time
        feasible = [o for o in self.observed if o["peak_bytes"] <= self.budget_bytes
                    and (o["short_check"] is None or o["short_check"].get("passed"))]
        checked, incomplete = 0, []

        def validate(o):
            nonlocal checked
            if o["long_check"] is not None:
                return o["long_check"]["passed"]
            if o["program"] == p0:
                return self.long_check(o, p0)["passed"]
            if checked >= a.max_long_checks:
                incomplete.append({"program": o["program"], "why": "long_check_budget_exhausted"})
                return None
            checked += 1
            return self.long_check(o, p0)["passed"]

        # 1. the first success, in trial order -- what the search-efficiency figure counts
        success_at, first = None, None
        for o in sorted(feasible, key=lambda o: (o["trial"] if o["trial"] is not None else 0)):
            if validate(o):
                success_at = o["trial"] if o["trial"] is not None else 0
                first = o
                break
        # Time to the first validated fit. The loop validates at the calibrated
        # horizon here, after the search has ended, so the clock reading at this point is the
        # whole run, not the time to the first fit. The answer to "when would this run have
        # stopped had it stopped at its first in-budget program" is that program's own timestamp
        # plus the long check that cleared it -- every earlier trial is already inside at_s.
        first_fit_s = None
        if first is not None:
            first_fit_s = round(first["at_s"] + first.get("long_check_s", 0.0), 3)
        # 2. the returned program: the fastest validated program that fits
        returned = None
        for o in sorted(feasible, key=lambda o: o["step_ms"]):
            if first is not None and o["step_ms"] >= first["step_ms"]:
                returned = first                      # nothing faster is left to check
                break
            if validate(o):
                returned = o
                break
        if returned is None and first is not None:
            returned = first
        over_budget = False
        if returned is None:
            # no feasible program passed: return the validated lowest peak, marked over-budget
            for o in sorted(self.observed, key=lambda o: o["peak_bytes"]):
                if o["short_check"] is not None and not o["short_check"].get("passed"):
                    continue
                if validate(o):
                    returned, over_budget = o, True
                    break
        return {"budget_bytes": self.budget_bytes, "budget_mib": self.budget_bytes / 1024.0 ** 2,
                "rule": "fastest validated program within budget; else the validated lowest peak, "
                        "marked over_budget",
                "base_feasible": bool(self.observed and self.observed[0]["program"] == base_prog
                                      and self.observed[0]["peak_bytes"] <= self.budget_bytes),
                "success_at": success_at, "first_validated_fit_s": first_fit_s,
                "trials_used": self.trials,
                "first_success": first, "returned": returned, "over_budget": over_budget,
                "long_checks_run": checked, "incomplete": incomplete,
                "observed": self.observed}

    # Kinds that change how a value is stored rather than whether it is recomputed. They are
    # the default free-base set when nothing has been measured for this model; with a measurement
    # the set is whatever came out cheap, which is how a strategy added later joins without
    # anyone editing this tuple.
    STORAGE_KINDS = ("output_act_norm", "mask_act", "index_pool")

    def measured_scales(self):
        """Per-(family, strategy) cost scales measured by `plan.measure_cost`, if any.

        The file is per model and per GPU; a scale measured on another device is not used, since
        what a rewrite costs is a property of the machine as much as of the program.
        """
        f = self.shared / "cost.json"
        if not f.exists():
            return None
        blob = json.loads(f.read_text())
        try:
            import torch
            if blob.get("gpu") and blob["gpu"] != torch.cuda.get_device_name():
                return None
        except Exception:
            pass
        fit = blob.get("fit") or {}
        base_ms = blob.get("base_ms") or 0.0
        by_kind = {}
        for c in blob.get("cells", []):
            added = (fit.get("added_ms") or {}).get(c["id"])
            if added is None:
                sc = (fit.get("scale") or {}).get(c["id"])
                added = None if sc is None else sc * c.get("forward_ms", 0.0)
            by_kind.setdefault(c["kind"], {})[c["family"]] = {
                "scale": (fit.get("scale") or {}).get(c["id"]), "added_ms": added,
                "share": None if not base_ms or added is None else added / base_ms}
        return {"by_kind": by_kind, "base_ms": base_ms, "gpu": blob.get("gpu")}

    def free_base_actions(self, d0, records):
        """The storage-form rewrites to put in the base program, and why each one is there.

        `--free-base measured` keeps a family only where a measurement says it is cheap, so the
        set follows the evidence rather than a hand-written list; `kinds` keeps the whole storage
        family unconditionally; `off` restores the pre-measurement behaviour.
        """
        a = self.args
        mode = getattr(a, "free_base", "measured")
        state = {"mode": mode, "kept": [], "rejected": []}
        if mode == "off":
            return [], state
        planner, _ = self.planner(d0, records)
        from peaktriage.plan import family as F
        fams = F.detect(planner.prof, planner.timing)
        idx = F.index(fams)
        scales = self.measured_scales() if mode == "measured" else None
        state["measurement"] = None if scales is None else {"gpu": scales["gpu"], "base_ms": scales["base_ms"]}
        rows = planner.norm_candidates() + planner.swap_candidates()
        actions, groups = [], {}
        for r in rows:
            c = r["candidate"]
            kind = c.label.split(":")[0]
            if kind not in self.STORAGE_KINDS or not self.pool_allows(a.pool, "operator_specific", kind):
                continue
            path = c.paths[0]
            entry = {"path": path, "kind": kind, "frees_mib": r.get("frees_mib"),
                     "blockers": list(r.get("blockers") or [])}
            if r.get("blockers"):
                state["rejected"].append({**entry, "why": "blocked"})
                continue
            fam = idx.get(path)
            fkey = fam.key if fam is not None else f"<solo>{path}"
            if scales is not None:
                got = (scales["by_kind"].get(kind) or {}).get(fkey)
                if got is None or got.get("share") is None:
                    # never measured here: a strategy whose cost is unknown does not get a free
                    # pass, it goes to the search where a measurement will settle it
                    state["rejected"].append({**entry, "family": fkey, "why": "unmeasured"})
                    continue
                # Judged on the share of the step it costs, not on the scale. A scale is per
                # profiled forward millisecond, so a rewrite of something short carries a large
                # one for a small price: CosmoFlow's pooling index scales 4.5 against a 9.1 ms
                # MaxPool and costs 0.6% of the step for 3,960 MiB. A scale threshold throws that
                # away. What makes a rewrite free is what it adds to the step.
                if got["share"] > a.free_base_max_share:
                    state["rejected"].append({**entry, "family": fkey, "why": "not_free",
                                              "share": round(got["share"], 5),
                                              "added_ms": round(got["added_ms"], 2)})
                    continue
                entry.update({"scale": round(got["scale"], 4), "share": round(got["share"], 5),
                              "added_ms": round(got["added_ms"], 2)})
            entry["family"] = fkey
            state["kept"].append(entry)
            groups.setdefault(fkey, []).append(entry)
            actions += [dict(x) for x in c.action_dicts()]
        state["families"] = {k: len(v) for k, v in sorted(groups.items())}
        self._free_groups = groups
        return actions, state

    def largest_passing(self, d1, kernels, actions, steps):
        """Keep the biggest subset of the free-base families the contract accepts.

        Everything passing is the ordinary case and costs one check.  When it does not, dropping
        the whole set would throw away the cheap memory along with the one family that broke it --
        and dropping the kernels too, which the previous code did, throws away a measured speed-up
        for a fault that was never theirs.  So split by family and keep what holds.
        """
        groups = getattr(self, "_free_groups", None)
        if not actions or not groups:
            return actions, [], None
        by_family = {}
        for act in actions:
            fam = next((k for k, v in groups.items() if any(e["path"] == act["path"] for e in v)), "?")
            by_family.setdefault(fam, []).append(act)
        names = sorted(by_family)
        probe = [0]
        full = {}

        def passes(subset):
            if not subset:
                return True
            probe[0] += 1
            acts = [x for n in subset for x in by_family[n]]
            p = self.write_program(f"p1_probe{probe[0]}", kernels, acts)
            got = self.contract(f"s1.free_probe{probe[0]}", p, d1 / f"probe{probe[0]}.json", steps)
            self.log("s1.free_probe", n=probe[0], families=list(subset), passed=got["passed"])
            if list(subset) == names and got["passed"]:
                # the usual case: the whole set holds, and this verdict is the base program's own
                full["contract"] = got
            return got["passed"]

        def keep(subset):
            """Group testing: a passing set is done, a failing singleton is the culprit.

            No merge check between the halves. A rewrite that fails the contract fails on its own
            terms -- a reordered reduction, a state update applied twice -- and the assembled
            program is checked once more anyway, which is where an interaction between two
            families would surface. Re-checking every union on the way down turned a bisection
            into nine probes for eight families, worse than asking about each in turn.
            """
            if not subset or passes(subset):
                return list(subset)
            if len(subset) == 1:
                return []
            mid = len(subset) // 2
            return keep(subset[:mid]) + keep(subset[mid:])

        kept = keep(names)
        dropped = [n for n in names if n not in kept]
        return ([x for n in kept for x in by_family[n]], dropped,
                full.get("contract") if not dropped else None)

    def prepare(self, records):
        """Steps 0 and 1: measure and profile the original, apply the measured-faster kernels,
        check, measure and profile that base program. Returns what both modes plan from."""
        a = self.args
        # 0. original
        d0 = self.out / "s0_original"
        d0.mkdir(exist_ok=True)
        p0 = self.write_program("p0_original", [], [])
        if not (self.measure("s0.measure", p0, d0 / "measure.json") and self.profile("s0.profile", p0, d0)):
            return None
        m0 = json.loads((d0 / "measure.json").read_text())
        if a.budget_pct is not None:
            # the budget as a share of this program's own peak, measured on this device by the
            # same harness that later checks it; the 100% point is then trivially feasible
            a.budget_mib = m0["peak_mib"] * a.budget_pct / 100.0
            self.state["budget_mib"] = a.budget_mib
            self.state["budget_pct"] = a.budget_pct
            self.log("s0.budget", peak_mib=round(m0["peak_mib"], 1), pct=a.budget_pct, budget_mib=round(a.budget_mib, 1))
        if a.budget_above_start_mib is not None:
            # the budget is on the peak above what is allocated when a step starts (parameters,
            # kept gradients, inputs); the flow works on the whole peak, so it is shifted by that
            a.budget_mib = m0["start_mib"] + a.budget_above_start_mib
            self.state["budget_mib"] = a.budget_mib
            self.state["budget_above_start_mib"] = a.budget_above_start_mib
            self.log("s0.budget", start_mib=round(m0["start_mib"], 1), above_start_mib=a.budget_above_start_mib,
                     budget_mib=round(a.budget_mib, 1))
        if self.rng_tree is None:
            # no recorded CUDA RNG draws per module for this model: record them with the tree
            # profiler, otherwise every chunked candidate stays blocked as rng_unknown
            tree = d0 / "tree.json"
            cmd = [sys.executable, "-m", "peaktriage.profile.runner", "--model", p0, "--batch-size", str(self.batch),
                   "--seed", str(self.seed), "--warmup", "3", "--steady-warm", "2", "--steady-steps", "5",
                   "--out", str(tree)]
            # backward hooks do not survive in-place modules (torchvision's ReLU(inplace=True)); RNG
            # draws are counted in forward windows, which the runner keeps without them
            if self.sh("s0.rng_tree", cmd, tree, "profiling", "rng_tree") \
                    or self.sh("s0.rng_tree_no_bwd_hooks", cmd + ["--no-backward-hooks"], tree, "profiling", "rng_tree"):
                self.rng_tree = str(tree)
        self.state["rng_tree"] = self.rng_tree
        if getattr(a, "s0_only", False):
            # the shared start: the eager program measured and profiled once, then linked into
            # every search on it. Nothing is planned, no base is built, no budget is applied.
            # nothing was planned here, so there are no cost-model lookups to report
            self.state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.state["timing"] = self.timers.report()
            self.save()
            return "S0_ONLY"
        pl0, tr0 = self.planner(d0, records)
        decisions = pl0.kernel_decisions()
        free = pl0.free_kernels(decisions)
        self.state["original"] = {
            "program": p0, "measure": m0, "cause": pl0.cause, "phase_ms": (tr0.get("timing") or {}).get("phase_ms"),
            "profile_clean_peak_mib": pl0.prof.clean_peak,
            "kernels": [{"variant": x["record"].variant, "paths": list(x["record"].paths), "gain_mib": x["record"].gain_mib,
                         "extra_ms": x["record"].extra_ms, "correct": x["record"].correct, "decision": x["decision"],
                         "at_peak": x["at_peak"], "modelled": x["modelled"]} for x in decisions],
            "free_applied": [{"variant": x["record"].variant, "paths": list(x["record"].paths)} for x in free["applied"]],
            "free_skipped": [{"variant": x["record"].variant, "paths": list(x["record"].paths), "why": x["why"]}
                             for x in free["skipped"]]}
        self.log("s0.decide", peak_mib=m0["peak_mib"], step_ms=m0["step_ms"], cause=pl0.cause["label"],
                 window=pl0.cause["window"], free=[(x["record"].variant, x["record"].paths) for x in free["applied"]])

        # 1. kernels applied at runtime
        kernels, not_runtime = [], []
        # a pool without kernel substitution has none in its base either: the checkpoint-based
        # arm must not be handed SDPA or a split projection for free
        base_kernels_allowed = self.pool_allows(a.pool, "operator_specific", "kernel:base")
        self.state["base_kernels_allowed"] = base_kernels_allowed
        for x in (free["applied"] if base_kernels_allowed else []):
            r = x["record"]
            if r.variant in RUNTIME_KERNELS:
                kernels += [{"strategy": "kernel_sub", "boundary": p, "variant": r.variant} for p in r.paths]
            else:
                not_runtime.append({"variant": r.variant, "paths": list(r.paths), "why": "no runtime transform"})
        base_prog, base_dir, base_measure = p0, d0, m0
        kstate = {"requested": kernels, "not_runtime": not_runtime}
        # A storage-form rewrite changes WHICH tensor is kept for the backward, not whether it is
        # recomputed, so it costs next to nothing: output-activated normalization measured +2.0%
        # on Enformer for 5,511 MiB, and CosmoFlow's activation mask and pooling index measured
        # +0.3% and -0.4%. They belong in the base program, alongside the measured-faster kernels,
        # for the same reason: put in the stage search they lose a race to a checkpoint that the
        # cost model prices below them, and the checkpoint then frees the same bytes first and
        # they are skipped for good. On Enformer that is exactly what happened -- five candidates
        # worth 4,386 MiB planned, all five skipped as `current_gain=0`, and the run paid recompute
        # for what a storage change would have given away.
        base_actions, free_state = self.free_base_actions(d0, records)
        kstate["free_base"] = free_state
        if kernels or base_actions:
            d1 = self.out / "s1_kernels"
            d1.mkdir(exist_ok=True)
            # kernels and storage rewrites are validated together, but a failure does not throw
            # away both: the largest passing subset of the storage families is kept, and the
            # kernels survive on their own if none of them does
            base_actions, groups_dropped, reuse = self.largest_passing(d1, kernels, base_actions,
                                                                      a.contract_steps)
            free_state["dropped_families"] = groups_dropped
            p1 = self.write_program("p1_kernels", kernels, base_actions)
            kstate["program"] = p1
            # the probe that kept everything checked this very program; re-running it would pay
            # the contract twice for one verdict
            kstate["contract"] = reuse or self.contract("s1.check", p1, d1 / "contract.json",
                                                        a.contract_steps)
            if kstate["contract"]["passed"] and self.measure("s1.measure", p1, d1 / "measure.json") \
                    and self.profile("s1.profile", p1, d1):
                base_prog, base_dir = p1, d1
                base_measure = json.loads((d1 / "measure.json").read_text())
                kstate["measure"] = base_measure
                kstate["applied"] = True
                self.log("s1.free_base", kernels=len(kernels), actions=len(base_actions),
                         peak_mib=round(base_measure["peak_mib"], 1),
                         gain_mib=round(m0["peak_mib"] - base_measure["peak_mib"], 1),
                         added_ms=round(base_measure["step_ms"] - m0["step_ms"], 2))
                # `frees_mib` is what those scopes keep, which is not the same as what the peak
                # is made of. GoogLeNet accepted 55 storage rewrites promising 6,863 MiB and
                # measured 15,219 MiB -- its original peak, to the megabyte. They cost nothing
                # either, but a returned program carrying 55 rewrites that move nothing is not
                # the best method applied where it is needed, and every one of them is validation
                # surface. So the free base is kept on what it measures, not on what it promised.
                base_gain = m0["peak_mib"] - base_measure["peak_mib"]
                # `run` has no --eps-mib/--eps-frac (only `descend` defines them), and reading
                # `a.eps_mib` there raised AttributeError whenever a free base was measured; the
                # threshold falls back to `descend`'s own defaults (64 MiB, 1% of the peak).
                eps_base = max(getattr(a, "eps_mib", 64.0), getattr(a, "eps_frac", 0.01) * m0["peak_mib"])
                if base_actions and base_gain < eps_base:
                    free_state["dropped_no_measured_gain"] = {
                        "actions": len(base_actions), "promised_mib": round(
                            sum(e.get("frees_mib") or 0.0 for e in free_state.get("kept") or []), 1),
                        "measured_gain_mib": round(base_gain, 1), "eps_mib": round(eps_base, 1)}
                    self.log("s1.free_base_dropped", **free_state["dropped_no_measured_gain"])
                    kstate["applied"] = False
            else:
                kstate["applied"] = False
                if base_actions:
                    self.log("s1.free_base_assembly_failed", families=len(base_actions))
                    free_state["dropped_on_assembly"] = True

            if not kstate["applied"]:
                # Never mix a replacement program with the previous program's timings or profile.
                retry_kernels = bool(base_actions and kernels)
                base_prog, base_dir, base_measure = p0, d0, m0
                base_actions = []
                if retry_kernels:
                    dk = self.out / "s1_kernels_only"
                    dk.mkdir(exist_ok=True)
                    pk = self.write_program("p1_kernels_only", kernels, [])
                    kstate["program"] = pk
                    kstate["contract"] = self.contract("s1.check_kernels_only", pk, dk / "contract.json",
                                                       a.contract_steps)
                    if (kstate["contract"]["passed"] and self.measure("s1.measure", pk, dk / "measure.json")
                            and self.profile("s1.profile", pk, dk)):
                        base_prog, base_dir = pk, dk
                        base_measure = json.loads((dk / "measure.json").read_text())
                        kstate["measure"] = base_measure
                        kstate["applied"] = True
                if not kstate["applied"]:
                    kernels = []

        limit = getattr(a, "max_slowdown", None)
        if limit is not None and base_measure["step_ms"] > (1 + limit) * m0["step_ms"]:
            self.log("s1.base_too_slow", step_ms=base_measure["step_ms"])
            base_prog, base_dir, base_measure = p0, d0, m0
            kernels, base_actions = [], []
            kstate["applied"] = False
        self.state["kernels"] = kstate
        applied_paths = {k["boundary"] for k in kernels}
        stage_records = [r for r in records if not any(p in applied_paths for p in r.paths)]
        planner, base_train = self.planner(base_dir, stage_records)
        self.state["base"] = {"program": base_prog, "measure": base_measure, "cause": planner.cause,
                              "profile_clean_peak_mib": planner.prof.clean_peak,
                              "phase_ms": (base_train.get("timing") or {}).get("phase_ms")}
        self.log("s1.base", program=base_prog, peak_mib=base_measure["peak_mib"], step_ms=base_measure["step_ms"],
                 cause=planner.cause["label"], window=planner.cause["window"])

        return p0, m0, base_prog, base_dir, base_measure, kernels, base_actions, planner

    # the flow
    def run(self):
        from peaktriage.plan.lifetime_select import TOL_MIB
        a = self.args
        records = self.kernel_records()

        prepared = self.prepare(records)
        if prepared is None:
            return self.fail("original program could not be measured or profiled")
        if prepared == "S0_ONLY":
            (self.out / "summary.json").write_text(json.dumps(
                {"status": "s0_only", "model": self.model, "seed": self.seed,
                 "timing": self.state["timing"]}, indent=1) + "\n")
            return 0
        p0, m0, base_prog, base_dir, base_measure, kernels, base_actions, planner = prepared
        with self.timers.span("analysis_planning", "candidate_pool"):
            cands_all = self.candidate_pool(planner)
        # the budget in raw bytes, taken from the same measurement the percentage was read off
        self.budget_bytes = (self.peak_bytes(m0) * a.budget_pct / 100.0 if a.budget_pct is not None
                             else a.budget_mib * 1024.0 ** 2)
        self.state["budget_bytes"] = self.budget_bytes
        # the base is the run's first observation: when it already fits, the run is base_feasible
        # and no node, no plan and no trial were needed
        self.observe(base_prog, base_measure, trial=0, note="base",
                     contract=(self.state.get("kernels") or {}).get("contract")
                     if base_prog != p0 else None)
        gate = self.make_gate(planner, cands_all, max(0.0, m0["peak_mib"] - a.budget_mib))

        # 2. stages
        peak0 = m0["peak_mib"]
        plan, blocked = [], set()
        cur_prog, cur_dir, cur_measure = base_prog, base_dir, base_measure
        for k in range(1, a.stages + 1):
            if self.trials >= a.max_trials:
                self.log(f"stage{k}", result="trial_budget_exhausted", trials=self.trials)
                self.state["stage_results"].append({"stage": k, "of": a.stages,
                                                    "result": "trial_budget_exhausted", "attempts": []})
                break
            target = peak0 - max(0.0, peak0 - a.budget_mib) * k / a.stages
            srec = {"stage": k, "of": a.stages, "target_mib": target, "start_peak_mib": cur_measure["peak_mib"],
                    "attempts": []}
            self.state["stage_results"].append(srec)
            if cur_measure["peak_mib"] <= target:
                srec["result"] = "already_meets_target"
                self.log(f"stage{k}", result="already_meets_target", measured=cur_measure["peak_mib"], target=target)
                continue
            target_eff = target
            # a plan is admitted on its estimate, so when the estimate over-predicts, the cheapest
            # plan it ACCEPTS can cost far more than one it puts just over the target. Rather than
            # widen the estimate -- which misses in both directions -- measure a few plans
            # cheapest-first and keep the first that actually fits. The slack is how far over the
            # target a plan may be predicted and still be worth measuring: the largest
            # over-prediction this run has measured, with head-room, since the error grows as more
            # rewrites stack.
            errs = [x["error_mib"] for r in self.state["stage_results"] for x in r.get("attempts", [])
                    if x.get("error_mib") is not None]
            slack = a.shortlist_slack_mib if a.shortlist_slack_mib is not None else \
                max(128.0, 1.5 * max([-e for e in errs] + [0.0]))
            srec["shortlist_slack_mib"] = slack
            look = None if a.no_lookahead else a.budget_mib
            shortlist, best_miss, extended = [], None, False
            if a.shortlist > 1:
                cands = self.live_cands(cands_all, blocked, gate)
                with self.timers.span("analysis_planning", "shortlist"):
                    shortlist = planner.shortlist(target_eff, (), cands, plan, k=a.shortlist, slack=slack,
                                                  budget=None if a.no_lookahead else a.budget_mib)
                srec["shortlist"] = [{"source": r["source"], "predicted_peak_mib": round(r["peak"]),
                                      "cost_ms": round(r["cost_ms"], 1), "covers": r["covers"],
                                      "adds": [(c.label, c.paths[0]) for c in r["members"] if c not in plan],
                                      "drops": [(c.label, c.paths[0]) for c in plan if c not in r["members"]]}
                                     for r in shortlist]
                # what a row drops is as much of its identity as what it adds: without it two rows
                # read as "more members, less time", which is not a thing
                self.log(f"stage{k}.shortlist", slack=round(slack), plans=[
                    {"peak": round(r["peak"]), "ms": round(r["cost_ms"], 1), "covers": r["covers"],
                     "adds": [f"{c.label}@{c.paths[0]}" for c in r["members"] if c not in plan],
                     "drops": [f"{c.label}@{c.paths[0]}" for c in plan if c not in r["members"]]}
                    for r in shortlist])
            # --no-feedback: one plan per stage, taken or left as the estimate made it
            # gate refills cost no measurement, so a gated run may go round more often; the
            # global trial cap and the exhaustion of the ranking are what stop it
            rounds = 1 if a.no_feedback else 1 + (a.retries if a.stages > 1 else a.max_trials) \
                + 3 + max(0, a.shortlist - 1)
            if gate is not None:
                rounds += 2 * (len(gate.order) // max(1, gate.k) + 2)
            for attempt in range(rounds):
                if self.trials >= a.max_trials:
                    srec["attempts"].append({"attempt": attempt, "outcome": "trial_budget_exhausted"})
                    self.log(f"stage{k}.stop", outcome="trial_budget_exhausted", trials=self.trials)
                    break
                cands = self.live_cands(cands_all, blocked, gate)
                # walk the shortlist first, skipping anything a failed contract has since blocked
                while shortlist and any((c.label, tuple(c.paths)) in blocked for c in shortlist[0]["members"]):
                    shortlist.pop(0)
                # The one covering row is the estimate's own pick, and it sits last because it
                # is the dearest. Before paying for it, build on the best row that missed: at 8 GB
                # those measured 8,406 / 8,688 / 8,405 against a 8,192 target, the best of them
                # 213 MiB short at 234.1 ms, while the pick lands 1,532 MiB under budget at 266.6.
                # One cheap addition on top of a near-miss beats a plan that overshoots by a third.
                # If the addition cannot close the gap, the pick is still in the list behind it.
                if (not shortlist or shortlist[0]["covers"]) and best_miss is not None and not extended \
                        and not a.no_feedback:
                    extended = True
                    # the state-transition rule is the same for every program: a near-miss becomes
                    # the base only after the same seeded 10-step check, and only if it actually
                    # lowered the peak. Without this it would be the one program adopted on a
                    # measurement alone.
                    bm_ok = best_miss["measure"]["peak_mib"] < cur_measure["peak_mib"] - TOL_MIB
                    bm_check = self.contract(f"stage{k}.check_best_miss", best_miss["program"],
                                             best_miss["dir"] / "contract.json", a.contract_steps) \
                        if bm_ok else {"passed": False, "note": "did not lower the peak"}
                    if not (bm_ok and bm_check["passed"]):
                        blocked.update((c.label, tuple(c.paths)) for c in best_miss["plan"]
                                       if c not in plan)
                        self.log(f"stage{k}.best_miss_rejected", lowered=bm_ok,
                                 check=bm_check.get("passed"))
                    elif self.profile(f"stage{k}.profile", best_miss["program"], best_miss["dir"]):
                        plan, cur_prog = best_miss["plan"], best_miss["program"]
                        cur_dir, cur_measure = best_miss["dir"], best_miss["measure"]
                        # lower the aim by what the model got WRONG, not by what the plan missed
                        # by: the shortlist row above was predicted 8,698 and measured 8,688, so
                        # the estimate needs no correction and asking for 7,696 would only buy
                        # another overshoot. Where it does under-predict, this is the correction.
                        target_eff = target - max(0.0, best_miss["measure"]["peak_mib"] - best_miss["predicted"])
                        self.log(f"stage{k}.adopt_best_miss", measured=round(cur_measure["peak_mib"]),
                                 step_ms=round(cur_measure["step_ms"], 1), target_eff=round(target_eff))
                    best_miss = None
                    with self.timers.span("analysis_planning", "stage"):
                        st = planner.stage(target_eff, cands, (), plan, {"stage": k}, budget=look)
                elif shortlist:
                    row = shortlist.pop(0)
                    with self.timers.span("analysis_planning", "describe"):
                        st = planner.describe(target_eff, (), plan, row["members"],
                                              f"shortlist:{row['source']}", label={"stage": k})
                else:
                    with self.timers.span("analysis_planning", "stage"):
                        st = planner.stage(target_eff, cands, (), plan, {"stage": k}, budget=look)
                new_plan = st.pop("members")
                att = {"attempt": attempt, "target_eff_mib": target_eff, **{x: st[x] for x in (
                    "rule", "added", "replaced", "plan", "added_ms", "plan_ms", "predicted_peak_mib", "binding",
                    "by_phase_mib", "assumptions", "meets", "tried")}}
                srec["attempts"].append(att)
                if new_plan == plan:
                    # nothing legal came out of the scopes served so far: read the next batch of
                    # the ranking and plan again. No measurement was taken, so no trial is spent.
                    if gate is not None and gate.pending():
                        with self.timers.span("analysis_planning", "node_ranking"):
                            served = gate.serve_next()
                        att["outcome"] = "no_proposal:next_shortlist_batch"
                        att["served_scopes"] = served
                        self.state["node_gate"] = gate.state()
                        self.log(f"stage{k}.gate", served=served, pending=len(gate.pending()))
                        continue
                    att["outcome"] = "nothing_to_add"
                    if gate is not None:
                        att["gate_exhausted"] = True
                    self.log(f"stage{k}.plan", attempt=attempt, rule=st["rule"], outcome="nothing_to_add")
                    break
                self.log(f"stage{k}.plan", attempt=attempt, rule=st["rule"], target_eff=round(target_eff),
                         added=[(x["label"], x["paths"][0]) for x in st["added"]],
                         replaced=[(x["label"], x["paths"][0]) for x in st["replaced"]],
                         predicted=round(st["predicted_peak_mib"]), est_added_ms=round(st["added_ms"], 1))

                # the same additions, predicted from the current (rewritten) program's profile
                additions = [c for c in new_plan if c not in plan]
                if cur_dir is base_dir:
                    att["second_prediction"] = {"note": "current program is the base; same prediction"}
                elif any(c not in new_plan for c in plan):
                    att["second_prediction"] = {"note": "the stage rewrites an already rewritten scope again"}
                else:
                    cp, _ = self.load_profile(cur_dir)
                    acts = [x for c in additions for x in c.action_dicts()]
                    pr = cp.predict(acts)
                    att["second_prediction"] = ({"predicted_peak_mib": pr["predicted_peak_mib"],
                                                 "binding": pr["binding"]} if pr["valid"]
                                                else {"note": "invalid", "problems": pr["problems"][:4]})

                name = f"p{k + 1}_stage{k}" + (f"_try{attempt}" if attempt else "")
                dk = self.out / f"s{k + 1}_stage{k}" / (f"try{attempt}")
                dk.mkdir(parents=True, exist_ok=True)
                actions = [x for c in new_plan for x in c.action_dicts()]
                actions = base_actions + [
                    {"kind": x["kind"], "path": x["path"],
                     **({"chunks": x["chunks"]} if x["kind"] == "chunked" else {}),
                     **({"save_set": x["save_set"]} if "save_set" in x else {}),
                     **({"plan": x["plan"]} if "plan" in x else {}),
                     **({"limit_mib": x["limit_mib"]} if "limit_mib" in x else {})}
                    for x in actions if not any(x["path"] == b["path"] and x["kind"] == b["kind"] for b in base_actions)]
                # the runtime takes kind and path only; `keep` is the model's business
                prog = self.write_program(name, kernels, actions)
                att["program"] = prog
                psha = hashlib.sha256(Path(prog).read_bytes()).hexdigest()[:16]
                prev = self.by_sha.get(psha)
                if prev is not None:
                    # the same program text, proposed again: hand this attempt the earlier
                    # measurement and check instead of paying for them twice
                    att["duplicate_of"] = prev["program"]
                    # Reuse the original directory. StepCache checks each input and output.
                    dk = Path(prev["dir"])
                    self.log(f"stage{k}.duplicate_program", of=prev["program"], sha=psha)
                self.by_sha.setdefault(psha, {"program": prog, "dir": str(dk)})
                # one new candidate program = one trial, whatever becomes of it
                trec = self.start_trial(prog, [c.row() for c in new_plan], k,
                                        {"predicted_peak_mib": st["predicted_peak_mib"],
                                         # added_ms is this step's addition to the plan already
                                         # held; plan_ms is the whole plan's estimated cost over
                                         # the base, which is what a measured step time can be
                                         # compared against
                                         "added_ms": st["added_ms"], "plan_ms": st["plan_ms"],
                                         "base_step_ms": base_measure["step_ms"],
                                         "base_peak_mib": base_measure["peak_mib"],
                                         "target_eff_mib": target_eff, "stage_target_mib": target,
                                         "final_budget_mib": a.budget_mib, "binding": st["binding"],
                                         "n_members": len(new_plan),
                                         "families": sorted({c.label.split(":")[0] for c in new_plan}),
                                         "second_prediction": att.get("second_prediction")},
                                        duplicate=prev is not None)
                att["trial"] = trec["trial"]
                # a shortlist row that does not fit the budget is dropped whatever its gradients
                # look like, and the contract costs three times what the measurement does (26 s
                # against 8). So measure first and only pay for correctness on a row we would keep.
                if shortlist:
                    if not self.measure(f"stage{k}.measure", prog, dk / "measure.json"):
                        att["outcome"] = "measure_failed"
                        self.end_trial(trec, "measure_failed")
                        break
                    peek = json.loads((dk / "measure.json").read_text())
                    if peek["peak_mib"] > target:
                        att.update({"measure": peek, "outcome": "shortlist_misses_target",
                                    "error_mib": peek["peak_mib"] - st["predicted_peak_mib"]})
                        self.end_trial(trec, "shortlist_misses_target", measure=peek)
                        if best_miss is None or peek["peak_mib"] < best_miss["measure"]["peak_mib"]:
                            best_miss = {"plan": new_plan, "program": prog, "dir": dk, "measure": peek,
                                         "predicted": st["predicted_peak_mib"]}
                        self.log(f"stage{k}.shortlist_miss", measured=round(peek["peak_mib"]),
                                 predicted=round(st["predicted_peak_mib"]), target=round(target),
                                 step_ms=round(peek["step_ms"], 1),
                                 adds=[(x["label"], x["paths"][0]) for x in st["added"]])
                        continue
                att["contract"] = self.contract(f"stage{k}.check", prog, dk / "contract.json", a.contract_steps)
                if not att["contract"]["passed"] and a.no_feedback:
                    # the failed plan is dropped and nothing is learned from it: no member is
                    # isolated, nothing is blocked, the stage is not planned again
                    att["outcome"] = "contract_failed"
                    self.end_trial(trec, "contract_failed", contract=att["contract"])
                    self.log(f"stage{k}.contract_failed", replan=False)
                    break
                if not att["contract"]["passed"]:
                    culprits = []
                    for c in additions:
                        one = [x for x in plan if x in new_plan and not x.conflicts(c)] + [c]
                        acts1 = base_actions + [
                            {"kind": x[0], "path": x[1], **({"chunks": x[2]} if x[0] == "chunked" else {})}
                            for m in one for x in m.actions]
                        tag = f"{c.label.replace(':', '')}_{c.paths[0].replace('.', '_')}"
                        p1 = self.write_program(f"{name}_alone_{tag}", kernels, acts1)
                        r1 = self.contract(f"stage{k}.check_alone", p1, dk / f"contract_alone_{tag}.json", 5, sub="isolate")
                        if not r1["passed"]:
                            culprits.append((c.label, tuple(c.paths)))
                    culprits = culprits or [(c.label, tuple(c.paths)) for c in additions]
                    blocked.update(culprits)
                    att["outcome"] = "contract_failed"
                    att["blocked"] = [list(x) for x in culprits]
                    self.end_trial(trec, "contract_failed", contract=att["contract"])
                    self.log(f"stage{k}.blocked", members=culprits)
                    continue
                if not self.measure(f"stage{k}.measure", prog, dk / "measure.json"):
                    att["outcome"] = "measure_failed"
                    self.end_trial(trec, "measure_failed", contract=att["contract"])
                    break
                meas = json.loads((dk / "measure.json").read_text())
                # a shortlist row that reaches here already measured within the target, above
                if not self.profile(f"stage{k}.profile", prog, dk):
                    att["outcome"] = "profile_failed"
                    self.end_trial(trec, "profile_failed", measure=meas, contract=att["contract"])
                    break
                with self.timers.span("analysis_planning", "reprofile"):
                    pl_k, tr_k = self.planner(dk, [])
                att.update({"measure": meas, "cause_after": pl_k.cause,
                            "phase_ms": (tr_k.get("timing") or {}).get("phase_ms"),
                            "error_mib": meas["peak_mib"] - st["predicted_peak_mib"],
                            "measured_added_ms_vs_base": meas["step_ms"] - base_measure["step_ms"],
                            "measured_added_ms_vs_previous": meas["step_ms"] - cur_measure["step_ms"]})
                self.log(f"stage{k}.result", measured=round(meas["peak_mib"]), predicted=round(st["predicted_peak_mib"]),
                         step_ms=round(meas["step_ms"], 1), est_added_ms=round(st["added_ms"], 1),
                         measured_added_ms=round(meas["step_ms"] - cur_measure["step_ms"], 1),
                         cause_after=pl_k.cause["label"], window_after=pl_k.cause["window"])
                if meas["peak_mib"] >= cur_measure["peak_mib"] - TOL_MIB and cur_prog != prog:
                    # measured no lower than what we already have: the effect model was wrong
                    # about these members, so they are blocked and the base does not move
                    att["outcome"] = "no_improvement"
                    self.end_trial(trec, "no_improvement", measure=meas, contract=att["contract"])
                    if not a.no_feedback:
                        blocked.update((c.label, tuple(c.paths)) for c in additions)
                    att["blocked"] = [[c.label, list(c.paths)] for c in additions]
                    self.log(f"stage{k}.no_improvement", measured=round(meas["peak_mib"]),
                             current=round(cur_measure["peak_mib"]),
                             blocked=[(c.label, c.paths[0]) for c in additions])
                    if a.no_feedback:
                        break
                    continue
                plan, cur_prog, cur_dir, cur_measure = new_plan, prog, dk, meas
                # an accepted rewrite changes the profile, so the ranking is read again from it;
                # scopes already served stay served, as the protocol fixes for every arm
                if gate is not None:
                    with self.timers.span("analysis_planning", "node_ranking"):
                        gate.refresh(pl_k, cands_all, max(0.0, meas["peak_mib"] - a.budget_mib),
                                     f"after_accept:stage{k}.attempt{attempt}")
                    self.dump_rankings(gate)
                    self.state["node_gate"] = gate.state()
                if meas["peak_mib"] <= target:
                    att["outcome"] = "meets_target"
                    self.end_trial(trec, "meets_target", measure=meas, contract=att["contract"])
                    break
                att["outcome"] = "misses_target"
                self.end_trial(trec, "misses_target", measure=meas, contract=att["contract"])
                # `retries` bounds how long one stage keeps trying before the next stage takes
                # over. A single-stage run has no next stage, so bounding it the same way would
                # hand that arm a smaller allowance than the others for no reason; there the
                # global trial cap is the bound (the single_stage arm).
                miss_limit = a.retries if a.stages > 1 else a.max_trials
                if a.no_feedback or sum(1 for x in srec["attempts"]
                                        if x.get("outcome") == "misses_target") > miss_limit:
                    break
                target_eff = target_eff - (meas["peak_mib"] - target)
            srec["result"] = srec["attempts"][-1].get("outcome") if srec["attempts"] else "no_attempt"
            srec["end_peak_mib"] = cur_measure["peak_mib"]
            srec["plan"] = [c.row() for c in plan]
            self.save()

        # 3. what the run returns, under the rule every arm shares
        dF = self.out / "final"
        dF.mkdir(exist_ok=True)
        ret = self.finalize(p0, base_prog)
        self.state["return_rule"] = ret
        returned = ret["returned"]
        if returned is None:
            return self.fail("no program cleared final validation within the check limit")
        fin = {"program": returned["program"], "unchanged": returned["program"] == p0,
               "measure": {"peak_mib": returned["peak_mib"],
                           "peak_bytes": returned["peak_bytes"],
                           "step_ms": returned["step_ms"]},
               "plan": returned["plan"],
               "last_stage_program": cur_prog, "last_stage_measure": cur_measure,
               "meets_budget": bool(returned) and not ret["over_budget"],
               "over_budget": ret["over_budget"], "success_at": ret["success_at"],
               "first_validated_fit_s": ret["first_validated_fit_s"],
               "base_feasible": ret["base_feasible"], "trials_used": ret["trials_used"],
               "contract_long": returned["long_check"]}
        if self.measure("final.control", p0, dF / "control_measure.json"):
            fin["control_after"] = json.loads((dF / "control_measure.json").read_text())
        self.state["final"] = fin
        self.state["timing"] = self.timers.report()
        self.state["train_steps"] = self.train_steps
        self.state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.state["cost_model"] = self.cost_model_report() or self.state.get("cost_model")
        (self.out / "summary.json").write_text(json.dumps({
            "model": self.model, "batch_size": self.batch, "seed": self.seed, "arm": self.arm_label(),
            "budget_mib": a.budget_mib, "budget_bytes": self.budget_bytes,
            "eager": {"peak_mib": m0["peak_mib"], "peak_bytes": self.peak_bytes(m0),
                      "step_ms": m0["step_ms"]},
            "base": {"program": base_prog, "peak_mib": base_measure["peak_mib"],
                     "step_ms": base_measure["step_ms"]},
            "status": "completed", "final": fin, "return_rule": ret,
            "timing": self.state["timing"], "train_steps": self.train_steps,
            "node_gate": self.state.get("node_gate"), "pool": a.pool,
        }, indent=1, default=str) + "\n")
        self.log("final", peak_mib=round(fin["measure"]["peak_mib"]), step_ms=round(fin["measure"]["step_ms"], 1),
                 meets_budget=fin["meets_budget"], success_at=ret["success_at"], trials=ret["trials_used"],
                 contract_long=(fin.get("contract_long") or {}).get("passed"))
        return 0

    def arm_label(self) -> str:
        a = self.args
        bits = [f"pool={a.pool}", f"select={a.select}", f"predict={a.predict}", f"stages={a.stages}",
                f"node_rank={getattr(a, 'node_rank', 'off')}"]
        if a.no_lookahead:
            bits.append("no_lookahead")
        if a.no_feedback:
            bits.append("no_failure_feedback")
        if getattr(a, "flat_scopes", False):
            bits.append("flat_scopes")
        return ",".join(bits)

    def _actions(self, base_actions, plan):
        acts = [x for c in plan for x in c.action_dicts()]
        return base_actions + [
            {"kind": x["kind"], "path": x["path"],
             **({"chunks": x["chunks"]} if x["kind"] == "chunked" else {}),
             **({"save_set": x["save_set"]} if "save_set" in x else {}),
             **({"plan": x["plan"]} if "plan" in x else {}),
             **({"limit_mib": x["limit_mib"]} if "limit_mib" in x else {})}
            for x in acts if not any(x["path"] == b["path"] and x["kind"] == b["kind"] for b in base_actions)]

    def _isolate(self, tag, kernels, base_actions, plan, new_plan, additions, dk):
        """Which of `additions` fail the check on their own in the retained plan context."""
        culprits = []
        for c in additions:
            one = [x for x in plan if x in new_plan and not x.conflicts(c)] + [c]
            p1 = self.write_program(f"{tag}_alone_{c.label.replace(':', '')}_{c.paths[0].replace('.', '_')}",
                                    kernels, self._actions(base_actions, one))
            r1 = self.contract(f"{tag}.check_alone", p1, dk / f"contract_alone_{c.paths[0].replace('.', '_')}.json",
                               5, sub="isolate")
            if not r1["passed"]:
                culprits.append((c.label, tuple(c.paths)))
        return culprits or [(c.label, tuple(c.paths)) for c in additions]

    def descend(self):
        """The budget-free loop (`optimize` without a budget): from the base program, repeatedly
        take the candidate with the largest predicted saving per estimated millisecond, build the
        program, measure it, keep it if it saves at least eps and passes the check, re-profile, and
        re-plan from what was kept. Stops when nothing is predicted to save eps (S1; S2 when the
        peak is within eps of the recompute floor), the best step costs more than the cap (S3),
        several proposals in a row were rejected (S4), or the trial or time limit is hit (S5).
        Every kept program is a rung of the memory-time ladder."""
        from peaktriage.plan.lifetime_select import TOL_MIB
        a = self.args
        records = self.kernel_records()
        prepared = self.prepare(records)
        if prepared is None:
            return self.fail("original program could not be measured or profiled")
        if prepared == "S0_ONLY":
            # the original measured and profiled, nothing planned: what family detection and the
            # cost measurement read before a descent on this model can be planned at all
            return 0
        p0, m0, base_prog, base_dir, base_measure, kernels, base_actions, planner = prepared
        cands_all = self.candidate_pool(planner)
        floor = planner.prof.recompute_floor()
        floors = [{"trial": None, **{k2: v for k2, v in floor.items() if k2 != "event"}}]
        # A rung's target also scales with the headroom the recompute floor leaves, because a
        # fraction of the original peak is the wrong yardstick for how far there is to go: 1% of
        # MobileNet-V2's 20,563 MiB is 206, a rung ends at the first candidate that clears it, and
        # the ladder that reaches 6,091 MiB is 21 rungs long against a trial budget that also pays
        # for skips and rejections -- the run stopped at 9,725. Asking each rung for 5% of
        # (peak - floor) reaches the same 6,091 in 12, and on the eight models measured offline
        # five reach
        # exactly the same predicted peak in about 40% fewer rungs while two give up 224 and 359
        # MiB. At 10% the losses grow to 939, so 5% is where it sits.
        head = max(m0["peak_mib"] - floor["floor_mib"], 0.0)
        eps = max(a.eps_mib, a.eps_frac * m0["peak_mib"],
                  getattr(a, "eps_headroom_frac", 0.0) * head)
        rungs = []
        self.state.update({"mode": "descend", "eps_mib": eps, "eps_headroom_mib": round(
            getattr(a, "eps_headroom_frac", 0.0) * head, 1), "floor": floor, "rungs": rungs,
            "trials": [], "stop": None})
        rungs.append({"rung": 0, "program": base_prog, "measure": base_measure, "plan": [], "kernels": kernels,
                      "base_actions": base_actions, "trial": None,
                      "contract": (self.state.get("kernels") or {}).get("contract") if base_prog != p0
                      else {"passed": True, "note": "unmodified program"},
                      "headroom_mib": base_measure["peak_mib"] - floor["floor_mib"]})
        ladder0 = planner.descend(cands_all, (), (), eps, a.cost_cap_ms_per_gib, a.max_rungs)
        self.state["predicted_ladder"] = {"stop": ladder0["stop"], "rungs": [
            {"peak": round(r["peak"], 1), "gain_mib": round(r["gain_mib"], 1), "added_ms": round(r["added_ms"], 2),
             "added": [(c.label, c.paths[0]) for c in r["added"]], "dropped": [(c.label, c.paths[0]) for c in r["dropped"]]}
            for r in ladder0["rungs"]]}
        self.log("descend.plan", eps=round(eps), floor=round(floor["floor_mib"]), predicted_rungs=len(ladder0["rungs"]),
                 stop=ladder0["stop"], ladder=[(round(r["peak"]), round(r["added_ms"], 1),
                                                 [f"{c.label}@{c.paths[0]}" for c in r["added"]]) for r in ladder0["rungs"]])
        plan, blocked, rejections, trials = [], set(), 0, 0
        measured_plans, repeats = {}, 0   # plan signature -> the rung that already measured it
        unkept = []                       # measured, not a rung, and never contract-checked
        blocked_kinds, recent_kinds = set(), []
        blocked_families, masked = set(), set()
        from peaktriage.plan import family as F
        fam_index = F.index(F.detect(planner.prof, planner.timing))
        self.state["families"] = sorted({f.key for f in fam_index.values()})

        def cell(c):
            """(strategy, family) of a candidate: what a verdict about it really concerns.

            A rejection at `blocks.6` is a rejection at every block like it. ClimaX proved that
            the expensive way -- six consecutive trials on blocks.6, blocks.2 and blocks.0, each
            measuring the identical 339 MiB against a promised 430, each blocked on its own exact
            path, and the run stopped on the rejection count with 1,871 MiB still to give.
            """
            fam = fam_index.get(c.paths[0]) if len(c.paths) == 1 else None
            return None if fam is None else (c.label.split(":")[0], fam.key)

        cur_prog, cur_dir, cur_measure = base_prog, base_dir, base_measure
        t_start = time.time()
        stop = None
        backtracks = 0
        best = None        # the lowest-peak rung: a backtrack moves the current program away

        def shut_out_count(member, current):
            """Candidates this member makes unreachable: nested with it, and otherwise free."""
            return sum(1 for c in cands_all
                       if c not in current and c is not member and c.conflicts(member)
                       and (c.label, tuple(c.paths)) not in blocked
                       and (c.label, tuple(c.paths)) not in masked
                       and c.label.split(":")[0] not in blocked_kinds
                       and cell(c) not in blocked_families)

        def shutting_out(current):
            """The member holding the most candidates down, if any is."""
            ranked = [(shut_out_count(m, current), m.cost_ms, m) for m in current]
            ranked = [t for t in ranked if t[0] > 0]
            return max(ranked, key=lambda t: (t[0], t[1]))[2] if ranked else None

        def reject(keys, additions, model_wrong=False, semantic=False):
            """Block the rejected members, and what a verdict about them also settles.

            A `semantic` rejection -- the contract said the program computes something else --
            is about the strategy at that scope, not about the parameter it was given. SAM
            chunked four attention scopes, failed L2 on 294 gradients, and the isolation blocked
            `chunked:2` at those paths; the next two trials proposed `chunked:3` and `chunked:4`
            on the same scopes and failed the same way, because a different chunk count cannot
            make a reordered reduction match. So a semantic failure blocks the strategy at the
            family, whatever its parameter.

            A measurement that merely disagreed with the prediction blocks only what was tried,
            plus the congruent siblings a measurement speaks for.
            """
            nonlocal rejections
            blocked.update(keys)
            if semantic:
                # A scope the contract just refused is refused inside any candidate that carries
                # it. `blocked` holds (label, paths) tuples, so blocking `checkpoint@net` left
                # `checkpoint_depth1:2` over `[head, net]` untouched -- UMA proposed it as its
                # very next trial, on the scope that had failed seconds earlier, and spent a
                # rejection discovering the same thing. Whatever the label, if a culprit scope is
                # in the set, the set fails for the same reason.
                culprits = {p for c in additions for p in c.paths if p}
                also = [c for c in cands_all
                        if (c.label, tuple(c.paths)) not in blocked
                        and any(p in culprits for p in c.paths)]
                blocked.update((c.label, tuple(c.paths)) for c in also)
                if also:
                    self.log("descend.scope_blocked", scopes=sorted(culprits),
                             withdrew=len(also))
            for c in additions:
                cl = cell(c)
                if cl is None:
                    continue
                if semantic:
                    blocked_families.add(cl)
                    self.log("descend.family_blocked", kind=cl[0], family=cl[1], why="contract")
                else:
                    blocked.update((c.label, (p,)) for p in fam_index[c.paths[0]].members)
            rejections += 1
            # `model_wrong` also carries "the program would not run": both are statements that
            # this kind does not work on this program, as against this scope being a poor place
            # for it, and both deserve the same two-in-a-row escalation.
            kinds = {c.label.split(":")[0] for c in additions} if model_wrong else set()
            recent_kinds.append(kinds)
            if len(recent_kinds) >= 2 and len(kinds) == 1 and recent_kinds[-2] == kinds:
                kind = next(iter(kinds))
                if kind not in blocked_kinds:
                    blocked_kinds.add(kind)
                    self.log("descend.kind_blocked", kind=kind, after_rejections=rejections)

        while True:
            if trials >= a.max_trials:
                stop = "max_trials"; break
            if (time.time() - t_start) / 60.0 > a.max_minutes:
                stop = "max_minutes"; break
            if rejections >= a.max_rejections:
                stop = "consecutive_rejections"; break
            cands = [c for c in cands_all if (c.label, tuple(c.paths)) not in blocked
                     and (c.label, tuple(c.paths)) not in masked
                     and c.label.split(":")[0] not in blocked_kinds
                     and cell(c) not in blocked_families]
            lad = planner.descend(cands, (), plan, eps, a.cost_cap_ms_per_gib, 1, measured_peak=cur_measure["peak_mib"])
            if not lad["rungs"]:
                stop = lad["stop"]
                # the floor bounds recomputation only; a chunked rung can sit below it, and then the
                # descent simply ran out of candidates rather than reaching the floor
                # only when the program really is sitting on its own floor: below it is not
                # "reached", it is a floor that no longer applies and a stop that owes an
                # explanation
                # The floor is what recomputation cannot remove, and chunking is not
                # recomputation -- the comment below the original said so and the rule ignored
                # it. On SimMIM that stopped a run at 6,015 MiB with chunked candidates still in
                # the pool, on the floor of a program a backtrack had just made worse.
                under_floor_left = any(c.label.split(":")[0] in UNDER_FLOOR_KINDS for c in cands)
                if stop == "no_candidate_saves_eps" and not under_floor_left \
                        and 0.0 <= cur_measure["peak_mib"] - floor["floor_mib"] < eps:
                    stop = "floor_reached"
                self.state["stop_detail"] = lad.get("next")
                victim = shutting_out(plan) if stop == "no_candidate_saves_eps" else None
                if victim is not None and backtracks < a.max_backtracks and trials < a.max_trials:
                    # Out of candidates because one coarse member is standing on all of them.
                    # `_merge` will replace a member only with something that covers it or with a
                    # children/depth decomposition, so a single finer rewrite inside it can never
                    # take its place: SimMIM took chunked:4 at 7,180 MiB, could add one checkpoint
                    # after it, and stopped at 3,900 where the run without it walked down to
                    # 3,029. The ladder is a set of validated programs, not a chain, so nothing
                    # already measured is lost by going back and trying the inside instead.
                    backtracks += 1
                    plan = [c for c in plan if c is not victim]
                    blocked.add((victim.label, tuple(victim.paths)))
                    masked.clear()
                    tag = f"backtrack{backtracks}"
                    prog = self.write_program(f"b{backtracks}_{tag}", kernels,
                                              self._actions(base_actions, plan))
                    dk = self.out / tag
                    dk.mkdir(parents=True, exist_ok=True)
                    if not (self.measure_profile(f"{tag}.measure_profile", prog, dk)
                            and (dk / "measure.json").exists()):
                        self.log(f"{tag}.result", outcome="measure_failed"); break
                    cur_measure = json.loads((dk / "measure.json").read_text())
                    cur_prog, cur_dir = prog, dk
                    self.state.setdefault("backtracks", []).append(
                        {"n": backtracks, "dropped": victim.row(), "shut_out": shut_out_count(victim, plan),
                         "peak_mib": cur_measure["peak_mib"], "program": prog})
                    self.log("descend.backtrack", n=backtracks, dropped=f"{victim.label}@{victim.paths[0]}",
                             peak=round(cur_measure["peak_mib"]), rungs_kept=len(rungs))
                    stop = None
                    continue
                break
            r = lad["rungs"][0]
            new_plan = r["members"]
            additions = [c for c in new_plan if c not in plan]
            # cross-check on the current program's own profile before paying for a measurement:
            # the additions alone, applied to what runs now, must also be predicted to save eps
            second = None
            if cur_dir is not base_dir and not any(c not in new_plan for c in plan):
                second = self.current_saving(cur_dir, cur_prog, additions, eps)
                if second is not None and second < eps:
                    skips = self.state.setdefault("skipped_by_current_profile", [])
                    skips.append({"added": [(c.label, c.paths[0]) for c in additions], "base_gain_mib": r["gain_mib"],
                                  "current_profile_gain_mib": second})
                    # Masked, not refuted: the bytes this would free are already gone because
                    # something in the plan freed them first. That is a fact about the plan, and
                    # the plan changes. Blocking it for the run is how Enformer lost all five of
                    # its output-activated normalizations -- 4,386 MiB planned, every one skipped
                    # after a checkpoint on the same scope got there first, and never reconsidered
                    # even though the checkpoint pays recompute for what the substitution gives
                    # away. Cleared whenever an accepted rung replaces a member.
                    masked.update((c.label, tuple(c.paths)) for c in additions)
                    self.log("descend.skip", added=[(c.label, c.paths[0]) for c in additions],
                             base_gain=round(r["gain_mib"]), current_gain=round(second))
                    # Re-ranking on the profile of the program that runs was tried here and taken
                    # out again. The reasoning was sound -- s0 keeps offering the scopes that used
                    # to hold the peak -- and a replay of the stalled plan showed MobileNet-V2's
                    # stalled program still held a six-rung ladder down to 7,735 MiB. But it never
                    # once fired across nine measured runs, because the case it rescues stopped
                    # happening: the rung target on headroom removed MobileNet-V2's twelve skips
                    # outright, and every other run now stops within a few hundred MiB of its own
                    # recompute floor (ClimaX and SAM at or below it), so the current profile has
                    # no rung left to offer either. ResNet-50, with 1,132 MiB still above its
                    # floor, is the only place worth asking again.
                    if len(skips) >= 12:
                        stop = "current_profile_disagrees"; break
                    continue
            # A plan is a set, and the ladder revisits sets: MobileNet-V2 spent 11 trials on 5
            # distinct programs, measuring 17,425 / 12,661 / 6,212 MiB three times each as a
            # backtrack unwound a coarse member and the search walked back to it. The
            # measurement is the expensive part of a trial and its answer cannot have changed,
            # so reuse it and let the loop look elsewhere.
            sig = frozenset((c.label, tuple(c.paths)) for c in new_plan)
            if sig in measured_plans:
                repeats += 1
                self.log("descend.already_measured", repeats=repeats, **measured_plans[sig])
                masked.update((c.label, tuple(c.paths)) for c in additions)
                if repeats >= 6:
                    stop = "ladder_repeats"; break
                continue
            trials += 1
            k = len(rungs)
            tag = f"trial{trials}"
            prog = self.write_program(f"r{k}_{tag}", kernels, self._actions(base_actions, new_plan))
            dk = self.out / tag
            dk.mkdir(parents=True, exist_ok=True)
            trial = {"trial": trials, "rung_candidate": k, "added": [c.row() for c in r["added"]],
                     "current_profile_gain_mib": second,
                     "dropped": [c.row() for c in r["dropped"]], "plan": [c.row() for c in new_plan], "program": prog,
                     "predicted_peak_mib": r["peak"], "predicted_gain_mib": r["gain_mib"], "predicted_added_ms": r["added_ms"],
                     "start_peak_mib": cur_measure["peak_mib"]}
            self.state["trials"].append(trial)
            self.log(f"{tag}.plan", rung=k, predicted=round(r["peak"]), gain=round(r["gain_mib"]), est_ms=round(r["added_ms"], 1),
                     added=[(c.label, c.paths[0]) for c in r["added"]], dropped=[(c.label, c.paths[0]) for c in r["dropped"]])
            keys = [(c.label, tuple(c.paths)) for c in additions]
            if not (self.measure_profile(f"{tag}.measure_profile", prog, dk) and (dk / "measure.json").exists()):
                # A program that will not build or run is a defect of the strategy at that scope,
                # never of the parameter it was given, so it blocks the family -- and two in a row
                # of one kind block the kind. UMA spent every one of its six rejections on `sac`,
                # each failing inside the same selective-recompute dispatch, and stopped having
                # never measured a plain checkpoint: 104 of its 581 candidates were checkpoints
                # and not one of them was tried.
                trial["outcome"] = "measure_failed"
                reject(keys, additions, model_wrong=True, semantic=True)
                self.log(f"{tag}.result", outcome="measure_failed"); continue
            meas = json.loads((dk / "measure.json").read_text())
            measured_plans[sig] = {"trial": trials, "peak_mib": round(meas["peak_mib"], 1),
                                   "step_ms": round(meas["step_ms"], 1)}
            gain = cur_measure["peak_mib"] - meas["peak_mib"]
            trial.update({"measure": meas, "measured_gain_mib": gain, "error_mib": meas["peak_mib"] - r["peak"],
                          "measured_added_ms": meas["step_ms"] - cur_measure["step_ms"],
                          "slowdown": meas["step_ms"] / m0["step_ms"]})
            if a.max_slowdown is not None and trial["slowdown"] > 1.0 + a.max_slowdown:
                trial["outcome"] = "too_slow"; reject(keys, additions)
                self.log(f"{tag}.result", outcome="too_slow", slowdown=round(trial["slowdown"], 3)); continue
            if gain < eps:
                trial["outcome"] = "no_measured_gain"
                # `gain` is measured against the rung this trial started from, so a program can be
                # the lowest peak the run has seen and still not be a step forward from where the
                # ladder happens to stand. That makes it a bad rung and not a bad answer, and the
                # two were decided together: SimMIM's v6 run measured 3,704 MiB here and returned
                # 3,900. Set it aside; the contract has not run on it yet, so it is judged once,
                # after the descent, and only if it is still the best thing the run found.
                unkept.append({"peak_mib": meas["peak_mib"], "measure": meas, "program": prog,
                               "dir": dk, "plan": list(new_plan), "trial": trials,
                               "predicted_peak_mib": r["peak"]})
                reject(keys, additions, model_wrong=(second is None or second >= eps) and gain < 0.25 * r["gain_mib"])
                self.log(f"{tag}.result", outcome="no_measured_gain", measured=round(meas["peak_mib"]), gain=round(gain)); continue
            trial["contract"] = self.contract(f"{tag}.check", prog, dk / "contract.json", a.contract_steps)
            if not trial["contract"]["passed"] and all("run-to-run difference" in (d or "") for l, v, d in trial["contract"]["levels"] if v == "fail"):
                # a verdict decided at the reference's own noise is taken once more: the noise
                # is re-measured, and a program that passed 100 steps yesterday should not be
                # lost to one borderline draw (ClimaX, selective checkpoint of var_agg)
                again = self.contract(f"{tag}.check_again", prog, dk / "contract_again.json", a.contract_steps)
                trial["contract_first"] = trial["contract"]
                trial["contract"] = again
                self.log(f"{tag}.check_again", passed=again["passed"])
            if not trial["contract"]["passed"]:
                culprits = self._isolate(f"r{k}_{tag}", kernels, base_actions, plan, new_plan, additions, dk)
                reject(culprits, [c for c in additions if (c.label, tuple(c.paths)) in set(culprits)] or additions,
                       semantic=True)
                trial["outcome"] = "contract_failed"; trial["blocked"] = [list(x) for x in culprits]
                self.log(f"{tag}.result", outcome="contract_failed", blocked=culprits); continue
            pl_k, tr_k = self.planner(dk, [])
            # the recompute floor is a property of the program, and the program just changed:
            # every rewrite that stops keeping a tensor moves it. Read once from the original, it
            # goes stale immediately -- CosmoFlow stopped at 15,594 MiB reporting `floor_reached`
            # against a floor of 26,484 it had passed three trials earlier, 10,890 MiB below its
            # own stopping rule.
            floor = pl_k.prof.recompute_floor()
            floors.append({"trial": trials, **{k2: v for k2, v in floor.items() if k2 != "event"}})
            trial.update({"outcome": "accepted", "cause_after": pl_k.cause, "floor_mib": floor["floor_mib"],
                          "phase_ms": (tr_k.get("timing") or {}).get("phase_ms")})
            if r["dropped"]:
                # a member was replaced, so what the plan frees is not what it freed: whatever
                # was masked by the old member deserves to be proposed again
                masked.clear()
            plan, cur_prog, cur_dir, cur_measure = new_plan, prog, dk, meas
            rejections = 0
            recent_kinds.clear()
            rungs.append({"rung": k, "program": prog, "measure": meas, "plan": [c.row() for c in plan], "trial": trials,
                          "predicted_peak_mib": r["peak"], "contract": trial["contract"],
                          "headroom_mib": meas["peak_mib"] - floor["floor_mib"], "slowdown": trial["slowdown"]})
            # lowest peak, and on a tie the quicker step -- the objective's own order. Comparing
            # the peak alone let a backtrack that rediscovered the same peak replace the rung that
            # found it first: ClimaX kept 18,055.84 MiB at 1,043.4 ms and returned the same
            # 18,055.84 at 1,052.9.
            if best is None or ((meas["peak_mib"], meas["step_ms"])
                                < (best["measure"]["peak_mib"], best["measure"]["step_ms"])):
                best = {"rung": k, "program": prog, "dir": dk, "measure": meas, "plan": list(plan),
                        "floor": floor}
            self.log(f"{tag}.result", outcome="accepted", rung=k, measured=round(meas["peak_mib"]), predicted=round(r["peak"]),
                     step_ms=round(meas["step_ms"], 1), slowdown=round(trial["slowdown"], 3),
                     headroom=round(meas["peak_mib"] - floor["floor_mib"]), cause_after=pl_k.cause["label"])
            self.save()
        # A backtrack deliberately leaves the current program worse than one already measured, to
        # look inside a member that was shutting out every candidate. When that search ends, the
        # run's answer is the best rung it holds, not wherever the last exploration stopped:
        # SimMIM backtracked twice, kept a 3,900 MiB rung, and reported 6,015.
        if best is not None and ((best["measure"]["peak_mib"], best["measure"]["step_ms"])
                                 < (cur_measure["peak_mib"], cur_measure["step_ms"])):
            self.log("descend.return_best", rung=best["rung"],
                     peak=round(best["measure"]["peak_mib"]),
                     step_ms=round(best["measure"]["step_ms"], 1),
                     instead_of=round(cur_measure["peak_mib"]),
                     instead_of_ms=round(cur_measure["step_ms"], 1))
            self.state["returned_best_rung"] = best["rung"]
            plan = best["plan"]
            cur_prog, cur_dir, cur_measure, floor = (best["program"], best["dir"],
                                                     best["measure"], best["floor"])
        # Then the programs that were measured and set aside for not being a step forward. The
        # margin is the absolute eps, not the rung target: a rung has to be worth the next
        # measurement, an answer only has to be better than the alternative by more than the
        # measurement can tell apart. At most a couple are checked, best first, and the first one
        # that passes wins -- SimMIM returned 3,900 MiB holding a measured 3,704.
        for cand in sorted((u for u in unkept
                            if u["peak_mib"] < cur_measure["peak_mib"] - a.eps_mib),
                           key=lambda u: u["peak_mib"])[:2]:
            con = self.contract(f"unkept{cand['trial']}.check", cand["program"],
                                cand["dir"] / "contract.json", a.contract_steps)
            self.state.setdefault("unkept_checked", []).append(
                {"trial": cand["trial"], "peak_mib": round(cand["peak_mib"], 1),
                 "passed": con["passed"], "instead_of": round(cur_measure["peak_mib"], 1)})
            self.log("descend.unkept_checked", trial=cand["trial"],
                     peak=round(cand["peak_mib"]), passed=con["passed"],
                     instead_of=round(cur_measure["peak_mib"]))
            if not con["passed"]:
                continue
            pl_u, _ = self.planner(cand["dir"], [])
            rungs.append({"rung": len(rungs), "program": cand["program"], "measure": cand["measure"],
                          "plan": [c.row() for c in cand["plan"]], "trial": cand["trial"],
                          "predicted_peak_mib": cand["predicted_peak_mib"], "contract": con,
                          "headroom_mib": cand["peak_mib"] - floor["floor_mib"],
                          "slowdown": cand["measure"]["step_ms"] / m0["step_ms"],
                          "from": "unkept"})
            plan = cand["plan"]
            cur_prog, cur_dir, cur_measure = cand["program"], cand["dir"], cand["measure"]
            floor = pl_u.prof.recompute_floor()
            self.state["returned_unkept_trial"] = cand["trial"]
            break
        levers = self.blocked_levers(planner)
        self.state["stop"] = {"condition": stop, "trials": trials, "rejections": rejections, "rungs": len(rungs),
                              "blocked_levers": levers,
                              "blocked_kinds": sorted(blocked_kinds),
                              "blocked_families": sorted(f"{k}@{f}" for k, f in blocked_families),
                              "floor_mib": floor["floor_mib"], "floor_history": floors,
                              "masked": len(masked), "backtracks": backtracks,
                              "peak_mib": cur_measure["peak_mib"], "headroom_mib": cur_measure["peak_mib"] - floor["floor_mib"],
                              "minutes": round((time.time() - t_start) / 60.0, 1)}
        self.log("descend.stop", **self.state["stop"])
        if levers:
            # the pool's best unbuildable rewrite, which is what to extend the library with
            self.log("descend.blocked_levers",
                     best=[(x["label"], x["paths"][0], x["predicted_saving_mib"], x["blockers"])
                           for x in levers[:3]])

        # The free base was cheap, not free, and by the bottom of the ladder a recompute may have
        # taken over the very bytes it was buying. Enformer finished at the same 15,985 MiB as the
        # run without it and paid the storage rewrites' 20 ms on top, because the checkpoints that
        # followed discard those activations anyway. So once the descent has stopped, offer the
        # program the same peak without them: one measurement, kept only if the peak holds and the
        # step is quicker, and checked like any other returned program.
        covered = [x for x in base_actions
                   if any(x["path"] != q and x["path"].startswith(q + ".")
                          for c in plan for q in c.paths if q)]
        if covered and getattr(a, "free_base_cleanup", True):
            keep = [x for x in base_actions if x not in covered]
            dC = self.out / "cleanup"
            dC.mkdir(parents=True, exist_ok=True)
            progC = self.write_program("c0_cleanup", kernels, self._actions(keep, plan))
            rec = {"dropped": len(covered), "kept": len(keep), "program": progC,
                   "before": {"peak_mib": cur_measure["peak_mib"], "step_ms": cur_measure["step_ms"]}}
            if self.measure_profile("cleanup.measure_profile", progC, dC) and (dC / "measure.json").exists():
                mC = json.loads((dC / "measure.json").read_text())
                rec["after"] = {"peak_mib": mC["peak_mib"], "step_ms": mC["step_ms"]}
                better = (mC["peak_mib"] <= cur_measure["peak_mib"] + TOL_MIB
                          and mC["step_ms"] < cur_measure["step_ms"])
                rec["taken"] = bool(better)
                if better:
                    con = self.contract("cleanup.check", progC, dC / "contract.json", a.contract_steps)
                    rec["contract"] = con
                    rec["taken"] = bool(con["passed"])
                    if con["passed"]:
                        base_actions, cur_prog, cur_dir, cur_measure = keep, progC, dC, mC
                        rungs.append({"rung": len(rungs), "program": progC, "measure": mC,
                                      "plan": [c.row() for c in plan], "trial": None,
                                      "contract": con, "note": "free base cleaned of covered members",
                                      "headroom_mib": mC["peak_mib"] - floor["floor_mib"]})
            self.state["free_base_cleanup"] = rec
            self.log("descend.cleanup", **{k: v for k, v in rec.items() if k != "contract"})

        # final: the long seeded check on the kept rungs, and the original re-measured for drift
        dF = self.out / "final"
        dF.mkdir(exist_ok=True)
        chosen_rungs = set()
        # The rung the run returns: after return_best or an unkept pick that is not the last rung
        # explored. `final` used to check rungs[-1] and report its verdict for the returned program
        # (Enformer BF16 returned rung 6 at 9,951 MiB while the long check ran on rung 16).
        eligible = [rg for rg in rungs if a.max_slowdown is None or
                    rg["measure"]["step_ms"] <= (1 + a.max_slowdown) * m0["step_ms"]]
        if not eligible:
            return self.fail("no program satisfied the slowdown limit")
        returned = next((rg for rg in reversed(eligible) if rg["program"] == cur_prog), None)
        if returned is None:
            # A backtrack is exploratory and has no associated check.
            returned = min(eligible, key=lambda rg: (rg["measure"]["peak_mib"], rg["measure"]["step_ms"]))
        if a.long_check == "budgets":
            # the last rung, and for each budget (percent of the eager peak) the first rung under it
            chosen_rungs.add(returned["rung"])
            for pct in a.long_check_budgets or []:
                under = [rg for rg in rungs if rg["measure"]["peak_mib"] <= m0["peak_mib"] * pct / 100.0]
                if under:
                    chosen_rungs.add(max(under, key=lambda rg: rg["measure"]["peak_mib"])["rung"])
        for rg in rungs:
            if rg["program"] == p0 or a.long_check == "none" or (a.long_check == "final" and rg is not returned) \
                    or (a.long_check == "budgets" and rg["rung"] not in chosen_rungs):
                continue
            rg["contract_long"] = self.contract(f"final.check_r{rg['rung']}", rg["program"],
                                                dF / f"contract_long_r{rg['rung']}.json", a.final_contract_steps,
                                                sub="long")
        if returned["program"] != p0 and a.long_check != "none" and not returned["contract_long"]["passed"]:
            self.state["rejected_final"] = returned["program"]
            for alt in sorted(eligible, key=lambda rg: (rg["measure"]["peak_mib"], rg["measure"]["step_ms"])):
                if alt["program"] == p0 or alt is returned:
                    continue
                if "contract_long" not in alt:
                    alt["contract_long"] = self.contract(f"final.check_r{alt['rung']}", alt["program"],
                                                        dF / f"contract_long_r{alt['rung']}.json",
                                                        a.final_contract_steps, sub="long")
                if alt["contract_long"]["passed"]:
                    returned = alt
                    break
            else:
                return self.fail("no rewritten program passed the full check")
        cur_measure = returned["measure"]
        fin = {"program": returned["program"], "unchanged": returned["program"] == p0,
               "measure": cur_measure, "plan": returned["plan"], "rungs": len(rungs),
               "contract_long": returned.get("contract_long")}
        if self.measure("final.control", p0, dF / "control_measure.json"):
            fin["control_after"] = json.loads((dF / "control_measure.json").read_text())
        self.state["final"] = fin
        self.state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.state["cost_model"] = self.cost_model_report() or self.state.get("cost_model")
        self.log("final", rungs=len(rungs), peak_mib=round(cur_measure["peak_mib"]), step_ms=round(cur_measure["step_ms"], 1),
                 stop=stop, long_checks=[(rg["rung"], (rg.get("contract_long") or {}).get("passed")) for rg in rungs])
        return 0

    def fail(self, why):
        self.state["error"] = why
        self.log("error", why=why)
        return 1


def main(argv=None, *, fresh_baseline=False):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", allow_abbrev=False)
    d = sub.add_parser("descend", allow_abbrev=False, help="the budget-free loop: descend the memory-time ladder until nothing is left")
    for p in (r, d):
        p.add_argument("--name", required=True, help="what to call this model in the logs")
        p.add_argument("--original", required=True, help="the model file")
        p.add_argument("--batch-size", type=int, required=True)
        p.add_argument("--out-dir", required=True)
        p.add_argument("--no-cache", action="store_true", help="repeat measurements and reference checks")
        p.add_argument("--shared-dir", default=None,
                       help="where cost.json and tolerance.json are (default: --out-dir)")
    d.add_argument("--eps-mib", type=float, default=64.0, help="a rung must save at least max(eps-mib, eps-frac x peak)")
    d.add_argument("--eps-frac", type=float, default=0.01)
    d.add_argument("--eps-headroom-frac", type=float, default=0.05,
                   help="a rung must also save this fraction of (peak - recompute floor); 0 disables")
    d.add_argument("--cost-cap-ms-per-gib", type=float, default=None, help="S3: stop when the best step costs more per GiB saved")
    d.add_argument("--max-slowdown", type=float, default=None, help="reject a rung slower than (1 + this) x eager")
    d.add_argument("--max-trials", type=int, default=16)
    d.add_argument("--max-rejections", type=int, default=6, help="S4: consecutive rejected proposals")
    d.add_argument("--max-rungs", type=int, default=32)
    d.add_argument("--max-minutes", type=float, default=120.0)
    d.add_argument("--long-check", choices=["all", "final", "budgets", "none"], default="all",
                   help="which kept rungs get the seeded check at the calibrated horizon: every rung, the last, "
                        "the last plus the first rung under each --long-check-budgets percentage, or none")
    d.add_argument("--long-check-budgets", type=float, nargs="*", default=None,
                   help="with --long-check budgets: budgets as percentages of the eager peak")
    budget = r.add_mutually_exclusive_group(required=True)
    budget.add_argument("--budget-mib", type=float)
    budget.add_argument("--budget-above-start-mib", type=float,
                        help="budget on the step peak minus the memory allocated when the step starts")
    budget.add_argument("--budget-pct", type=float,
                        help="budget as a percentage of the original program's peak as measured by this run")
    r.add_argument("--stages", type=int, default=4)
    r.add_argument("--contract-steps", type=int, default=None, help="default: min(20, the model's L4 horizon)")
    r.add_argument("--final-contract-steps", type=int, default=None, help="default: the model's L4 horizon")
    r.add_argument("--measure-steps", type=int, default=10)
    r.add_argument("--call-ms", type=float, default=1.0)
    r.add_argument("--chunks", type=int, nargs="*", default=[2, 3, 4, 8])
    r.add_argument("--retries", type=int, default=1)
    r.add_argument("--no-lookahead", action="store_true",
                   help="rank each stage by its own added time, not by the time to reach the budget")
    r.add_argument("--shortlist", type=int, default=1,
                   help="how many plans a stage measures before choosing; 1 trusts the estimate")
    r.add_argument("--shortlist-slack-mib", type=float, default=None,
                   help="how far over the target a plan may be predicted and still be measured; "
                        "default: 1.5x the largest over-prediction this run has measured, floor 128")
    r.add_argument("--norm-base", action="store_true",
                   help="alias for --free-base kinds")
    r.add_argument("--free-base", choices=["measured", "kinds", "off"], default="measured",
                   help="storage-form rewrites (output-activated normalization, activation mask, "
                        "pooling index) go into the base program before any recompute is planned. "
                        "measured: only where plan.measure_cost found the family cheap on "
                        "this GPU; kinds: every eligible one; off: none, as before the measurement")
    r.add_argument("--cost-model", choices=["measured", "off"], default="measured",
                   help="price a rewrite by what plan.measure_cost measured for its family "
                        "on this GPU, falling back to COST_SCALE where nothing was measured; "
                        "off charges COST_SCALE everywhere, as before")
    r.add_argument("--max-backtracks", type=int, default=2,
                   help="times the descent may drop a coarse plan member that is shutting out "
                        "every remaining candidate and continue from inside it instead")
    r.add_argument("--envelope", choices=["measured", "off"], default="measured",
                   help="widen L2's per-parameter floor by what a valid alternative "
                        "implementation of the same gradients was measured to differ by "
                        "(tolerance.json in the shared folder); off keeps the reference's "
                        "own repeat as the only floor")
    r.add_argument("--no-free-base-cleanup", dest="free_base_cleanup", action="store_false",
                   help="keep every free-base member to the end, even where a recompute has taken "
                        "over the bytes it was buying")
    r.add_argument("--free-base-max-share", type=float, default=0.02,
                   help="share of the measured step time a storage-form family may add and still "
                        "count as free; the three we have measure 2.0%, 0.3% and -0.4%")
    r.add_argument("--pool", choices=POOL_CHOICES, default="full",
                   help="strategy pool: full; checkpoint_based (checkpoint, chunked, their "
                        "composites, selective checkpointing); operator_specific (kernel substitution, "
                        "output-activated normalization, activation mask, pooling index, convolution "
                        "workspace cap); no_output_act_norm; kernel")
    r.add_argument("--seed", type=int, default=SEED,
                   help="the run's seed: initial weights, inputs, training RNG, profiling and the "
                        "seeded check all take it")
    r.add_argument("--max-trials", type=int, default=8,
                   help="global cap on new candidate programs evaluated; a failed measurement, an OOM "
                        "and a failed check each consume one")
    r.add_argument("--s0-only", action="store_true",
                   help="measure and profile the eager program and stop")
    r.add_argument("--max-long-checks", type=int, default=4,
                   help="how many programs the return rule may check at the calibrated horizon")
    r.add_argument("--node-rank", choices=["off", "full_score", "no_time", "random_order"], default="off",
                   help="put the node ranking in front of strategy matching, so a stage may "
                        "only plan on the scopes the ranking has served. `off` is the system as it ships")
    r.add_argument("--node-shortlist", type=int, default=4,
                   help="how many new eligible scopes the ranking serves at a time")
    r.add_argument("--rank-seed", type=int, default=0,
                   help="the random_order arm's own generator; it never touches the training RNG")
    r.add_argument("--select", choices=["least_time", "memory_first"], default="least_time",
                   help="plan selection (ablation): the cover search, or one greedy pass by "
                        "predicted saving with no time term and no look-ahead")
    r.add_argument("--predict", choices=["lifetime", "additive"], default="lifetime",
                   help="peak predictor (ablation): the combined live-memory curve, or the "
                        "base peak minus the sum of each member's own saving")
    r.add_argument("--no-failure-feedback", "--no-feedback", dest="no_feedback", action="store_true",
                   help="ablation: no failure-driven replanning -- no retry with a tightened "
                        "target after a miss, no member isolation and no replanning after a failed check. "
                        "The check still runs and a wrong program is still rejected; each stage takes or "
                        "leaves one plan")
    r.add_argument("--short-gate", choices=["L3", "L4"], default="L3",
                   help="the highest level a trial's own check must reach. L3 leaves the seeded "
                        "trajectory to the final check on the returned program, which is where "
                        "the recorded stress suite says its detections are anyway")
    r.add_argument("--flat-scopes", action="store_true",
                   help="ablation: no parent-child refinement and no sibling grouping -- the grouped "
                        "candidates are withheld, overlapping scopes are incompatible rather than "
                        "replaceable, and the cover search builds no sibling stacks")
    r.add_argument("--l2-envelope", type=float, default=None,
                   help="accept an L2 failure whose scale-relative error is at most this (the model's measured "
                        "float-equivalence envelope); recorded as within_envelope")
    # the descent shares the flow's measurement, planning and checking options
    for name, kw in (("--contract-steps", dict(type=int, default=None)), ("--final-contract-steps", dict(type=int, default=None)),
                     ("--measure-steps", dict(type=int, default=10)), ("--call-ms", dict(type=float, default=1.0)),
                     ("--chunks", dict(type=int, nargs="*", default=[2, 3, 4, 8])), ("--norm-base", dict(action="store_true")),
                     ("--free-base", dict(choices=["measured", "kinds", "off"], default="measured")),
                     ("--free-base-max-share", dict(type=float, default=0.02)),
                     ("--max-backtracks", dict(type=int, default=2)),
                     ("--no-free-base-cleanup", dict(dest="free_base_cleanup", action="store_false")),
                     ("--envelope", dict(choices=["measured", "off"], default="measured")),
                     ("--s0-only", dict(action="store_true")),
                     ("--cost-model", dict(choices=["measured", "off"], default="measured")),
                     ("--pool", dict(choices=POOL_CHOICES, default="full")), ("--seed", dict(type=int, default=SEED)),
                     ("--select", dict(choices=["least_time", "memory_first"], default="least_time")),
                     ("--predict", dict(choices=["lifetime", "additive"], default="lifetime")),
                     ("--short-gate", dict(choices=["L3", "L4"], default="L3")),
                     ("--l2-envelope", dict(type=float, default=None))):
        d.add_argument(name, **kw)
    d.set_defaults(budget_mib=None, budget_above_start_mib=None, budget_pct=None, stages=0, retries=0,
                   no_lookahead=False, shortlist=1, shortlist_slack_mib=None, no_feedback=False,
                   node_rank="off", node_shortlist=4, rank_seed=0, max_long_checks=4, s0_only=False,
                   flat_scopes=False)
    args = ap.parse_args(argv)
    args.fresh_baseline = fresh_baseline
    for name in ("batch_size", "measure_steps", "contract_steps", "final_contract_steps", "budget_pct", "budget_mib"):
        value = getattr(args, name, None)
        if value is not None and not value > 0:
            ap.error(f"--{name.replace('_', '-')} must be positive")
    if args.max_trials < 0:
        ap.error("--max-trials must be nonnegative")
    if args.cmd == "descend":
        if args.max_slowdown is not None and not args.max_slowdown >= 0:
            ap.error("--max-slowdown must be nonnegative")
        return Flow(args).descend()
    return Flow(args).run()


if __name__ == "__main__":
    raise SystemExit(main())
