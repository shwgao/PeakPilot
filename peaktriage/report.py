"""One web page that shows how a search went: every program it tried, what filled the memory during
a training step of each, and the execution tree with what each module holds.

    python -m peaktriage report runs/my_model/lowest

It reads the records the search left behind. It needs no GPU, no PyTorch and no network, and the page
is a single file that opens in any browser.
"""

import ast
import json
import math
import re
from bisect import bisect_left, bisect_right
from pathlib import Path

MIB = 1024.0 ** 2
SEGMENT = "_checkpoint_wrapped_module"
POINTS = 480                            # points per memory curve; each is the highest value in its slice
FORWARD, BACKWARD, RECOMPUTE, OPTIMIZER = range(4)
KEPT = ("accepted", "meets_target", "misses_target")


def plain(path: str) -> str:
    return ".".join(p for p in path.split(".") if p != SEGMENT)


# -- one recorded step -------------------------------------------------------------------

class Step:
    """The memory of one recorded training step, by kind and by module.

    Each block belongs to one kind, read from when it lived:
      kept       allocated in the forward pass and still there when the backward pass begins
      gradients  allocated in the backward pass and still there when it ends
      temporary  everything else that is allocated during the step
      state      what was there before: weights, optimizer state, inputs

    `start_mib` is what the same program held at the start of a step when it was measured. The recording
    follows the measurement in one process, and the first model is sometimes still in memory then.
    `rewritten` names the modules that are computed again in the backward pass.
    """

    def __init__(self, record: dict, start_mib=None, rewritten=()):
        phases = {p["name"]: (p["t_in_us"], p["t_out_us"]) for p in record["phases"]}
        self.t_backward, self.t_end = phases["backward"]
        events = [e for e in record["events"] if e[0] in ("alloc", "free_completed")]
        self.times = [e[3] for e in events]
        n = len(events)

        blocks, open_ = [], {}          # [size, i_alloc, i_free, t_alloc, t_free]
        self.live, now = [], record["baseline_bytes"] if start_mib is None else start_mib * MIB
        for i, (action, address, size, t, *_) in enumerate(events):
            now += size if action == "alloc" else -size
            self.live.append(now / MIB)
            if action == "alloc":
                open_[address] = len(blocks)
                blocks.append([size / MIB, i, n, t, math.inf])
            elif address in open_:
                b = blocks[open_.pop(address)]
                b[2], b[4] = i, t
        self.top = max(range(n), key=self.live.__getitem__)

        change = {k: [0.0] * (n + 1) for k in ("kept", "gradients", "temporary")}
        self.kept_blocks = []
        for b in blocks:
            size, i, j, t0, t1 = b
            kind = ("kept" if t0 < self.t_backward <= t1 else
                    "gradients" if self.t_backward <= t0 < self.t_end <= t1 else "temporary")
            change[kind][i] += size
            change[kind][j] -= size
            if kind == "kept":
                self.kept_blocks.append(b)
        self.kinds = {}
        for kind, d in change.items():
            total, row = 0.0, []
            for x in d[:n]:
                total += x
                row.append(total)
            self.kinds[kind] = row
        self.kinds["state"] = [v - sum(self.kinds[k][i] for k in change) for i, v in enumerate(self.live)]

        # the wrapper stands for the module it wraps, so its inner call is not a node of its own
        calls = [c for c in record["calls"] if c["path"].split(".")[-1] != SEGMENT]
        self.calls = sorted(((c["t_in_us"], c["t_out_us"], plain(c["path"]), c["name"])
                             for c in calls if c["phase"] in ("forward", "loss")), key=lambda c: (c[0], -c[1]))
        self.recomputes = sorted((c["t_in_us"], c["t_out_us"], plain(c["path"]), plain(c["path"].rsplit("." + SEGMENT, 1)[0]))
                                 for c in record["calls"] if c["phase"] == "backward")
        # when the backward pass first reads what a module saved, and when the module saved it
        self.unpacks = sorted((r["unpack_us"], r["t_us"], plain(r["scope"] or ""))
                              for r in record["saved"] if r.get("unpack_us"))
        # A rewritten module without modules inside leaves no trace of its own in the backward pass.
        # Backward runs in reverse, so its turn is between the modules around it.
        seen = [u[2] for u in self.unpacks] + [r[2] for r in self.recomputes]
        entered = {c[2]: c[0] for c in reversed(self.calls)}
        self.silent = [(entered[p], p) for p in rewritten
                       if p in entered and not any(s == p or s.startswith(p + ".") for s in seen)]
        self.entered = entered
        self.forward_ms = (record.get("timing") or {}).get("forward_ms") or {}

    def tree(self) -> list:
        """Modules in the order they run, as [path, class, parent row, forward ms]."""
        rows, seen, stack = [], {}, []
        for t0, t1, path, name in self.calls:
            while stack and stack[-1][0] < t1:
                stack.pop()
            if path not in seen:
                seen[path] = len(rows)
                rows.append([path, name, seen[stack[-1][1]] if stack else -1, self.forward_ms.get(path)])
            stack.append((t1, path))
        return rows

    def per_module(self, nodes: dict) -> dict:
        """[MiB kept, of that still held at the peak, temporary MiB] for each module, children included.

        `nodes` maps the paths of the original's tree to rows. A module the original does not have
        counts for the nearest one above it that it does have.
        """
        out = {}
        for size, i, j, t, _ in self.kept_blocks:
            inside = [c for c in self.calls if c[0] <= t <= c[1]]
            paths = {known(c[2], nodes) for c in inside}
            held = size if i <= self.top < j else 0.0
            for p in paths:
                row = out.setdefault(p, [0.0, 0.0, 0.0])
                row[0] += size
                row[1] += held
        for t0, t1, path, _ in self.calls:
            if path not in nodes:
                continue
            i, j = bisect_left(self.times, t0), bisect_right(self.times, t1)
            if j <= i:
                continue
            before = self.live[i - 1] if i else self.live[0]
            row = out.setdefault(path, [0.0, 0.0, 0.0])
            row[2] = max(row[2], max(self.live[i:j]) - max(before, self.live[j - 1]))
        return {nodes[p]: [round(v, 1) for v in row] for p, row in out.items() if max(row) >= 0.05}

    def running(self, t: float) -> tuple:
        """(what the step was doing, module) at one moment."""
        if t < self.t_backward:
            inside = [c for c in self.calls if c[0] <= t <= c[1]]
            return FORWARD, min(inside, key=lambda c: c[1] - c[0])[2] if inside else ""
        if t > self.t_end:
            return OPTIMIZER, ""
        done = self.recomputes[:bisect_right(self.recomputes, (t, math.inf))]
        inside = [c for c in done[-40:] if t <= c[1]]
        if inside:
            return RECOMPUTE, min(inside, key=lambda c: c[1] - c[0])[2]
        k = bisect_right(self.unpacks, (t, math.inf))
        # (when, position in the forward pass, module) of the last sign of life, and of the next one
        last = max(self.unpacks[k - 1] if k else (0, math.inf, ""),
                   max(((c[1], self.entered.get(c[3], math.inf), c[3]) for c in done[-40:]), default=(0, 0, "")))
        coming = self.unpacks[k][1] if k < len(self.unpacks) else -math.inf
        between = [m for m in self.silent if coming < m[0] < last[1]]
        return BACKWARD, max(between)[1] if between else last[2]

    def curve(self, nodes: dict) -> dict:
        """The step in POINTS slices, at a position from 0 to 1 that gives each phase a fixed width."""
        a, b, n = bisect_left(self.times, self.t_backward), bisect_right(self.times, self.t_end), len(self.times)
        parts = [(0, a, 0.0, 0.5), (a, b, 0.5, 0.45), (b, n, 0.95, 0.05)]
        out = {k: [] for k in ("x", "state", "gradients", "kept", "temporary", "doing", "module")}
        for first, last, x0, width in parts:
            count = last - first
            slices = min(count, max(1, round(POINTS * width)))
            for s in range(slices):
                i = max(range(first + s * count // slices, first + (s + 1) * count // slices),
                        key=self.live.__getitem__)
                out["x"].append(round(x0 + width * (i - first) / count, 4))
                for k in self.kinds:
                    out[k].append(round(max(0.0, self.kinds[k][i])))
                doing, path = self.running(self.times[i])
                out["doing"].append(doing)
                out["module"].append(nodes.get(known(path, nodes), 0))
                if i == self.top:
                    out["peak"] = len(out["x"]) - 1
        return out


def known(path: str, nodes: dict) -> str:
    while path and path not in nodes:
        path = path.rpartition(".")[0]
    return path


# -- the search --------------------------------------------------------------------------

def rewrite_name(action: dict) -> str:
    kind = action["kind"]
    return f"chunked:{action['chunks']}" if kind == "chunked" else kind


def rewrites(program: Path) -> list:
    """[name, module path] of every rewrite in a generated program, read without running it."""
    out = []
    for node in ast.parse(program.read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("_PT_KERNELS", "_PT_ACTIONS"):
            for a in ast.literal_eval(node.value):
                out.append([a["variant"], a["boundary"]] if "variant" in a else [rewrite_name(a), a["path"]])
    return out


def changes(rows) -> list:
    return [[rewrite_name(a), a["path"]] for c in rows or [] for a in c.get("actions") or []]


def attempts(flow: dict) -> list:
    """Every program the search measured, in order, before anything is read from disk."""
    out = [{"kind": "original", "program": flow["original"]["program"], "measure": flow["original"]["measure"]}]
    if flow.get("base"):
        out.append({"kind": "base", "program": flow["base"]["program"], "measure": flow["base"]["measure"]})
    if flow.get("mode") == "descend":
        trials = {t["trial"]: t for t in flow.get("trials") or []}
        backtracks = {b["n"]: b for b in flow.get("backtracks") or []}
        for entry in flow["log"]:
            trial = re.fullmatch(r"trial(\d+)\.plan", entry["step"])
            if trial and int(trial[1]) in trials:
                out.append({"kind": "trial", **trials[int(trial[1])]})
            elif entry["step"] == "descend.backtrack" and entry.get("n") in backtracks:
                b = backtracks[entry["n"]]
                out.append({"kind": "backtrack", "program": b["program"], "dropped": [b["dropped"]],
                            "measure": {"peak_mib": b["peak_mib"]}})
        cleanup = flow.get("free_base_cleanup") or {}
        if cleanup.get("after"):
            out.append({"kind": "cleanup", "program": cleanup["program"], "measure": cleanup["after"],
                        "outcome": "accepted" if cleanup.get("taken") else "no_measured_gain"})
    else:
        for stage in flow.get("stage_results") or []:
            for a in stage.get("attempts") or []:
                if a.get("program"):
                    out.append({"kind": "trial", **a, "target": stage.get("target_mib"), "dropped": a.get("replaced")})
    return out


def collect(folder: Path) -> dict:
    """Everything the page shows."""
    flow = json.loads((folder / "flow.json").read_text())
    records = {}                        # program file name -> its recorded step
    for f in folder.glob("**/train.json"):
        records[Path(json.loads(f.read_text())["meta"]["model_file"]).name] = f

    def recorded_step(file: Path, applied=()):
        measured = file.with_name("measure.json")
        start = json.loads(measured.read_text()).get("start_mib") if measured.exists() else None
        return Step(json.loads(file.read_text()), start,
                    [p for name, p in applied if name.split(":")[0] in ("checkpoint", "chunked", "sac")])

    original = recorded_step(folder / "s0_original" / "train.json")
    gpu = json.loads((folder / "s0_original" / "train.json").read_text())["meta"].get("gpu", "")
    tree = original.tree()
    nodes = {row[0]: i for i, row in enumerate(tree)}

    final = flow.get("final") or {}
    steps, shared = [], None
    for a in attempts(flow):
        name = Path(a["program"]).name
        measure = a.get("measure") or {}
        program = folder / "programs" / name
        applied = rewrites(program) if program.exists() else []
        step = {"kind": a["kind"], "program": a["program"], "outcome": a.get("outcome"),
                "peak": measure.get("peak_mib"), "ms": measure.get("step_ms"),
                "predicted": a.get("predicted_peak_mib"), "target": a.get("target"),
                "added": changes(a.get("added")), "removed": changes(a.get("dropped")),
                "rewrites": applied, "accepted": a["kind"] in ("original", "base", "backtrack") or a.get("outcome") in KEPT,
                "returned": a["program"] == final.get("program")}
        if a["kind"] == "base":
            step["added"] = shared = applied
        if a["kind"] == "cleanup":
            step["removed"] = [r for r in shared or [] if r not in applied]
        recorded = original if a["kind"] == "original" else None
        if recorded is None and name in records:
            recorded = recorded_step(records[name], applied)
        if recorded:
            step["curve"], step["modules"] = recorded.curve(nodes), recorded.per_module(nodes)
        # measured, passed over because it was no step down from where the search stood, and in the end the best
        step["picked_up"] = a["kind"] == "trial" and a.get("trial") == flow.get("returned_unkept_trial", -1)
        steps.append(step)
    # a program measured twice is returned once: the last time it appears
    for s in [s for s in steps if s["returned"]][:-1]:
        s["returned"] = False
    check = final.get("contract_long") or {}
    return {"model": flow["model"], "batch_size": flow["batch_size"], "gpu": gpu,
            "budget": flow.get("budget_mib"), "stop": (flow.get("stop") or {}).get("condition"),
            "check": {"passed": check.get("passed"), "steps": check.get("steps")} if check else None,
            "unchanged": final.get("unchanged", False), "error": flow.get("error"),
            "finished": bool(final), "tree": tree, "steps": steps}


def write(folder: Path) -> Path:
    page = Path(__file__).with_name("report.html").read_text()
    data = json.dumps(collect(folder), separators=(",", ":")).replace("</", "<\\/")
    out = folder / "report.html"
    out.write_text(page.replace("/*DATA*/null", data))
    return out
