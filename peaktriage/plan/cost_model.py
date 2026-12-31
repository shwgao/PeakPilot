"""What a rewrite costs in step time, per family and per strategy, measured rather than assumed.

`lifetime_select.COST_SCALE` charges every rewrite of one kind the same fraction of the scope's
profiled forward time.  Two of its seven entries were fitted to anything at all, and the fit that
produced them (88 stages over 9 models) reports per-model
scales from -0.40 to 1.29 and a 27 ms mean residual on `chunked` with a 165 ms worst case.  A
single constant cannot be right, because the spread is not noise around a mean: it is between
models, and within one model between scopes.

Measured on an H100 by `plan.measure_cost`, one model at a time:

    ClimaX   checkpoint @ Block       0.932      checkpoint @ Mlp          0.497
             checkpoint @ Attention   0.799      sac        @ Attention   -0.003
    SimMIM   checkpoint @ layer       0.960      checkpoint @ FeedForward  0.520
             sac        @ layer       0.313      sac        @ FeedForward  0.054

Against the 0.65 the planner charges every checkpoint, and the 1.00 it charges every selective
recompute.  Within ClimaX alone checkpointing runs 0.50 to 0.93, and a constant between them is
wrong for both -- it overprices the cheap scope and underprices the dear one, which is exactly
the error that makes a plan pick the wrong rewrite.

This module is the lookup the planner consults.  A scale is used only where it was measured, on
the GPU it was measured on; everywhere else the old constant stands, and `source()` says which
answered, so a run can report how much of its plan was priced by measurement.
"""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple


class CostModel:
    """Added step time per profiled forward millisecond, by (family, strategy).

    `index` maps a scope path to its `plan.family.Family`, so a measurement taken on one member
    of a stack prices every member of it -- which is the point of measuring families rather than
    actions.
    """

    def __init__(self, scales: Dict[Tuple[str, str], float], index: Dict[str, object],
                 fallback: Dict[str, float], meta: Optional[dict] = None,
                 by_path: Optional[Dict[Tuple[str, str], float]] = None):
        self.scales = dict(scales)
        self.by_path = dict(by_path or {})
        self.index = index or {}
        self.fallback = dict(fallback)
        self.meta = meta or {}
        self.hits: Dict[str, int] = {"measured": 0, "default": 0}

    # -------------------------------------------------------------- lookup

    def lookup(self, kind: str, path: str) -> Optional[float]:
        """What this strategy costs at this scope.

        By the scope's own name first.  A family key carries the member count and the
        representative's path, and neither survives the program being rewritten -- the descent
        plans against the transformed program, the measurement was taken on the original, and the
        keys stop matching on the first rewrite.  SimMIM's descent answered 570 lookups and
        matched none of them while holding seven perfectly good measurements.  A scope's path is
        what the profile and the plan agree on, so that is the key.

        The family is still consulted, for the scopes the measurement did not name: a sibling the
        measurement did cover answers for them, which is the whole reason for measuring families.
        """
        got = self.by_path.get((path, kind))
        if got is not None:
            return got
        fam = self.index.get(path)
        if fam is None:
            return None
        hit = next((v for p in fam.members
                    for v in [self.by_path.get((p, kind))] if v is not None), None)
        return hit if hit is not None else self.scales.get((fam.key, kind))

    def scale(self, kind: str, path: str) -> float:
        got = self.lookup(kind, path)
        if got is None:
            self.hits["default"] += 1
            return self.default(kind)
        self.hits["measured"] += 1
        return got

    def default(self, kind: str) -> float:
        """The unmeasured fallback. A parameterised kind such as `chunked:4` is measured per
        parameter -- two chunks and four are not one cost -- but falls back on the family
        constant, because COST_SCALE never had the parameter in it."""
        if kind in self.fallback:
            return self.fallback[kind]
        return self.fallback.get(kind.split(":")[0], 1.0)

    def source(self, kind: str, path: str) -> str:
        return "default" if self.lookup(kind, path) is None else "measured"

    def report(self) -> dict:
        return {"measured_cells": len(self.scales), "lookups": dict(self.hits),
                "gpu": self.meta.get("gpu"), "model": self.meta.get("model"),
                "base_ms": self.meta.get("base_ms")}

    # -------------------------------------------------------------- loading

    @classmethod
    def load(cls, path, index, fallback, gpu: Optional[str] = None) -> Optional["CostModel"]:
        """Read a `plan.measure_cost` result, or return None when there is nothing usable.

        A scale measured on another GPU is refused rather than reused: what a recompute costs is
        a property of the machine as much as of the program, and silently carrying an H100 number
        onto an H200 would be the same mistake as the global constant, one level down.
        """
        p = Path(path)
        if not p.exists():
            return None
        blob = json.loads(p.read_text())
        if gpu and blob.get("gpu") and blob["gpu"] != gpu:
            return None
        fit = blob.get("fit") or {}
        by_id = fit.get("scale") or {}
        scales, by_path = {}, {}
        for c in blob.get("cells", []):
            v = by_id.get(c["id"])
            if v is None:
                continue
            scales[(c["family"], c["kind"])] = float(v)
            # the cell was applied to every one of these scopes at once, so the fitted scale is
            # what each of them costs; the paths are what a later profile can still recognize
            for p in c.get("paths") or []:
                by_path[(p, c["kind"])] = float(v)
        if not scales:
            return None
        return cls(scales, index, fallback,
                   meta={"gpu": blob.get("gpu"), "model": blob.get("model"),
                         "base_ms": blob.get("base_ms"),
                         "residual_ms": (fit.get("residual_ms") or {}).get("median_abs"),
                         "rank": fit.get("rank"), "cells": fit.get("cells")},
                   by_path=by_path)


def for_profile(path, prof, timing, fallback: Dict[str, float],
                gpu: Optional[str] = None) -> Optional[CostModel]:
    """The lookup for a profile: detect its families, then attach the scales measured in `path`."""
    from peaktriage.plan import family as F

    fams = F.detect(prof, timing)
    return CostModel.load(path, F.index(fams), fallback, gpu=gpu)
