"""Measured cost scales: what the planner charges, and when it refuses a measurement."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from peaktriage.plan import cost_model as CM  # noqa: E402
from peaktriage.plan import family as F  # noqa: E402
from peaktriage.plan.lifetime_model import LifetimeProfile  # noqa: E402
from tests.test_family import build, detect  # noqa: E402

FALLBACK = {"checkpoint": 0.65, "chunked": 2.4, "sac": 1.0}


def stack(n=4):
    specs = [(f"blocks.{i}", "Block", (4, 8, 8), 100.0) for i in range(n)]
    return detect(specs, {f"blocks.{i}": 5.0 for i in range(n)})


def written(tmp_path, cells, scales, gpu="NVIDIA H100 80GB HBM3", model="toy", paths=None):
    blob = {"model": model, "gpu": gpu, "base_ms": 100.0,
            "cells": [{"id": c[0], "family": c[1], "kind": c[2],
                       "paths": list(paths or [])} for c in cells],
            "fit": {"scale": scales, "rank": len(cells), "cells": len(cells),
                    "residual_ms": {"median_abs": 0.1}}}
    p = tmp_path / "toy.json"
    p.write_text(json.dumps(blob))
    return p


def test_a_measurement_on_one_member_prices_the_whole_family(tmp_path):
    _, fams = stack()
    fam = fams[0]
    p = written(tmp_path, [(f"{fam.key}|checkpoint", fam.key, "checkpoint")],
                {f"{fam.key}|checkpoint": 0.93}, paths=list(fam.members))
    cm = CM.CostModel.load(p, F.index(fams), FALLBACK, gpu="NVIDIA H100 80GB HBM3")
    for member in fam.members:
        assert cm.scale("checkpoint", member) == pytest.approx(0.93)
        assert cm.source("checkpoint", member) == "measured"
    assert cm.hits["measured"] == len(fam.members)


def test_an_unmeasured_strategy_keeps_the_old_constant(tmp_path):
    _, fams = stack()
    fam = fams[0]
    p = written(tmp_path, [(f"{fam.key}|checkpoint", fam.key, "checkpoint")],
                {f"{fam.key}|checkpoint": 0.93}, paths=list(fam.members))
    cm = CM.CostModel.load(p, F.index(fams), FALLBACK)
    assert cm.scale("sac", fam.members[0]) == pytest.approx(1.0)
    assert cm.source("sac", fam.members[0]) == "default"


def test_a_scope_in_no_family_keeps_the_old_constant(tmp_path):
    _, fams = stack()
    fam = fams[0]
    p = written(tmp_path, [(f"{fam.key}|checkpoint", fam.key, "checkpoint")],
                {f"{fam.key}|checkpoint": 0.93}, paths=list(fam.members))
    cm = CM.CostModel.load(p, F.index(fams), FALLBACK)
    assert cm.scale("checkpoint", "somewhere.else") == pytest.approx(0.65)


def test_a_chunk_count_is_its_own_cost_and_falls_back_on_the_family(tmp_path):
    _, fams = stack()
    fam = fams[0]
    p = written(tmp_path, [(f"{fam.key}|chunked:2", fam.key, "chunked:2")],
                {f"{fam.key}|chunked:2": 0.8}, paths=list(fam.members))
    cm = CM.CostModel.load(p, F.index(fams), FALLBACK)
    assert cm.scale("chunked:2", fam.members[0]) == pytest.approx(0.8)
    # four chunks were never measured; the unparameterised constant is what is left
    assert cm.scale("chunked:4", fam.members[0]) == pytest.approx(2.4)


def test_a_scale_measured_on_another_gpu_is_refused(tmp_path):
    _, fams = stack()
    fam = fams[0]
    p = written(tmp_path, [(f"{fam.key}|checkpoint", fam.key, "checkpoint")],
                {f"{fam.key}|checkpoint": 0.93}, gpu="NVIDIA H200", paths=list(fam.members))
    assert CM.CostModel.load(p, F.index(fams), FALLBACK, gpu="NVIDIA H100 80GB HBM3") is None
    # and is used when the device agrees
    assert CM.CostModel.load(p, F.index(fams), FALLBACK, gpu="NVIDIA H200") is not None


def test_no_file_means_no_model(tmp_path):
    _, fams = stack()
    assert CM.CostModel.load(tmp_path / "absent.json", F.index(fams), FALLBACK) is None


def test_a_scale_survives_the_family_key_changing_under_it(tmp_path):
    """The descent plans against the rewritten program, and its families are not the originals.

    A family key carries the member count and the representative's path, so a rewrite that splits
    or renames a stack changes it. The measurement must still be found: SimMIM answered 570
    lookups with seven usable measurements and matched none of them this way.
    """
    _, fams = stack(4)
    fam = fams[0]
    p = written(tmp_path, [("stale-key|checkpoint", "Block#9@somewhere.else", "checkpoint")],
                {"stale-key|checkpoint": 0.93}, paths=list(fam.members))
    cm = CM.CostModel.load(p, F.index(fams), FALLBACK)
    for member in fam.members:
        assert cm.scale("checkpoint", member) == pytest.approx(0.93)
        assert cm.source("checkpoint", member) == "measured"


def test_a_sibling_the_measurement_missed_is_priced_by_its_family(tmp_path):
    _, fams = stack(4)
    fam = fams[0]
    # the cell named only two of the four members; the other two are the same computation
    p = written(tmp_path, [(f"{fam.key}|checkpoint", fam.key, "checkpoint")],
                {f"{fam.key}|checkpoint": 0.93}, paths=list(fam.members[:2]))
    cm = CM.CostModel.load(p, F.index(fams), FALLBACK)
    assert cm.scale("checkpoint", fam.members[3]) == pytest.approx(0.93)


def test_the_planner_charges_the_measured_scale(tmp_path):
    from peaktriage.plan.lifetime_select import Planner

    specs = [(f"blocks.{i}", "Block", (4, 8, 8), 100.0) for i in range(4)]
    timing = {f"blocks.{i}": {"forward_ms": 5.0, "rng_draws": 0} for i in range(4)}
    prof = LifetimeProfile(build(specs))
    fams = F.detect(prof, timing)
    fam = fams[0]
    p = written(tmp_path, [(f"{fam.key}|checkpoint", fam.key, "checkpoint")],
                {f"{fam.key}|checkpoint": 0.93}, paths=list(fam.members))
    cm = CM.CostModel.load(p, F.index(fams), {"checkpoint": 0.65})

    plain = Planner(prof, timing, chunks=())
    priced = Planner(prof, timing, chunks=(), cost_model=cm)
    assert plain.scale("checkpoint", fam.members[0]) == pytest.approx(0.65)
    assert priced.scale("checkpoint", fam.members[0]) == pytest.approx(0.93)
    # and it reaches the candidate the planner actually offers
    a = {r["candidate"].paths[0]: r["candidate"].cost_ms for r in plain.checkpoint_candidates()}
    b = {r["candidate"].paths[0]: r["candidate"].cost_ms for r in priced.checkpoint_candidates()}
    common = set(a) & set(b) & set(fam.members)
    assert common, "no checkpoint candidate on the family to compare"
    for path in common:
        assert b[path] == pytest.approx(a[path] * 0.93 / 0.65)
