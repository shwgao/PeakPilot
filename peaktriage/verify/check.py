"""Run the correctness contract, in a subprocess, over two programs.

    python -m peaktriage.verify.check --original a.py --candidate b.py \
        --batch-size 8 --out contract.json [--steps 20]

Both programs are loaded into one process so every comparison sees the same
device, the same allocator and the same seeds. Each level reseeds before it runs,
so a level cannot be contaminated by the randomness a previous level consumed.
"""

import argparse
import math
import random
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from peaktriage.cache import digest, environment, fingerprint  # noqa: E402
from peaktriage.contract import (  # noqa: E402
    build_model, call_model, iter_tensors, load_model_module, resolve_loss,
    resolve_optimizer, seed_everything, to_device,
)
from peaktriage.verify.contract import (  # noqa: E402
    TOLERANCES, ContractResult, LevelResult,
)

from peaktriage.profile.measure import SEED as DEFAULT_SEED  # noqa: E402

SEED = DEFAULT_SEED
# how many forward(+backward) passes this process actually ran: the overhead report counts steps
# from the loops that run them, never from a step's name
STEPS_RUN = [0]
# How this process ended up drawing inputs: on the device (fast) or on the CPU (the fallback a
# benchmark forces when its own input generator cannot run under a CUDA default device). It is
# part of the reference-cache key because the two draws give different values.
_DRAW_MODE = ["dev"]
_DRAW_NOTE = [None]


def _ran():
    STEPS_RUN[0] += 1

# The reference side of every level -- the original program's outputs, gradients, state,
# K-step trajectory and its run-to-run noise -- is a pure function of the original file, the
# batch size, the seed, the step count and the device. A check used to recompute all of it for
# every candidate (and a third time whenever a fixed tolerance failed and the noise floor was
# needed): on Enformer that was two thirds of a 97 s check. It is now computed once per key and
# read back from disk; PEAKTRIAGE_CONTRACT_CACHE=off disables it, --no-cache too.
CACHE_DIR = os.environ.get("PEAKTRIAGE_CONTRACT_CACHE") or os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "peaktriage", "contract")
_CACHE_ON = os.environ.get("PEAKTRIAGE_CONTRACT_CACHE", "") != "off"
_CACHE_HITS: List[str] = []


def _cache_key(orig_file: str, batch_size: int, device: str) -> str:
    gpu = torch.cuda.get_device_name(device) if "cuda" in device else "cpu"
    return fingerprint([os.path.realpath(orig_file), digest(orig_file), environment(), batch_size,
                        SEED, gpu, device, _DRAW_MODE[0], os.environ.get("CUDA_VISIBLE_DEVICES")])


def _cached(orig_file: str, batch_size: int, device: str, name: str, compute):
    """`compute()` once per (original, batch, seed, device); torch.save/load in between."""
    if not _CACHE_ON:
        return compute()
    d = os.path.join(CACHE_DIR, _cache_key(orig_file, batch_size, device))
    path = os.path.join(d, name + ".pt")
    if os.path.exists(path):
        try:
            val = torch.load(path, map_location="cpu", weights_only=True)
            _CACHE_HITS.append(name)
            return val
        except Exception:
            pass                                  # unreadable: recompute and overwrite
    val = compute()
    os.makedirs(d, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    torch.save(val, tmp)
    os.replace(tmp, path)
    return val


def _seed(device: str):
    seed_everything(SEED)


def _fresh(model_file: str, device: str, train: bool):
    """A model built from a fixed seed, so both programs get identical weights."""
    _seed(device)
    module = load_model_module(model_file)
    model = build_model(module).to(device)
    model.train() if train else model.eval()
    return module, model


def _draw_inputs(module, batch_size: int, device: str, *, seed=None):
    """The program's own input generator, run with `device` as the default device.

    Most benchmarks draw their inputs with torch.randn/randint; drawn on the CPU, CosmoFlow's
    165 x 4 x 128^3 batch costs 8 s per step (6.5 s to draw, 1.5 s to copy), which made a
    100-step check 32 minutes. Drawn on the device it costs 0.01 s. The values differ from a
    CPU draw (a different generator), but both programs of a check see the same values, which
    is all the contract needs; the reference cache key carries the tag so the two are never mixed.
    """
    if _DRAW_MODE[0] == "dev":
        try:
            with torch.device(device):
                inputs = module.get_inputs(batch_size)[0]
            return to_device(inputs, device)
        except Exception as e:
            # SAM is the exception: its get_inputs hands the image to a HuggingFace processor,
            # which converts it with .numpy(), and a CUDA tensor cannot be converted. Rather
            # than special-case the model, the first failure switches this process to drawing
            # on the CPU and says so in the cache key, so the two kinds of reference are never
            # mixed. Without this the whole contract fails at L0 and nothing about SAM -- not
            # even the unmodified program against itself -- can be checked.
            _DRAW_MODE[0] = "cpu"
            _DRAW_NOTE[0] = f"{type(e).__name__}: {e}"
            seed_everything(SEED if seed is None else seed)  # restart after a failed device draw
    inputs = module.get_inputs(batch_size)[0]
    return to_device(inputs, device)


def _inputs(module, batch_size: int, device: str):
    _seed(device)
    return _draw_inputs(module, batch_size, device)


# Path segments inserted by wrappers that hold the wrapped module unchanged
# under this attribute: `OptimizedModule._orig_mod` IS the module that was
# compiled, so a parameter beneath it is literally the same tensor under a
# longer name. Only torch-internal, underscore-prefixed names are listed: DDP
# nests under the plain name `module`, which a model may legitimately use for a
# submodule of its own, and dropping that would align two different parameters.
_WRAPPER_SEGMENTS = frozenset({
    "_orig_mod",                    # torch.compile -> OptimizedModule
    "_checkpoint_wrapped_module",   # checkpoint_wrapper
    "_fsdp_wrapped_module",         # FSDP
})


def _unwrap(names) -> Optional[Dict[str, str]]:
    """canonical name -> real name, or None if two names collapse onto one.

    A collision means the segment carried information and must not be dropped.
    """
    out: Dict[str, str] = {}
    for name in names:
        canon = ".".join(p for p in name.split(".") if p not in _WRAPPER_SEGMENTS)
        if canon in out:
            return None
        out[canon] = name
    return out


def align(d0: Dict[str, Any], d1: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Match names across two programs when a rewrite has re-nested the modules.

    A rewrite that wraps a module renames every parameter beneath it
    (`weight` -> `inner.weight`), and a naive set comparison then reports that
    every parameter is missing. That would reject checkpointing and every other
    wrapping rewrite for a bookkeeping reason rather than a semantic one, so
    names are aligned on their longest unique suffix before anything is compared.
    Returns None when no unambiguous alignment exists, which is itself a real
    finding: the rewrite changed the parameter set.

    A suffix match alone is not enough, because the wrappers that matter insert
    their segment in the MIDDLE of the path rather than at the front. Compiling
    one block of CosmoFlow turns `conv_seq.0.conv.weight` into
    `conv_seq.0._orig_mod.conv.weight`: `0.conv.weight` is no longer a suffix,
    the match falls back to `conv.weight`, and that is ambiguous across the five
    identical blocks. So transparent wrapper segments are removed first, and the
    suffix match runs on what remains.
    """
    if set(d0) == set(d1):
        return {k: k for k in d0}
    if len(d0) != len(d1):
        return None

    s0, s1 = _unwrap(d0), _unwrap(d1)
    if s0 is None or s1 is None:
        s0, s1 = {k: k for k in d0}, {k: k for k in d1}
    if set(s0) == set(s1):
        return {s0[c]: s1[c] for c in s0}

    def suffixes(name: str):
        parts = name.split(".")
        return [".".join(parts[i:]) for i in range(len(parts))]

    by_suffix: Dict[str, List[str]] = {}
    for canon in s1:
        for suf in suffixes(canon):
            by_suffix.setdefault(suf, []).append(canon)

    mapping: Dict[str, str] = {}
    used = set()
    for canon in s0:
        hit = None
        for suf in suffixes(canon):
            cands = [c for c in by_suffix.get(suf, []) if c not in used]
            if len(cands) == 1:
                hit = cands[0]
                break
        if hit is None:
            return None
        mapping[s0[canon]] = s1[hit]
        used.add(hit)
    return mapping


def _compare(a: Any, b: Any, rtol: float, atol: float,
             ref_scale: Optional[float] = None,
             floor: float = 0.0) -> Tuple[bool, float, float, int, float, float]:
    """Compare two tensor structures leaf by leaf, in order.

    Returns (ok, max_abs, max_rel, n, max_scale_rel, min_scale). `b` is the
    reference. The absolute tolerance applied to each tensor is bounded by that
    tensor's scale, min(atol, rtol * scale): see TOLERANCES in contract.py for
    the measurement that made this necessary. The scale is max|b| unless
    `ref_scale` says otherwise; L4 passes a parameter's INITIAL magnitude,
    because a parameter that starts at zero and whose gradient sits below
    Adam's epsilon is, after ten steps, sign noise of size ~lr with no scale
    of its own -- SAM's original fails L4 against itself at 1.57 of that
    "scale" with an absolute error of 4.8e-7.
    A scale of 0 leaves the fixed atol in charge.

    `floor` is the norm of the reference's own run-to-run difference on this
    tensor, when it has been measured (see _self_noise): a candidate within
    twice it in norm passes, because no candidate can be held to agree with
    the reference more closely than the reference agrees with itself.

    `max_scale_rel` is max|a - b| / scale and is reported so an artifact
    shows how close a verdict came at that scale rather than only in
    absolute terms that a small tensor makes meaningless.
    """
    ta, tb = list(iter_tensors(a)), list(iter_tensors(b))
    if len(ta) != len(tb):
        return False, float("inf"), float("inf"), 0, float("inf"), 0.0
    ok, mx_abs, mx_rel, mx_srel = True, 0.0, 0.0, 0.0
    min_scale = float("inf")
    for x, y in zip(ta, tb):
        if x.shape != y.shape:
            return False, float("inf"), float("inf"), len(ta), float("inf"), 0.0
        if not (x.is_floating_point() and y.is_floating_point()):
            if x.dtype != y.dtype or not torch.equal(x, y):
                return False, float("inf"), float("inf"), len(ta), float("inf"), 0.0
            continue
        x32, y32 = x.detach().float(), y.detach().float()
        diff = (x32 - y32).abs()
        denom = y32.abs().clamp_min(1e-12)
        d_max = float(diff.max()) if diff.numel() else 0.0
        if not math.isfinite(d_max):
            return False, float("inf"), float("inf"), len(ta), float("inf"), 0.0
        scale = float(y32.abs().max()) if y32.numel() else 0.0
        if ref_scale is not None:
            scale = float(ref_scale)
        mx_abs = max(mx_abs, d_max)
        mx_rel = max(mx_rel, float((diff / denom).max()) if diff.numel() else 0.0)
        min_scale = min(min_scale, scale)
        if scale > 0:
            mx_srel = max(mx_srel, d_max / scale)
            atol_eff = min(atol, rtol * scale)
        elif ref_scale is None:
            # an all-zero reference has no scale; any nonzero candidate is an
            # error of infinite relative size, and atol is all there is
            mx_srel = max(mx_srel, 0.0 if d_max == 0 else float("inf"))
            atol_eff = atol
        else:
            # the caller says this tensor has no meaningful scale (a parameter
            # that started at zero): the fixed atol decides and no at-scale
            # figure is reported for it
            atol_eff = atol
        if not torch.allclose(x32, y32, rtol=rtol, atol=atol_eff):
            # The floor is the NORM of the reference's run-to-run difference on
            # this tensor, and the candidate is held to twice it in norm. Norms,
            # not worst elements: ten Adam steps on a nondeterministic backward
            # diverge chaotically, and which element is worst differs between
            # two equally noisy runs -- Enformer's original still failed L4
            # against itself with a worst-element floor and a 2x margin.
            if not (math.isfinite(floor) and floor > 0 and float(diff.norm()) <= SELF_NOISE_MARGIN * floor):
                ok = False
    if min_scale == float("inf"):
        min_scale = 0.0
    return ok, mx_abs, mx_rel, len(ta), mx_srel, min_scale


NOISE_FLOOR = 1e-6   # of the largest tensor in a comparison: below it, a tensor is zero
SELF_NOISE_MARGIN = 2.0   # a candidate may differ from the reference by this many times
                          # the reference's own run-to-run difference


def _scales(ref: Dict[str, torch.Tensor],
            init: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """The reference scale of every tensor in a set, with a global noise floor.

    A tensor whose magnitude is below NOISE_FLOOR of the largest tensor in the
    set is numerically zero: fp32 cannot tell it from zero at the scale the
    model's gradients have, and "the error at its scale" is a ratio of two
    noises. Enformer's conv_tower.0.1.fn.2.bias sits before a BatchNorm, so its
    gradient is exactly zero in arithmetic and ~6e-10 in fp32; a correct
    eleven-block checkpoint was rejected at L2 for differing from that noise by
    140% of it. SimMIM's gradients are ALL ~1e-9, so relative to their own
    largest they are signal, and the token split is still caught at 28%.
    Such a tensor gets scale 0, which leaves the fixed atol in charge.
    """
    mags = {n: (float(init[n]) if init is not None and n in init
                else (float(t.abs().max()) if t.numel() else 0.0))
            for n, t in ref.items()}
    top = max(mags.values(), default=0.0)
    return {n: (m if m >= NOISE_FLOOR * top else 0.0) for n, m in mags.items()}


def _self_noise(ref1: Dict[str, torch.Tensor],
                ref2: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """The reference's run-to-run difference per tensor: what it cannot
    reproduce of itself, and therefore cannot be asked of a candidate.

    Measured because it is model-dependent and not small: Enformer's original
    fails L2 against itself at 1.08 of scale on stem.0.bias and L4 at 2.6e-2
    on a conv weight, from nondeterministic
    fp32 kernels in its backward, while SAM and CosmoFlow reproduce their
    gradients to 1e-5 of scale. The floor is taken only when a level has
    failed, so a candidate that passes the fixed tolerances costs nothing
    extra, and the artifact says when a verdict was decided by it.
    """
    return {n: float((ref1[n].float() - ref2[n].float()).norm())
            for n in ref1 if n in ref2}


def _scale_note(detail: str, min_scale: float, t: Dict[str, float]) -> str:
    """Say in the artifact when the fixed atol would have decided nothing."""
    if 0.0 < min_scale < t["atol"]:
        detail += (f"; smallest reference scale {min_scale:.1e} is below atol "
                   f"{t['atol']:.0e}, verdict decided at scale")
    return detail


def _judge(level: str, ref: Dict[str, torch.Tensor], cand: Dict[str, torch.Tensor],
           mapping: Dict[str, str], t: Dict[str, float], scales: Dict[str, float],
           floors: Optional[Dict[str, float]] = None) -> Tuple[bool, float, float, float, float, str]:
    """Compare a named set; returns (ok, max_abs, max_rel, max_scale_rel, min_scale, worst)."""
    ok, ma, mr, sr, sc, worst = True, 0.0, 0.0, 0.0, float("inf"), ""
    for name in ref:
        f = (floors or {}).get(name, 0.0)
        c_ok, a, r, _, s_rel, s_min = _compare(cand[mapping[name]], ref[name],
                                               t["rtol"], t["atol"],
                                               ref_scale=scales.get(name), floor=f)
        if s_rel > sr or (not c_ok and not worst):
            sr, worst = max(sr, s_rel), name
        ma, mr, sc = max(ma, a), max(mr, r), min(sc, s_min)
        ok = ok and c_ok
    if sc == float("inf"):
        sc = 0.0
    return ok, ma, mr, sr, sc, worst


# Per-parameter floors from a valid ALTERNATIVE implementation of the same gradients, measured
# by `verify.tolerance` and loaded with --envelope-floors. The reference's own repeat
# says what it cannot reproduce of itself; this says what a different but equally correct way of
# computing it already moves. Both are floors of the same kind and the wider governs, so a
# rewrite is not rejected for a difference that arithmetic alone produces.
_ENVELOPE_FLOORS: Dict[str, float] = {}


def _with_self_noise(level: str, result_ok: bool, again, ref, cand, mapping, t, scales, cache=None):
    """If the fixed tolerances rejected the candidate, judge again against what the reference
    cannot distinguish: its own run-to-run difference, and -- where it has been measured -- the
    difference a valid alternative implementation already makes. `again()` recomputes the
    reference set from a fresh build of the original; the floors it yields are cached under
    `cache` = (orig_file, batch_size, device, name) when given."""
    if result_ok:
        return None
    if cache is not None:
        floors = _cached(*cache, lambda: _self_noise(ref, again()))
    else:
        floors = _self_noise(ref, again())
    if _ENVELOPE_FLOORS and level == "L2":
        floors = {n: max(v, _ENVELOPE_FLOORS.get(n, 0.0)) for n, v in floors.items()}
    judged = _judge(level, ref, cand, mapping, t, scales, floors)
    return floors, judged


# --------------------------------------------------------------------------
# levels
# --------------------------------------------------------------------------

def _training_loss(module, model, inputs, path):
    loss = resolve_loss(module)(call_model(model, inputs))
    if not torch.isfinite(loss.detach()).all():
        raise ValueError(f"non-finite training loss in {os.path.basename(path)}")
    return loss


def level0(cand_file: str, batch_size: int, device: str) -> LevelResult:
    """It runs, and it does not run out of memory."""
    try:
        module, model = _fresh(cand_file, device, train=True)
        inputs = _inputs(module, batch_size, device)
        loss = _training_loss(module, model, inputs, cand_file)
        loss.backward()
        _ran()
        torch.cuda.synchronize(device) if "cuda" in device else None
        return LevelResult("L0", True, "finite loss and backward completed")
    except torch.cuda.OutOfMemoryError as exc:
        return LevelResult("L0", False, f"OOM: {str(exc)[:200]}")
    except Exception as exc:
        return LevelResult("L0", False, f"{type(exc).__name__}: {str(exc)[:300]}")
    finally:
        torch.cuda.empty_cache()


def _outputs(f: str, batch_size: int, device: str) -> Dict[str, torch.Tensor]:
    module, model = _fresh(f, device, train=False)
    inputs = _inputs(module, batch_size, device)
    _seed(device)
    with torch.no_grad():
        out = call_model(model, inputs)
        _ran()
    got = {f"out{i}": x.detach().cpu() for i, x in enumerate(iter_tensors(out))}
    del model
    torch.cuda.empty_cache()
    return got


def level1(orig_file: str, cand_file: str, batch_size: int, device: str) -> LevelResult:
    """Forward outputs agree. This is what the earlier prototype validated."""
    t = TOLERANCES["L1"]
    try:
        ref = _cached(orig_file, batch_size, device, "outputs", lambda: _outputs(orig_file, batch_size, device))
        cand = _outputs(cand_file, batch_size, device)
        if len(ref) != len(cand):
            return LevelResult("L1", False, f"{len(ref)} vs {len(cand)} output tensors")
        mapping = {n: n for n in ref}
        scales = _scales({n: x for n, x in ref.items() if x.is_floating_point()})
        ok, ma, mr, sr, sc, worst = _judge("L1", ref, cand, mapping, t, scales)
        detail = _scale_note(f"{len(ref)} output tensors", sc, t)
        noise = _with_self_noise("L1", ok, lambda: _outputs(orig_file, batch_size, device),
                                 ref, cand, mapping, t, scales, cache=(orig_file, batch_size, device, "noise_L1"))
        if noise is not None:
            floors, (ok, ma, mr, sr, sc, worst) = noise
            detail += (f"; judged against the reference's own run-to-run difference "
                       f"(max {max(floors.values(), default=0.0):.1e})")
        return LevelResult("L1", ok, detail, ma, mr, len(ref),
                           max_scale_rel_err=sr, min_ref_scale=sc)
    except Exception as exc:
        return LevelResult("L1", False, f"{type(exc).__name__}: {str(exc)[:300]}")


def _grads(f: str, batch_size: int, device: str) -> Dict[str, torch.Tensor]:
    module, model = _fresh(f, device, train=True)
    inputs = _inputs(module, batch_size, device)
    _seed(device)
    _training_loss(module, model, inputs, f).backward()
    _ran()
    got = {n: p.grad.detach().float().cpu()
           for n, p in model.named_parameters() if p.grad is not None}
    del model
    torch.cuda.empty_cache()
    return got


def level2(orig_file: str, cand_file: str, batch_size: int, device: str) -> LevelResult:
    """Every parameter's gradient agrees, not just the output.

    Comparing outputs alone cannot see a detached subgraph or a checkpoint scope
    that drops a branch: the forward is identical and the backward is wrong.
    """
    t = TOLERANCES["L2"]
    try:
        ref = _cached(orig_file, batch_size, device, "grads", lambda: _grads(orig_file, batch_size, device))
        cand = _grads(cand_file, batch_size, device)
        mapping = align(ref, cand)
        if mapping is None:
            return LevelResult("L2", False,
                               f"parameter sets cannot be aligned: "
                               f"{len(ref)} vs {len(cand)} with gradients")
        if not ref:
            return LevelResult("L2", True, "no trainable parameters", skipped=True,
                               skip_reason="model has no gradients")
        scales = _scales(ref)
        ok, ma, mr, sr, sc, worst = _judge("L2", ref, cand, mapping, t, scales)
        noise = _with_self_noise("L2", ok, lambda: _grads(orig_file, batch_size, device),
                                 ref, cand, mapping, t, scales, cache=(orig_file, batch_size, device, "noise_L2"))
        detail = f"{len(ref)} parameters; worst: {worst}"
        if noise is not None:
            floors, (ok, ma, mr, sr, sc, worst) = noise
            detail = (f"{len(ref)} parameters; worst: {worst}; judged against the "
                      f"reference's own run-to-run difference "
                      f"(max {max(floors.values(), default=0.0):.1e})")
        return LevelResult("L2", ok, _scale_note(detail, sc, t), ma, mr, len(ref),
                           max_scale_rel_err=sr, min_ref_scale=sc)
    except Exception as exc:
        return LevelResult("L2", False, f"{type(exc).__name__}: {str(exc)[:300]}")


def _state(f: str, batch_size: int, device: str):
    module, model = _fresh(f, device, train=True)
    inputs = _inputs(module, batch_size, device)
    _seed(device)
    _training_loss(module, model, inputs, f).backward()
    _ran()
    bufs = {n: b.detach().cpu() for n, b in model.named_buffers()}
    rng = torch.cuda.get_rng_state(device) if "cuda" in device \
        else torch.get_rng_state()
    del model
    torch.cuda.empty_cache()
    # Compare all streams used by a Python model. Keep the cache tensor/primitive-only.
    np_state = np.random.get_state()
    streams = (random.getstate(), np_state[0], np_state[1].tobytes(), *np_state[2:],
               torch.get_rng_state().numpy().tobytes(), rng.cpu().numpy().tobytes())
    return bufs, streams


def level3(orig_file: str, cand_file: str, batch_size: int, device: str) -> LevelResult:
    """Module state and randomness position agree after one training step.

    This is the level that rejects batch splitting. Two things are checked that
    a forward comparison in eval() mode cannot see:

      * buffers -- BatchNorm running statistics are updated in train() mode and
        frozen in eval(), so a chunked rewrite looks identical in eval and
        diverges in training;
      * the RNG position -- if a rewrite consumes a different number of random
        draws, dropout masks differ from that point on, even when this step's
        output happens to match.
    """
    t = TOLERANCES["L3"]
    try:
        b0, r0 = _cached(orig_file, batch_size, device, "state", lambda: _state(orig_file, batch_size, device))
        b1, r1 = _state(cand_file, batch_size, device)
        bmap = align(b0, b1)
        if bmap is None:
            return LevelResult("L3", False,
                               f"buffer sets cannot be aligned: {len(b0)} vs {len(b1)}")
        for name, other in bmap.items():
            a, b = b0[name], b1[other]
            if a.dtype != b.dtype or a.shape != b.shape:
                return LevelResult("L3", False, f"buffer shape or dtype changed: {name}")
            if not a.is_floating_point() and not torch.equal(a, b):
                return LevelResult("L3", False, f"buffer changed: {name}")
        scales = _scales({n: b for n, b in b0.items() if b.is_floating_point()})
        ok, ma, mr, sr, sc, worst = _judge("L3", b0, b1, bmap, t, scales)
        noise = _with_self_noise("L3", ok, lambda: _state(orig_file, batch_size, device)[0],
                                 b0, b1, bmap, t, scales, cache=(orig_file, batch_size, device, "noise_L3"))
        rng_same = r0 == r1
        detail = f"{len(b0)} buffers"
        if worst:
            detail += f", worst: {worst}"
        if noise is not None:
            floors, (ok, ma, mr, sr, sc, worst) = noise
            detail += (f"; judged against the reference's own run-to-run difference "
                       f"(max {max(floors.values(), default=0.0):.1e})")
        detail += f"; rng position {'matches' if rng_same else 'DIFFERS'}"
        if not b0 and rng_same:
            detail = "no buffers; rng position matches"
        return LevelResult("L3", ok and rng_same, _scale_note(detail, sc, t), ma, mr, len(b0),
                           max_scale_rel_err=sr, min_ref_scale=sc)
    except Exception as exc:
        return LevelResult("L3", False, f"{type(exc).__name__}: {str(exc)[:300]}")


def _trajectory(f: str, batch_size: int, device: str, steps: int):
    """Losses and parameters after K seeded optimizer steps, plus the initial
    parameter magnitudes (the scale a parameter is judged at)."""
    module, model = _fresh(f, device, train=True)
    init = {n: p.detach() for n, p in model.named_parameters()}
    init_scale = _scales(init)
    del init
    opt = resolve_optimizer(module, model)
    losses = []
    for k in range(steps):
        seed_everything(SEED + k)
        inputs = _draw_inputs(module, batch_size, device, seed=SEED + k)
        seed_everything(SEED + 10_000 + k)
        loss = _training_loss(module, model, inputs, f)
        loss.backward()
        _ran()
        # A custom optimizer may drop or clip a bad gradient before the
        # final parameter comparison sees it. Reduce on-device, sync once.
        grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
        finite = [torch.isfinite(g.coalesce().values() if g.is_sparse else g).all() for g in grads]
        if finite and not torch.stack(finite).all():
            raise ValueError(f"non-finite gradient at step {k + 1} in {os.path.basename(f)}")
        del grads, finite
        if opt is not None:
            opt.step()
            opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
    params = {n: p.detach().float().cpu() for n, p in model.named_parameters()}
    params["loss trajectory"] = torch.tensor(losses)
    del model, opt
    torch.cuda.empty_cache()
    return losses, params, init_scale


def level4(orig_file: str, cand_file: str, batch_size: int, device: str,
           steps: int = 20) -> LevelResult:
    """The loss trajectory and the parameters agree over K optimizer steps.

    A difference too small to fail a single step can compound once an optimizer
    is in the loop. Both programs see the same seed and the same K batches.

    The RNG is reseeded before every step ON PURPOSE, so this level measures
    whether the optimizer trajectory matches *given identical randomness*. That
    is what isolates a numerical difference from a difference in how much
    randomness the program consumes -- and it is precisely why L3 has to exist.
    Measured on a batch-split SimMIM, L1, L2 and L4 all pass and only L3 fails:
    without a randomness-position check, nothing in this ladder catches batch
    splitting.
    """
    t = TOLERANCES["L4"]
    try:
        l0, p0, init_scale = _cached(orig_file, batch_size, device, f"trajectory{steps}",
                                     lambda: _trajectory(orig_file, batch_size, device, steps))
        l1, p1, _ = _trajectory(cand_file, batch_size, device, steps)
        pmap = align({n: v for n, v in p0.items() if n != "loss trajectory"},
                     {n: v for n, v in p1.items() if n != "loss trajectory"})
        if pmap is None:
            return LevelResult("L4", False,
                               f"parameter sets cannot be aligned: {len(p0) - 1} vs {len(p1) - 1}")
        pmap["loss trajectory"] = "loss trajectory"
        scales = dict(init_scale)
        scales["loss trajectory"] = float(p0["loss trajectory"].abs().max())
        ok, ma, mr, sr, sc, worst = _judge("L4", p0, p1, pmap, t, scales)
        loss_ok = bool(torch.allclose(p1["loss trajectory"], p0["loss trajectory"],
                                      rtol=t["rtol"], atol=t["atol"]))
        noise = _with_self_noise("L4", ok, lambda: _trajectory(orig_file, batch_size, device, steps)[1],
                                 p0, p1, pmap, t, scales, cache=(orig_file, batch_size, device, f"noise_L4_{steps}"))
        detail = (f"{steps} steps; loss {'matches' if loss_ok else 'DIVERGES'}"
                  f" (final {l0[-1]:.6g} vs {l1[-1]:.6g}); worst: {worst}")
        if noise is not None:
            floors, (ok, ma, mr, sr, sc, worst) = noise
            detail = (f"{steps} steps; loss {'matches' if loss_ok else 'DIVERGES'}"
                      f" (final {l0[-1]:.6g} vs {l1[-1]:.6g}); worst: {worst}; judged against "
                      f"the reference's own run-to-run difference "
                      f"(max {max(floors.values(), default=0.0):.1e})")
        return LevelResult("L4", ok and loss_ok, _scale_note(detail, sc, t), ma, mr, len(p0),
                           max_scale_rel_err=sr, min_ref_scale=sc)
    except Exception as exc:
        return LevelResult("L4", False, f"{type(exc).__name__}: {str(exc)[:300]}")


def level5(orig_file: str, cand_file: str, batch_size: int, device: str) -> LevelResult:
    """A domain metric on real data.

    Requires the model file to export get_eval_batch() and get_metric(). None of
    the five SciML benchmarks does -- they generate inputs from a normal
    distribution -- so this reports as skipped rather than silently passing.
    """
    module = load_model_module(cand_file)
    if not (hasattr(module, "get_eval_batch") and hasattr(module, "get_metric")):
        return LevelResult("L5", False, "", skipped=True,
                           skip_reason="model exports no get_eval_batch()/get_metric()")
    t = TOLERANCES["L5"]
    try:
        scores = []
        for f in (orig_file, cand_file):
            mod, model = _fresh(f, device, train=False)
            batch = to_device(mod.get_eval_batch(batch_size), device)
            _seed(device)
            with torch.no_grad():
                scores.append(float(mod.get_metric(model, batch)))
        ok, ma, mr, _, sr, sc = _compare(torch.tensor([scores[1]]), torch.tensor([scores[0]]),
                                         t["rtol"], t["atol"])
        return LevelResult("L5", ok, f"metric {scores[0]:.6g} vs {scores[1]:.6g}",
                           ma, mr, 1, max_scale_rel_err=sr, min_ref_scale=sc)
    except Exception as exc:
        return LevelResult("L5", False, f"{type(exc).__name__}: {str(exc)[:300]}")


def pin_precision():
    """Run both programs at full fp32: the contract measures the rewrite, not the hardware.

    PyTorch computes cuDNN convolutions in TF32 on Ampere and later by default
    (torch.backends.cudnn.allow_tf32 is True), and TF32 keeps 10 mantissa bits.
    A rewrite that splits a convolution's input and sums the weight gradient
    over the pieces rounds differently from the unsplit one at that precision,
    and the difference is at the level the contract is looking for. Measured on
    CosmoFlow at bs=165, gradient error at
    the scale of the worst tensor:

                                  TF32 on     TF32 off
        original vs original       6e-8        2e-7
        spatial chunk x4           8.4e-3      8.9e-6
        batch chunk x4             7.1e-3      7.8e-6

    Both splits are exact up to fp32 reordering; under TF32 both fail L2's
    1e-3 by an order of magnitude and neither is wrong. This applies to both
    programs alike and does not touch a tolerance. The verdict it gives is
    about the rewrite; the training the user runs afterwards is as noisy as
    its hardware makes it, for the original and the rewrite equally.
    """
    if torch.cuda.is_available():
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass


def run_contract(orig_file: str, cand_file: str, batch_size: int,
                 device: str = "cuda:0", steps: int = 20,
                 stop_after: Optional[str] = None) -> ContractResult:
    import time as _time
    if steps <= 0 or batch_size <= 0:
        raise ValueError("steps and batch size must be positive")
    _CACHE_HITS.clear()
    STEPS_RUN[0] = 0
    _DRAW_MODE[0], _DRAW_NOTE[0] = "dev", None
    pin_precision()
    res = ContractResult()

    def timed(fn, *a):
        t0 = _time.perf_counter()
        r = fn(*a)
        r.seconds = round(_time.perf_counter() - t0, 3)
        return r

    res.levels.append(timed(level0, cand_file, batch_size, device))
    if not res.levels[-1].passed:
        return res                      # nothing below L0 is meaningful

    for name, fn in (("L1", level1), ("L2", level2), ("L3", level3)):
        res.levels.append(timed(fn, orig_file, cand_file, batch_size, device))
        if stop_after == name:
            return res
    res.levels.append(timed(level4, orig_file, cand_file, batch_size, device, steps))
    if stop_after == "L4":
        return res
    res.levels.append(timed(level5, orig_file, cand_file, batch_size, device))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compare a rewritten program with the original model, level by level.")
    ap.add_argument("--original", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed for weights, inputs and draws (default: the contract's fixed seed)")
    ap.add_argument("--no-cache", action="store_true", help="recompute the original's reference side")
    ap.add_argument("--envelope-floors", default=None,
                    help="per-parameter norms from verify.tolerance: what a valid "
                         "alternative implementation of these gradients already differs by. "
                         "Widens L2's floor where measured; without it the reference's own "
                         "repeat is the only floor, and on a deterministic program that is near "
                         "zero and rejects any legitimate re-association")
    ap.add_argument("--stop-after", choices=["L1", "L2", "L3", "L4"], default=None,
                    help="run no level past this one. The recorded stress suite "
                         "first detected its nine "
                         "injected faults at L0, L1, L2 and L3 -- 1, 1, 5 and 2 of them -- and none "
                         "at L4, while L4's median cost is 24.15 s against 4.30 and 2.09 for L2 and "
                         "L3. A search that checks every candidate can stop at L3 and pay for the "
                         "trajectory once, on the program it returns.")
    args = ap.parse_args(argv)
    if args.steps < 1 or args.batch_size < 1:
        ap.error("--steps and --batch-size must be positive")
    global _CACHE_ON, _ENVELOPE_FLOORS, SEED
    _CACHE_ON = not args.no_cache and os.environ.get("PEAKTRIAGE_CONTRACT_CACHE") != "off"
    _ENVELOPE_FLOORS = {}
    if args.envelope_floors:
        with open(args.envelope_floors) as fh:
            _ENVELOPE_FLOORS = {k: float(v) for k, v in json.load(fh).items()}
    if torch.cuda.is_available() and "cuda" in args.device:
        torch.cuda.set_device(args.device)
    SEED = DEFAULT_SEED if args.seed is None else args.seed

    res = run_contract(args.original, args.candidate, args.batch_size,
                       args.device, args.steps, stop_after=args.stop_after)
    blob = res.to_dict()
    passed = res.accepts_at(args.stop_after or "L4") and all(r.skipped or r.passed for r in res.levels)
    blob["passed"] = passed
    blob["original"] = args.original
    blob["candidate"] = args.candidate
    blob["batch_size"] = args.batch_size
    blob["seed"] = SEED
    blob["steps"] = args.steps
    blob["train_steps"] = STEPS_RUN[0]
    blob["stop_after"] = args.stop_after
    blob["envelope_floors"] = {"file": args.envelope_floors, "params": len(_ENVELOPE_FLOORS)}
    blob["input_draw"] = {"mode": _DRAW_MODE[0], "fell_back_because": _DRAW_NOTE[0]}
    blob["reference_cache"] = {"enabled": _CACHE_ON, "hits": list(_CACHE_HITS),
                               "dir": CACHE_DIR if _CACHE_ON else None}
    # A verdict near a tolerance is a property of the hardware as much as of the
    # rewrite, so the artifact has to say which hardware produced it. SAM's
    # sdpa+checkpoint candidate reaches L3 on an H100 SXM with L2 max_abs 7.7e-8
    # and L1 on an H100 PCIe with L2 max_abs 1.1e-3 -- four orders of magnitude
    # apart, from the same file and the same torch build, because SDPA picks its
    # backend by hardware. Without this field the two artifacts are
    # indistinguishable and the disagreement looks like flakiness.
    blob["environment"] = {
        "device": (torch.cuda.get_device_name(args.device)
                   if torch.cuda.is_available() and "cuda" in args.device else "cpu"),
        **environment(),
        "tf32": bool(torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32),
        "tolerances": {k: dict(v) for k, v in TOLERANCES.items()},
    }

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(blob, f, indent=2, allow_nan=False)

    for r in res.levels:
        mark = "skip" if r.skipped else ("PASS" if r.passed else "FAIL")
        extra = (f"  max_abs={r.max_abs_err:.3e} at_scale={r.max_scale_rel_err:.2e}"
                 if r.n_compared else "")
        print(f"  {r.level} {mark:<4} {r.detail or r.skip_reason}{extra}")
    print(f"highest_passed={res.highest_passed()}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
