"""The correctness contract: what a rewrite must preserve to be accepted.

A forward allclose on random inputs, in eval() mode, is not strong enough for
scientific models: it cannot see a changed gradient, a changed buffer, or a
shifted random stream, and batch splitting can interact with normalization,
dropout and stateful modules.

The contract is a ladder, and the level a search accepts at is a knob:

    L0  runs                  the program executes and does not OOM
    L1  forward agreement     outputs match on seeded random inputs   <- prior practice
    L2  gradient agreement    EVERY parameter's grad matches, not just the output
    L3  state invariance      buffers, RNG position and module state match after a step
    L4  training equivalence  loss trajectory and parameter deltas match over K steps
    L5  domain metric         a real-data metric matches (needs get_eval_batch)

Two design rules that keep this honest:

*   **Tolerances are declared here, per level, before any results are seen.**
    Tuning a tolerance after watching a rewrite fail is how a contract stops
    meaning anything.

*   **A strategy declares the highest level it can pass.** `precision` cannot
    pass a strict numerical comparison and is not expected to; saying so up front
    is different from discovering it later and quietly loosening the bound. The
    declaration is checkable, and it held: a bf16 CosmoFlow candidate passed L1
    and failed L2, exactly as declared.

Measured on the five benchmarks, the level that does the work is L3:

    candidate                     L1    L2    L3    L4   highest
    SimMIM SDPA (-72% peak)       ok    ok    ok    ok      L4
    SimMIM batch-split            ok    ok   FAIL   ok      L2
    CosmoFlow checkpoint          ok    ok    ok    ok      L4
    CosmoFlow bf16 autocast       ok   FAIL   ok   FAIL     L1

Batch splitting passes forward agreement, gradient agreement AND a 10-step
training comparison. Only the randomness-position check catches it. A
forward-only check cannot see this, and neither could a stricter numerical bound.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Tolerances, fixed in advance. fp32 accumulation order changes with any kernel
# substitution, so these are loose enough to admit a genuinely equivalent kernel
# and tight enough to reject a changed computation.
#
# `atol` is bounded by the reference tensor's own scale: the absolute tolerance
# applied to a tensor is min(atol, rtol * max|reference|). An absolute tolerance
# exists to forgive elements near zero, RELATIVE TO THE TENSOR THEY SIT IN; a
# fixed atol forgives the whole tensor once the tensor is smaller than it. That
# is what SimMIM did: its loss is an L1 divided by num_masked and sits near 2e-7,
# its gradients have max|g| = 2.6e-9 against an L2 atol of 1e-5, and a rewrite
# that restricted every token's attention to one eighth of the sequence passed
# L1-L4 with gradient errors of 28% of scale (measured).
# With the bound, that candidate fails L2 and a batch-axis split of the same
# scope, at 6e-5 of scale, still passes. The bound only tightens: for a tensor
# whose scale exceeds atol/rtol it is the same test as before.
TOLERANCES: Dict[str, Dict[str, float]] = {
    "L1": {"rtol": 1e-4, "atol": 1e-6},
    # gradients accumulate error through the whole graph, so they are looser than
    # the forward by an order of magnitude
    "L2": {"rtol": 1e-3, "atol": 1e-5},
    # buffers are running statistics, not products of a long chain
    "L3": {"rtol": 1e-5, "atol": 1e-7},
    # K steps of an optimizer amplify any per-step difference
    "L4": {"rtol": 1e-2, "atol": 1e-4},
    "L5": {"rtol": 1e-2, "atol": 1e-3},
}

LEVELS = ["L0", "L1", "L2", "L3", "L4", "L5"]


@dataclass
class LevelResult:
    level: str
    passed: bool
    detail: str = ""
    max_abs_err: float = 0.0
    max_rel_err: float = 0.0
    n_compared: int = 0
    skipped: bool = False
    skip_reason: str = ""
    # max over compared tensors of max|candidate - reference| / max|reference|.
    # Unlike max_rel_err (elementwise, blows up at elements near zero) this is
    # the number that says whether the two computations agree AT THE SCALE THE
    # TENSOR HAS, and it is what decides a verdict when the reference is smaller
    # than atol.
    max_scale_rel_err: float = 0.0
    min_ref_scale: float = 0.0     # smallest max|reference| among compared tensors
    # wall-clock seconds this level took, reference side included (a cache hit makes it small).
    # The stress test of the verifier reads it to price each level against what it
    # alone detects; nothing else does, and a missing value reads as 0.
    seconds: float = 0.0

    def to_dict(self) -> dict:
        data = {"level": self.level, "passed": self.passed, "skipped": self.skipped,
                "detail": self.detail, "max_abs_err": self.max_abs_err,
                "max_rel_err": self.max_rel_err, "n_compared": self.n_compared,
                "skip_reason": self.skip_reason,
                "max_scale_rel_err": self.max_scale_rel_err,
                "min_ref_scale": self.min_ref_scale,
                "seconds": self.seconds}
        # Undefined error ratios (e.g. a zero reference) are not JSON numbers.
        return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in data.items()}


@dataclass
class ContractResult:
    levels: List[LevelResult] = field(default_factory=list)
    error: str = ""

    def get(self, level: str) -> Optional[LevelResult]:
        for r in self.levels:
            if r.level == level:
                return r
        return None

    def highest_passed(self) -> str:
        """The deepest level reached with no failure below it."""
        best = "none"
        for level in LEVELS:
            r = self.get(level)
            if r is None or r.skipped:
                break
            if not r.passed:
                break
            best = level
        return best

    def accepts_at(self, level: str) -> bool:
        """Would a search configured to accept at `level` take this rewrite?"""
        want = LEVELS.index(level)
        for name in LEVELS[:want + 1]:
            r = self.get(name)
            if r is None:
                return False
            if r.skipped:
                continue
            if not r.passed:
                return False
        return True

    def to_dict(self) -> dict:
        return {"levels": [r.to_dict() for r in self.levels],
                "highest_passed": self.highest_passed(),
                "error": self.error}
