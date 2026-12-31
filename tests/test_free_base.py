"""The free base: keeping the storage-form rewrites the contract accepts, and no fewer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from peaktriage.flow import Flow  # noqa: E402


class Stub:
    """`Flow.largest_passing` needs only a program writer, a contract and a log.

    Borrowing the method rather than building a `Flow` keeps the test off the GPU: what is under
    test is which subsets get proposed and which survive, not how a program is built or checked.
    `largest_passing` writes the program before it checks it, so the writer is where each probed
    subset can be recorded.
    """

    def __init__(self, families, bad=()):
        self._free_groups = {n: [{"path": f"{n}.p", "kind": "output_act_norm"}] for n in families}
        self.bad = set(bad)
        self.probes = []
        self.largest_passing = Flow.largest_passing.__get__(self)

    @property
    def actions(self):
        return [{"kind": e["kind"], "path": e["path"]}
                for v in self._free_groups.values() for e in v]

    def families_of(self, actions):
        return {a["path"].split(".")[0] for a in actions}

    def write_program(self, name, kernels, actions):
        self.probes.append(self.families_of(actions))
        return f"<{name}>"

    def contract(self, tag, prog, out, steps):
        return {"passed": not (self.bad & self.probes[-1])}

    def log(self, step, **kw):
        pass

    def run(self, tmp):
        kept, dropped, reuse = self.largest_passing(tmp, [], self.actions, 10)
        return self.families_of(kept), set(dropped), reuse


def test_everything_passing_costs_one_check_and_its_verdict_is_reused(tmp_path):
    s = Stub("abcd")
    kept, dropped, reuse = s.run(tmp_path)
    assert kept == set("abcd") and dropped == set()
    assert len(s.probes) == 1, "a passing set must not be probed family by family"
    assert reuse is not None and reuse["passed"], \
        "the probe checked the final program; the base must not pay for a second contract"


def test_one_bad_family_does_not_cost_the_others(tmp_path):
    s = Stub("abcd", bad={"c"})
    kept, dropped, reuse = s.run(tmp_path)
    assert dropped == {"c"}
    assert kept == set("abd"), "three families of cheap memory are not lost to the fourth"
    assert reuse is None, "a partial set is a different program and needs its own verdict"


def test_the_search_is_a_split_not_a_scan(tmp_path):
    names = "abcdefghijklmnop"          # sixteen families, one of them bad
    s = Stub(names, bad={"k"})
    kept, dropped, _ = s.run(tmp_path)
    assert dropped == {"k"} and kept == set(names) - {"k"}
    assert len(s.probes) <= 10, f"bisection, not one probe per family: {len(s.probes)} probes"


def test_every_family_failing_drops_them_all(tmp_path):
    s = Stub("ab", bad={"a", "b"})
    kept, dropped, _ = s.run(tmp_path)
    assert kept == set() and dropped == {"a", "b"}


def test_nothing_to_place_is_left_alone(tmp_path):
    s = Stub("")
    assert s.largest_passing(tmp_path, [], [], 10) == ([], [], None)
    assert not s.probes
