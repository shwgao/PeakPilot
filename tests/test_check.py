"""The checker: matching parameter names, comparing at a tensor's own scale, and the level ladder."""

import unittest

import pytest


class TestNameAlignment(unittest.TestCase):
    """A wrapping rewrite renames every parameter beneath it.

    Without alignment, checkpointing and every other wrapping transformation is
    rejected for a bookkeeping reason rather than a semantic one.
    """

    def setUp(self):
        from peaktriage.verify.check import align
        self.align = align

    def test_identical_names_map_to_themselves(self):
        d = {"a.w": 1, "b.w": 2}
        self.assertEqual(self.align(d, d), {"a.w": "a.w", "b.w": "b.w"})

    def test_wrapper_prefix_is_aligned_on_suffix(self):
        d0 = {"enc.w": 1, "dec.w": 2}
        d1 = {"inner.enc.w": 1, "inner.dec.w": 2}
        self.assertEqual(self.align(d0, d1),
                         {"enc.w": "inner.enc.w", "dec.w": "inner.dec.w"})

    def test_changed_parameter_count_is_a_real_finding(self):
        self.assertIsNone(self.align({"a": 1}, {"a": 1, "b": 2}))

    def test_ambiguous_suffixes_refuse_rather_than_guess(self):
        d0 = {"x.w": 1, "y.w": 2}
        d1 = {"p.q.w": 1, "r.s.w": 2}
        self.assertIsNone(self.align(d0, d1))

    def test_compiled_block_aligns_through_the_infix(self):
        """The CosmoFlow case: torch.compile on ONE of five identical blocks.

        `_orig_mod` lands in the middle of the path, so `0.conv.weight` stops
        being a suffix and the fallback `conv.weight` matches all five blocks.
        Before this was handled the contract reported "parameter sets cannot be
        aligned: 16 vs 16" and threw away a rewrite worth 2068.7 -> 1686.7 MB
        whose L1 forward agreement was exact.
        """
        d0 = {f"conv_seq.{i}.conv.weight": i for i in range(5)}
        d1 = {"conv_seq.0._orig_mod.conv.weight": 0}
        d1.update({f"conv_seq.{i}.conv.weight": i for i in range(1, 5)})
        self.assertEqual(
            self.align(d0, d1),
            {"conv_seq.0.conv.weight": "conv_seq.0._orig_mod.conv.weight",
             **{f"conv_seq.{i}.conv.weight": f"conv_seq.{i}.conv.weight"
                for i in range(1, 5)}})

    def test_wrapper_segment_and_renesting_together(self):
        """Unwrapping runs first, then the suffix match, so both compose."""
        d0 = {"enc.w": 1, "dec.w": 2}
        d1 = {"inner._orig_mod.enc.w": 1, "inner.dec.w": 2}
        self.assertEqual(self.align(d0, d1),
                         {"enc.w": "inner._orig_mod.enc.w", "dec.w": "inner.dec.w"})

    def test_a_real_module_named_module_is_not_unwrapped(self):
        """Only torch-internal segments are transparent.

        DDP nests under the plain name `module`, but so does any model that has
        a submodule called `module`; dropping it would align two parameters that
        are not the same tensor.
        """
        d0 = {"module.w": 1, "other.w": 2}
        d1 = {"w": 1, "other.w": 2}
        self.assertIsNone(self.align(d0, d1))

    def test_collision_after_unwrapping_falls_back_instead_of_guessing(self):
        """If dropping the segment makes two names identical it carried meaning."""
        d0 = {"a.w": 1, "b.w": 2}
        d1 = {"_orig_mod.w": 1, "w": 2}
        self.assertIsNone(self.align(d0, d1))


class TestContractLadder(unittest.TestCase):
    def setUp(self):
        from peaktriage.verify.contract import ContractResult, LevelResult
        self.CR, self.LR = ContractResult, LevelResult

    def _r(self, **passed):
        c = self.CR()
        for lvl in ["L0", "L1", "L2", "L3", "L4"]:
            if lvl in passed:
                c.levels.append(self.LR(lvl, passed[lvl]))
        return c

    def test_highest_passed_stops_at_the_first_failure(self):
        c = self._r(L0=True, L1=True, L2=True, L3=False, L4=True)
        self.assertEqual(c.highest_passed(), "L2")

    def test_a_search_accepting_at_l2_takes_a_batch_split(self):
        """The measured SimMIM case: only L3 catches it."""
        c = self._r(L0=True, L1=True, L2=True, L3=False, L4=True)
        self.assertTrue(c.accepts_at("L2"))
        self.assertFalse(c.accepts_at("L3"))

    def test_skipped_levels_do_not_block_acceptance(self):
        c = self.CR()
        c.levels.append(self.LR("L0", True))
        c.levels.append(self.LR("L1", False, skipped=True, skip_reason="n/a"))
        c.levels.append(self.LR("L2", True))
        self.assertTrue(c.accepts_at("L2"))


def test_compare_scale_bound_and_the_zero_init_escape():
    import torch
    from peaktriage.verify.check import _compare
    ref = torch.full((4,), 1e-9)
    cand = ref * 1.28                       # 28% of scale, as SimMIM's token split was
    ok, *_ = _compare(cand, ref, rtol=1e-3, atol=1e-5)
    assert not ok                            # fixed atol alone would have passed this
    ok, *_ = _compare(ref * (1 + 1e-5), ref, rtol=1e-3, atol=1e-5)
    assert ok
    # a parameter that started at zero: sign noise of 5e-7 after training, no scale
    after = torch.tensor([3e-7, -2e-7, 1e-7, -3e-7])
    other = torch.tensor([-3e-7, 2e-7, 1e-7, 3e-7])
    ok, *_ = _compare(other, after, rtol=1e-2, atol=1e-4)
    assert not ok                            # judged at its post-training "scale"
    ok, *_ = _compare(other, after, rtol=1e-2, atol=1e-4, ref_scale=0.0)
    assert ok                                # judged by what it started as


def test_a_tensor_below_the_noise_floor_of_the_set_has_no_scale():
    import torch
    from peaktriage.verify.check import _scales, _compare
    # Enformer: one gradient of 1e-2, one bias gradient of 6e-10 (zero before a BatchNorm)
    ref = {"w": torch.full((3,), 1e-2), "b": torch.full((3,), 6e-10)}
    sc = _scales(ref)
    assert sc["w"] == pytest.approx(1e-2) and sc["b"] == 0.0
    ok, *_ = _compare(torch.full((3,), 1.4e-9), ref["b"], 1e-3, 1e-5, ref_scale=sc["b"])
    assert ok                                   # noise against noise: atol decides
    # SimMIM: every gradient ~1e-9, so each is signal relative to the largest
    ref = {"a": torch.full((3,), 2.6e-9), "b": torch.full((3,), 5e-10)}
    sc = _scales(ref)
    assert sc["b"] == pytest.approx(5e-10)
    ok, *_ = _compare(ref["b"] * 1.28, ref["b"], 1e-3, 1e-5, ref_scale=sc["b"])
    assert not ok                               # the 28% token-split error is still caught


def test_a_measured_self_noise_floor_admits_what_the_reference_cannot_reproduce():
    import torch
    from peaktriage.verify.check import _compare, _self_noise, _judge
    ref = torch.tensor([1e-9, 2e-9, -1e-9])
    ref2 = torch.tensor([1.8e-9, 1.1e-9, -0.2e-9])       # the original against itself
    cand = torch.tensor([0.3e-9, 2.9e-9, -1.7e-9])       # off by about the same noise
    ok, *_ = _compare(cand, ref, 1e-3, 1e-5, ref_scale=2e-9)
    assert not ok                                        # at scale, 35% off
    floors = _self_noise({"g": ref}, {"g": ref2})
    assert floors["g"] == pytest.approx(float((ref - ref2).norm()))
    ok, *_ = _judge("L2", {"g": ref}, {"g": cand}, {"g": "g"},
                    {"rtol": 1e-3, "atol": 1e-5}, {"g": 2e-9}, floors)
    assert ok                                            # within 2x what the reference does to itself
    wrong = torch.tensor([5e-9, -6e-9, 4e-9])            # far beyond the noise
    ok, *_ = _judge("L2", {"g": ref}, {"g": wrong}, {"g": "g"},
                    {"rtol": 1e-3, "atol": 1e-5}, {"g": 2e-9}, floors)
    assert not ok
