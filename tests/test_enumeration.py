"""Exact distribution tests. No PyTorch or model weights required."""

import unittest
from fractions import Fraction
from unittest.mock import patch

from enumerate_distribution import (
    branches,
    check_one_step,
    check_sequences,
    negative_control,
    round_paths,
)


class EnumerationTests(unittest.TestCase):
    def test_grid_and_negative_control(self):
        report = check_one_step()
        self.assertEqual(report["ordered_pairs_checked"], 225)
        self.assertEqual(report["identical"], 15)
        self.assertEqual(report["disjoint_support"], 24)
        self.assertEqual(negative_control()["resample_from_p"], ["5/8", "3/8"])

    def test_branch_masses_include_missing_draft_support(self):
        eighth = Fraction(1, 8)
        p = (eighth, 3 * eighth, 4 * eighth)
        q = (6 * eighth, 2 * eighth, 0 * eighth)
        self.assertCountEqual(
            branches(p, q),
            [(0, True, eighth), (1, True, 2 * eighth),
             (1, False, eighth), (2, False, 4 * eighth)],
        )

    def test_no_residual_and_certain_rejection(self):
        p = (Fraction(1), Fraction(0))
        self.assertEqual(list(branches(p, p)), [(0, True, 1)])
        self.assertEqual(list(branches(p, p[::-1])), [(0, False, 1)])

    def test_first_round_eos_rejection_and_bonus(self):
        outcomes = list(round_paths(0, k=2, budget=3))
        self.assertEqual(sum(mass for _, mass in outcomes), 1)
        # A proposed EOS has mass 1/2. Half of it becomes a replacement 1.
        self.assertIn(((0,), Fraction(1, 4)), outcomes)
        self.assertIn(((1,), Fraction(1, 4)), outcomes)
        # Both proposals survive, then the bonus is sampled at state 2.
        self.assertIn(((1, 2, 0), Fraction(1, 32)), outcomes)
        self.assertFalse(any(0 in seq[:-1] for seq, _ in outcomes))

    def test_full_sequences_and_budget(self):
        for k in (1, 2, 4, 8):
            with self.subTest(k=k):
                self.assertEqual(check_sequences(k, 4)["sequences_checked"], 31)
        self.assertEqual(check_sequences(2, 0)["sequences_checked"], 1)
        self.assertEqual(check_sequences(8, 1)["sequences_checked"], 3)
        with self.assertRaises(ValueError):
            check_sequences(0, 1)

    def test_zero_support_across_rounds(self):
        # The only draft proposal is EOS. It must always be rejected,
        # and the replacement 1 must restart the next round.
        zero, one = Fraction(0), Fraction(1)
        with patch("enumerate_distribution.DRAFT", ((one, zero),) * 2), patch(
            "enumerate_distribution.TARGET", ((zero, one),) * 2
        ):
            self.assertEqual(list(round_paths(0, 2, 3)), [((1,), one)])
            self.assertEqual(check_sequences(2, 3)["sequences_checked"], 1)


if __name__ == "__main__":
    unittest.main()
