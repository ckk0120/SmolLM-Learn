"""Full-vocabulary distribution checks on hand-computed and tiny model inputs."""

import unittest
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from verify_distribution import (
    TEMPERATURES, FixedPrefix, check_decoders, check_frequencies, check_prompt, compare,
    correction, sample_check,
)


class DistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = LlamaConfig(
            vocab_size=13, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, eos_token_id=None,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            cls.draft = LlamaForCausalLM(config).eval()
            cls.target = LlamaForCausalLM(config).eval()
        cls.ids = torch.tensor([[1, 2]])

    def fixed_pair(self, p, q):
        draft = FixedPrefix(self.draft, self.ids)
        target = FixedPrefix(self.target, self.ids)
        for model, weights in ((draft, q), (target, p)):
            row = torch.zeros(model.config.vocab_size)
            row[:len(weights)] = torch.tensor(weights)
            model.output.logits = row.log().view(1, 1, -1)
        return draft, target

    def test_full_vocabulary_and_zeros(self):
        p = torch.tensor([0.125, 0.375, 0.5, 0.0])
        q = torch.tensor([0.75, 0.25, 0.0, 0.0])
        accept, residual = correction(p, q)
        torch.testing.assert_close(accept, torch.tensor([1 / 6, 1.0, 0.0, 0.0]))
        torch.testing.assert_close(residual, torch.tensor([0.0, 0.125, 0.5, 0.0]))
        self.assertEqual(compare(p, q)["draft_tv"], 0.625)
        self.assertEqual(compare(p, p)["accept_probability"], 1)
        self.assertEqual(compare(p, torch.tensor([0, 0, 0, 1]))["accept_probability"], 0)

    def test_invalid_probabilities(self):
        p = torch.tensor([0.5, 0.5])
        for bad in ([1.0], [0, 0], [0.5, 0.6], [-1, 2], [float("nan"), 0], [float("inf"), 0]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare(p, torch.tensor(bad))

    def test_integer_point_mass_does_not_truncate_acceptance(self):
        row = compare(torch.tensor([0.5, 0.5]), torch.tensor([1, 0]))
        self.assertEqual(row["accept_probability"], 0.5)
        self.assertEqual(row["raw_weight_tv"], 0)

    def test_softmax_roundoff_is_recorded_before_renormalization(self):
        p = torch.tensor([0.5, 0.5])
        row = compare(p * 1.000025, p)
        self.assertAlmostEqual(row["target_softmax_sum"], 1.000025, places=6)
        self.assertEqual(row["output_tv"], 0)
        self.assertEqual(row["accept_probability"], 1)
        p = torch.tensor([0.75, 0.25])
        row = compare(p * 1.000025, p.flip(0))
        self.assertLess(row["output_tv"], 1e-12)
        self.assertAlmostEqual(row["raw_weight_tv"], 0.00000625, places=7)

    def test_sampler_replay_and_private_rng(self):
        draft, target = self.fixed_pair([0.75, 0.25], [0.25, 0.75])
        before = torch.random.get_rng_state()
        sample = sample_check(draft, target, 1.0, 512, 13)
        self.assertEqual(sample, sample_check(draft, target, 1.0, 512, 13))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertAlmostEqual(sample["event_probabilities"][0], 0.75)
        for key in ("direct_counts", "speculative_counts"):
            self.assertEqual(sum(sample[key][:-1]), 512)
            self.assertEqual(sample[key][0], sample[key][-1])
        self.assertEqual(check_frequencies([{"sampling": sample}], 512)["tests"], 15)
        # A broken decoder that always accepts q should fail the same check.
        with patch("speculative._verify", return_value=(1, None, None)):
            broken = sample_check(draft, target, 1.0, 512, 13)
        with self.assertRaises(AssertionError):
            check_frequencies([{"sampling": broken}], 512)

    def test_sampler_always_accepts_or_always_replaces(self):
        for q, expected in (([1, 0], 100), ([0, 1], 0)):
            draft, target = self.fixed_pair([1, 0], q)
            sample = sample_check(draft, target, 1.0, 100, 7)
            self.assertEqual(sample["accepted"], expected)
            self.assertEqual(sample["speculative_counts"][0], 100)
            self.assertEqual(sample["max_frequency_error"], 0)
            self.assertEqual(target.output.past_key_values.get_seq_length(), 2)
            with self.assertRaises(ValueError):
                target(self.ids.clone(), None)

    def test_tiny_pair_with_real_baseline_extension(self):
        with patch("verify_distribution.encode", return_value=self.ids):
            report = check_decoders(self.draft, self.target, None, "test", seed=7)
            rows = check_prompt(self.draft, self.target, None, "test", samples=10, seed=42)
        self.assertEqual(report["greedy_k_matched"], [1, 2, 4, 8])
        self.assertGreater(report["sample"]["rounds"], 1)
        self.assertEqual([row["temperature"] for row in rows], list(TEMPERATURES) * 2)
        self.assertEqual([len(row["prefix_ids"]) for row in rows], [2, 2, 5, 5])
        seeds = [row["sampling"]["direct_first_seed"] for row in rows]
        self.assertEqual(seeds, [42, 62, 82, 102])
        for row in rows:
            self.assertGreater(row["draft_tv"], 0)
            self.assertLess(row["output_tv"], 1e-12)


if __name__ == "__main__":
    unittest.main()
