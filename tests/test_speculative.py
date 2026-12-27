"""Offline acceptance paths, sampling rules and multi-round KV alignment."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from baseline import generate_baseline
from speculative import _verify, generate_speculative


class TokenCache(list):
    def get_seq_length(self):
        return len(self)

    def crop(self, keep):
        del self[keep:]


class ScriptedModel:
    """One-hot transitions with a readable cache, using the same API as forward_tokens."""

    def __init__(self, transitions):
        self.config = SimpleNamespace(vocab_size=11, max_position_embeddings=32)
        self.generation_config = SimpleNamespace(eos_token_id=0)
        self.transitions = transitions
        self.calls = []

    def __call__(self, input_ids, past_key_values, logits_to_keep, **kwargs):
        cache = TokenCache() if past_key_values is None else past_key_values
        ids = input_ids[0].tolist()
        self.calls.append((list(cache), ids))
        cache.extend(ids)
        rows = torch.full((1, len(ids), 11), -torch.inf)
        for i, token in enumerate(ids):
            rows[0, i, self.transitions[token]] = 0
        return SimpleNamespace(logits=rows[:, -logits_to_keep:], past_key_values=cache)


class PathTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[1]])
        target = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 0, 8: 9, 9: 10, 10: 0}
        self.target = ScriptedModel(target)
        self.draft = ScriptedModel({**target, 1: 8, 3: 8})

    def test_three_paths_and_metrics(self):
        for mode in ("greedy", "sample"):
            with self.subTest(mode=mode):
                self.draft.calls.clear()
                self.target.calls.clear()
                result = generate_speculative(
                    self.draft, self.target, self.ids, k=3, mode=mode, max_new_tokens=10
                )
                self.assertEqual(result.token_ids, [2, 3, 4, 5, 6, 7, 0])
                self.assertEqual(result.stop_reason, "eos")
                self.assertEqual([r.rejected_at for r in result.rounds], [0, 1, None])
                self.assertEqual([r.proposal_ids for r in result.rounds], [[8, 9, 10], [3, 8, 9], [5, 6, 7]])
                self.assertEqual([r.output_ids for r in result.rounds], [[2], [3, 4], [5, 6, 7, 0]])
                self.assertEqual([r.replacement_id for r in result.rounds], [2, 4, None])
                self.assertEqual(result.rounds[-1].bonus_id, 0)
                self.assertEqual(self.target.calls, [
                    ([], [1]), ([1], [8, 9, 10]), ([1], [2, 3, 8, 9]), ([1, 2, 3], [4, 5, 6, 7]),
                ])
                self.assertEqual(self.draft.calls[3], ([1], [2]))
                self.assertEqual(self.draft.calls[6], ([1, 2, 3], [4]))
                stats = result.to_dict()
                self.assertEqual((result.accepted, result.proposed, result.tested), (4, 9, 6))
                self.assertEqual(stats["acceptance_rate"], 4 / 9)
                self.assertEqual(stats["tested"], 6)
                self.assertEqual(stats["conditional_acceptance_rate"], 4 / 6)
                self.assertEqual(stats["target_calls_per_token"], 4 / 7)
                self.assertEqual(result.target_calls, len(self.target.calls))
                self.assertEqual(result.draft_s, sum(r.draft_s for r in result.rounds))
                self.assertEqual(result.verify_s, sum(r.verify_s for r in result.rounds))
                self.assertLessEqual(result.draft_s + result.verify_s, result.decode_s)

    def test_eos_in_proposal_may_be_rejected(self):
        self.draft.transitions[1] = 0
        result = generate_speculative(self.draft, self.target, self.ids, k=8, max_new_tokens=2)
        self.assertEqual(result.rounds[0].proposal_ids, [0])
        self.assertEqual(result.token_ids, [2, 3])
        self.assertEqual(result.stop_reason, "length")
        self.assertEqual(self.target.calls, [([], [1]), ([1], [2])])

    def test_accepted_and_replacement_eos(self):
        for draft_id in (0, 8):
            self.draft.transitions[1] = draft_id
            self.target.transitions[1] = 0
            result = generate_speculative(
                self.draft, self.target, self.ids, k=2, mode="sample", max_new_tokens=5
            )
            self.assertEqual((result.token_ids, result.stop_reason), ([0], "eos"))
            self.assertIsNone(result.rounds[0].bonus_id)
            self.assertEqual(len(result.rounds), 1)

    def test_budget_and_all_accept_catch_up(self):
        zero = generate_speculative(self.draft, self.target, self.ids, max_new_tokens=0)
        self.assertIsNone(zero.to_dict()["acceptance_rate"])
        self.assertEqual(zero.tested, 0)
        self.assertIsNone(zero.to_dict()["conditional_acceptance_rate"])
        self.assertEqual((zero.target_calls, self.draft.calls, self.target.calls), (0, [], []))
        self.draft.transitions = self.target.transitions
        result = generate_speculative(self.draft, self.target, self.ids, k=2, max_new_tokens=5)
        self.assertEqual((result.token_ids, result.stop_reason), ([2, 3, 4, 5, 6], "length"))
        self.assertEqual(self.draft.calls[2], ([1, 2], [3, 4]))
        self.assertEqual([r.bonus_id for r in result.rounds], [4, None])
        self.assertEqual(self.target.calls[-1], ([1, 2, 3], [4, 5]))

    def test_multi_eos_list_stops_speculative(self):
        self.target.generation_config.eos_token_id = [0, 4]
        self.draft.transitions = self.target.transitions
        result = generate_speculative(self.draft, self.target, self.ids, k=4, max_new_tokens=10)
        self.assertEqual((result.token_ids, result.stop_reason), ([2, 3, 4], "eos"))
        self.assertIsNone(result.rounds[-1].bonus_id)

    def test_invalid_requests(self):
        for kwargs in (dict(k=0), dict(k=1.5), dict(k=True), dict(mode="bad"), dict(temperature=0),
                       dict(temperature=True), dict(max_new_tokens=-1), dict(max_new_tokens=True),
                       dict(max_new_tokens=32)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_speculative(self.draft, self.target, self.ids, **kwargs)

    def test_sampling_threshold_and_residual(self):
        # For candidate 0 the threshold is 1/2; only ID 2 has positive residual.
        p = torch.tensor([[0.25, 0.25, 0.5], [0.0, 1.0, 0.0]])
        q = [torch.tensor([0.5, 0.25, 0.25])]
        for u, expected in [(0.49, (1, None, 1)), (0.51, (0, 2, None))]:
            with patch("torch.rand", return_value=torch.tensor(u)):
                actual = _verify(p.log(), [0], q, 1.0, torch.Generator(), None, 2)
                self.assertEqual(actual, expected)
        with self.assertRaises(ValueError):
            _verify(p.log(), [0], [torch.tensor([0.0, 0.5, 0.5])], 1.0, torch.Generator(), None, 2)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = LlamaConfig(
            vocab_size=23, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
            bos_token_id=0, eos_token_id=None,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(91)
            cls.draft = LlamaForCausalLM(config).eval()
            cls.target = LlamaForCausalLM(config).eval()
        cls.ids = torch.tensor([[0, 4, 2]])

    def test_greedy_matches_baseline_with_real_kv(self):
        expected = generate_baseline(self.target, self.ids, max_new_tokens=11)
        for k in (1, 2, 4, 8):
            for draft in (self.draft, self.target):
                with self.subTest(k=k, identical=draft is self.target):
                    actual = generate_speculative(draft, self.target, self.ids, k=k, max_new_tokens=11)
                    self.assertEqual(actual.token_ids, expected.token_ids)
                    if draft is self.target:
                        self.assertEqual(actual.accepted, actual.proposed)

    def test_sample_replay_and_private_rng(self):
        before = torch.random.get_rng_state()
        options = dict(mode="sample", k=4, max_new_tokens=12, temperature=0.7, seed=17)
        first = generate_speculative(self.draft, self.target, self.ids, **options)
        second = generate_speculative(self.draft, self.target, self.ids, **options)
        self.assertEqual(first.token_ids, second.token_ids)
        self.assertEqual(first.output_tokens, 12)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
