"""Offline contract tests using a tiny, randomly initialized Llama and tokenizer."""

import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from baseline import generate_baseline
from models import (
    check_tokenizers,
    encode,
    forward_tokens,
    probabilities,
    score_block,
    truncate_cache,
)


def make_tokenizer(vocab=None, split=False, eos="<eos>"):
    backend = Tokenizer(models.WordLevel(vocab or {"<eos>": 0, "a": 1, "b": 2}, unk_token="a"))
    if split:
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token=eos)


class TokenizerTests(unittest.TestCase):
    def test_compatibility(self):
        check_tokenizers(make_tokenizer(), make_tokenizer())
        with self.assertRaisesRegex(ValueError, "mappings"):
            check_tokenizers(make_tokenizer(), make_tokenizer({"<eos>": 0, "b": 1, "a": 2}))
        with self.assertRaisesRegex(ValueError, "Special"):
            check_tokenizers(make_tokenizer(), make_tokenizer(eos="b"))
        with self.assertRaisesRegex(ValueError, "rules"):
            check_tokenizers(make_tokenizer(), make_tokenizer(split=True))

    def test_empty_prompt(self):
        with self.assertRaises(ValueError):
            encode(make_tokenizer(split=True), "")


class DecodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = LlamaConfig(
            vocab_size=23,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=32,
            bos_token_id=0,
            eos_token_id=0,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(91)
            cls.model = LlamaForCausalLM(config).eval()
        cls.ids = torch.tensor([[0, 4, 2]])

    def test_budget_and_calls(self):
        with patch.object(self.model, "forward", wraps=self.model.forward) as forward:
            zero = generate_baseline(self.model, self.ids, max_new_tokens=0)
            self.assertEqual(zero.token_ids, [])
            self.assertIsNone(zero.to_dict()["target_calls_per_token"])
            self.assertEqual(forward.call_count, 0)
            with patch.object(self.model.generation_config, "eos_token_id", None):
                result = generate_baseline(self.model, self.ids, max_new_tokens=4)
            self.assertEqual(result.output_tokens, 4)
            self.assertEqual(result.stop_reason, "length")
            self.assertEqual(result.target_calls, forward.call_count)
            self.assertEqual(
                [c.kwargs["input_ids"].size(1) for c in forward.call_args_list], [3, 1, 1, 1]
            )
            self.assertIsNone(result.to_dict()["acceptance_rate"])

    def test_eos_zero_stops_immediately(self):
        rows = torch.tensor([[9.0, 1.0, 2.0]])
        with patch("baseline.forward_tokens", return_value=(rows, None)) as forward:
            result = generate_baseline(self.model, self.ids, max_new_tokens=5)
            self.assertEqual((result.token_ids, result.stop_reason), ([0], "eos"))
            forward.assert_called_once()

    def test_multi_eos_list_stops_immediately(self):
        rows = torch.tensor([[1.0, 2.0, 9.0]])
        with (
            patch.object(self.model.generation_config, "eos_token_id", [0, 2]),
            patch("baseline.forward_tokens", return_value=(rows, None)) as forward,
        ):
            result = generate_baseline(self.model, self.ids, max_new_tokens=5)
            self.assertEqual((result.token_ids, result.stop_reason), ([2], "eos"))
            forward.assert_called_once()

    def test_sampling_uses_full_distribution_and_private_rng(self):
        before = torch.random.get_rng_state()
        actual = generate_baseline(
            self.model, self.ids, max_new_tokens=5, mode="sample", temperature=0.7, seed=13
        )
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        rng = torch.Generator().manual_seed(13)
        ids = self.ids
        with torch.inference_mode():
            for _ in range(5):
                logits = self.model(input_ids=ids, use_cache=False).logits[0, -1]
                token = torch.multinomial(torch.softmax(logits / 0.7, dim=-1), 1, generator=rng)
                ids = torch.cat((ids, token.view(1, 1)), dim=1)
                if token.item() == 0:
                    break
        self.assertEqual(actual.token_ids, ids[0, self.ids.size(1) :].tolist())

    def test_invalid_requests(self):
        for kwargs in (
            dict(max_new_tokens=-1),
            dict(max_new_tokens=True),
            dict(max_new_tokens=30),
            dict(mode="beam"),
            dict(mode="sample", temperature=0),
            dict(mode="sample", temperature=True),
            dict(temperature=float("nan")),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_baseline(self.model, self.ids, **kwargs)
        for ids in (self.ids[0], self.ids[:, :0], self.ids.expand(2, -1)):
            with self.assertRaises(ValueError):
                forward_tokens(self.model, ids)
        for bad_temp in (float("inf"), True):
            with self.assertRaises(ValueError):
                probabilities(torch.ones(2), bad_temp)

    @torch.inference_mode()
    def test_block_alignment_and_rollback(self):
        for k in (1, 2, 4, 8):
            proposals = torch.arange(5, 5 + k).unsqueeze(0)
            full = torch.cat((self.ids, proposals), dim=1)
            expected = self.model(input_ids=full, use_cache=False).logits[0, self.ids.size(1) - 1 :]
            for accepted in sorted({0, k // 2, k}):
                with self.subTest(k=k, accepted=accepted):
                    last, cache = forward_tokens(self.model, self.ids, last_only=True)
                    rows = score_block(self.model, cache, last[-1], proposals)
                    self.assertEqual(rows.shape, (k + 1, 23))
                    torch.testing.assert_close(rows, expected)
                    torch.testing.assert_close(probabilities(rows).sum(-1), torch.ones(k + 1))
                    keep = self.ids.size(1) + accepted
                    truncate_cache(cache, keep)
                    suffix = torch.tensor([[16, 17]])
                    tail, _ = forward_tokens(self.model, suffix, cache)
                    fresh = torch.cat((full[:, :keep], suffix), dim=1)
                    ref = self.model(input_ids=fresh, use_cache=False).logits[0, keep:]
                    torch.testing.assert_close(tail, ref)

    def test_truncate_bounds_and_reuse(self):
        expected, cache = forward_tokens(self.model, self.ids)
        for bad in (-1, 4, 1.5, True):
            with self.assertRaises(ValueError):
                truncate_cache(cache, bad)
        self.assertEqual(cache.get_seq_length(), 3)
        truncate_cache(cache, 0)
        self.assertEqual(cache.get_seq_length(), 0)
        actual, _ = forward_tokens(self.model, self.ids, cache)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
