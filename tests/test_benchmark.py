"""Checks for the pairing and denominators used in the experiment."""

import unittest
from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel, Qwen3Config, Qwen3ForCausalLM

from analyze import paired, select_micro, summarize
from baseline import generate_baseline
from benchmark import schedule
from models import enable_static_compile
from report import _run_label, holm_adjust
from speculative import generate_speculative


MICRO = {"c": 0.25, "v": {"3": 1.5}}


def block(pid, seconds, n=8):
    base = dict(k=0, output_tokens=8, decode_s=8, elapsed_s=10, stop_reason="length")
    spec = dict(k=2, output_tokens=n, decode_s=seconds, elapsed_s=seconds + 3,
                stop_reason="eos" if n < 8 else "length", target_calls=4, rounds=3,
                accepted=3, tested=5, proposed=6, draft_s=1, verify_s=1, other_s=seconds - 2)
    return dict(id=pid, task="code", temperature=0.8, runs=[spec, base])


class BenchmarkTests(unittest.TestCase):
    def test_schedule(self):
        options = ([{"id": "a"}, {"id": "b"}], [0, 0.8], 3, 5, 42)
        blocks = schedule(*options)
        self.assertEqual(blocks, schedule(*options))
        self.assertEqual(len(blocks), 16)
        seeds = set()
        for *_, methods in blocks:
            self.assertCountEqual([k for k, _ in methods], [0, 1, 2, 4, 8])
            seeds.update(seed for _, seed in methods)
        self.assertEqual(len(seeds), 80)
        # Seeds for T=0.8 must stay identical even when extra temperatures are added.
        wider = schedule([{"id": "a"}, {"id": "b"}], [0, 0.6, 0.8, 1.0], 3, 5, 42)
        seeds_narrow = {
            (p["id"], t, rep, k): s
            for p, t, rep, ms in blocks if t == 0.8 for k, s in ms
        }
        seeds_wide = {
            (p["id"], t, rep, k): s
            for p, t, rep, ms in wider if t == 0.8 for k, s in ms
        }
        self.assertEqual(seeds_narrow, seeds_wide)

    def test_one_token_eos_does_not_corrupt_decode_speedup(self):
        one_tok = block("a", 0.002, n=1)
        normal = block("b", 16, n=8)
        m = paired(one_tok["runs"][1], one_tok["runs"][0], MICRO)
        self.assertEqual(m["one_token_eos"], 1)
        self.assertIsNone(m["decode_x"])
        self.assertIsNone(m["alpha"])
        self.assertIsNone(m["calibrated_x"])
        self.assertIsNotNone(m["e2e_x"])
        _, summary = summarize([one_tok, normal], MICRO, 8)
        row = next(r for r in summary if r["task"] == "all")
        self.assertEqual(row["valid_decode_prompts"], 1)
        self.assertAlmostEqual(row["decode_x"], 0.5)

    def test_select_micro_matches_midpoint(self):
        cfg = {"micro": {"64": {"c": 0.5}, "256": {"c": 0.4}}, "args": {"max_new_tokens": 64}}
        _, chosen_short = select_micro(cfg, [{"input_tokens": 50}])
        self.assertEqual(chosen_short, 64)
        cfg_long = {"micro": {"64": {"c": 0.5}, "256": {"c": 0.4}}, "args": {"max_new_tokens": 128}}
        _, chosen_long = select_micro(cfg_long, [{"input_tokens": 120}])
        self.assertEqual(chosen_long, 256)

    def test_holm_adjust_preserves_none_and_monotonicity(self):
        adj = holm_adjust([0.04, None, 0.01, 0.03])
        self.assertIsNone(adj[1])
        self.assertAlmostEqual(adj[2], 0.03)
        self.assertAlmostEqual(adj[3], 0.06)
        self.assertAlmostEqual(adj[0], 0.06)

    def test_early_eos_and_fused_cost(self):
        spec, base = block("a", 2, n=4)["runs"]
        metrics = paired(base, spec, MICRO)
        self.assertEqual(metrics["decode_x"], 2)
        self.assertEqual(metrics["e2e_x"], 1)
        self.assertEqual(metrics["alpha"], 3 / 5)
        self.assertEqual(metrics["utilization"], 1 / 2)
        self.assertAlmostEqual(metrics["calibrated_x"], (1 + 0.6 + 0.36) / 2)
        spec["accepted"] = spec["tested"]
        self.assertEqual(paired(base, spec, MICRO)["ideal_x"], 2)

    def test_prompt_weighting_and_pooled_throughput(self):
        blocks = [block("a", 2, n=4), block("a", 4), block("b", 16)]
        prompts, summary = summarize(blocks, MICRO, 8)
        row = next(r for r in summary if r["task"] == "all")
        self.assertEqual(len(prompts), 2)
        self.assertEqual((row["prompts"], row["pairs"]), (2, 3))
        self.assertAlmostEqual(row["decode_x"], 1)
        self.assertAlmostEqual(row["pooled_e2e_x"], (20 / 31) / (24 / 30))
        self.assertEqual((row["decode_x_lo"], row["decode_x_hi"]), (0.5, 2))

    def test_static_cache_matches_dynamic_for_baseline_and_speculative(self):
        torch.manual_seed(0)
        cfg = Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            head_dim=8, max_position_embeddings=64,
        )
        draft_dyn = Qwen3ForCausalLM(cfg).eval()
        target_dyn = Qwen3ForCausalLM(cfg).eval()
        draft_sta = Qwen3ForCausalLM(cfg).eval()
        target_sta = Qwen3ForCausalLM(cfg).eval()
        draft_sta.load_state_dict(draft_dyn.state_dict())
        target_sta.load_state_dict(target_dyn.state_dict())
        enable_static_compile(draft_sta, max_cache_len=48, compile_mode=None)
        enable_static_compile(target_sta, max_cache_len=48, compile_mode=None)

        ids = torch.tensor([[1, 2, 3, 4, 5]])
        b_dyn = generate_baseline(target_dyn, ids, max_new_tokens=10, mode="greedy")
        b_sta = generate_baseline(target_sta, ids, max_new_tokens=10, mode="greedy")
        self.assertEqual(b_dyn.token_ids, b_sta.token_ids)
        for k in (1, 2, 4):
            s_dyn = generate_speculative(draft_dyn, target_dyn, ids, k=k, max_new_tokens=10, mode="greedy")
            s_sta = generate_speculative(draft_sta, target_sta, ids, k=k, max_new_tokens=10, mode="greedy")
            self.assertEqual(s_dyn.token_ids, b_dyn.token_ids)
            self.assertEqual(s_sta.token_ids, b_dyn.token_ids)
            s_smp_dyn = generate_speculative(draft_dyn, target_dyn, ids, k=k, max_new_tokens=10, mode="sample", seed=7)
            s_smp_sta = generate_speculative(draft_sta, target_sta, ids, k=k, max_new_tokens=10, mode="sample", seed=7)
            self.assertEqual(s_smp_dyn.token_ids, s_smp_sta.token_ids)

    def test_gpt2_greedy_equivalence_and_report_labels(self):
        torch.manual_seed(1)
        cfg = GPT2Config(vocab_size=64, n_positions=64, n_embd=32, n_layer=2, n_head=4)
        draft = GPT2LMHeadModel(cfg).eval()
        target = GPT2LMHeadModel(cfg).eval()
        ids = torch.tensor([[2, 4, 6, 8]])
        base = generate_baseline(target, ids, max_new_tokens=8, mode="greedy")
        spec = generate_speculative(draft, target, ids, k=4, max_new_tokens=8, mode="greedy")
        self.assertEqual(spec.token_ids, base.token_ids)
        lbl_gpt2 = _run_label(Path("cloud-gpt2"), {
            "draft": "openai-community/gpt2", "target": "openai-community/gpt2-xl",
            "hardware": "NVIDIA GeForce RTX 5090",
            "args": {"device": "cuda", "dtype": "bf16", "max_new_tokens": 64},
        })
        self.assertEqual(lbl_gpt2, "GPT-2 124M->1.5B (RTX 5090, BF16)")
        lbl_comp = _run_label(Path("cloud-q06-compiled"), {
            "draft": "Qwen/Qwen3-0.6B-Base", "target": "Qwen/Qwen3-8B-Base",
            "hardware": "NVIDIA GeForce RTX 5090",
            "args": {"device": "cuda", "dtype": "bf16", "compile": "reduce-overhead", "max_new_tokens": 64},
        })
        self.assertEqual(lbl_comp, "Qwen3 0.6B->8B (RTX 5090, BF16, compile)")
