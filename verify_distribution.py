"""Role C: verify conditional distributions at fixed SmolLM2 prefixes."""

import argparse
import json
import math
import platform
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers

from baseline import add_runtime_args, configure_runtime, generate_baseline
from enumerate_distribution import verify_exact
from models import REVISIONS, encode, forward_tokens, load_pair, probabilities
from speculative import generate_speculative
from verify import BUDGET, PROMPTS

TEMPERATURES = (0.8, 1.0)
SOFTMAX_SUM_ATOL = 1e-4
ATOL = 1e-12
TOP = 5
ALPHA = 0.001
BLOCK_SIZES = (1, 2, 4, 8)


@torch.inference_mode()
def check_decoders(draft, target, tokenizer, prompt, seed):
    """Exercise both live models, including B's multi-round cache handling."""
    ids = encode(tokenizer, prompt, target.device)
    baseline = generate_baseline(target, ids, max_new_tokens=BUDGET)
    for k in BLOCK_SIZES:
        greedy = generate_speculative(draft, target, ids, k=k, max_new_tokens=BUDGET)
        if greedy.token_ids != baseline.token_ids or greedy.stop_reason != baseline.stop_reason:
            raise AssertionError(f"Greedy mismatch for {prompt!r}, {k=}: {greedy.token_ids}")

    options = dict(k=4, mode="sample", max_new_tokens=BUDGET, temperature=0.8, seed=seed)
    sampled = generate_speculative(draft, target, ids, **options)
    if [x for r in sampled.rounds for x in r.output_ids] != sampled.token_ids:
        raise AssertionError("Round logs do not reconstruct the sampled output")
    # Rescore actual emitted prefixes without either KV cache. A rejection
    # requires surplus draft mass, a replacement requires positive residual.
    full = torch.cat((ids, ids.new_tensor([sampled.token_ids[:-1]])), dim=1)
    start = ids.size(1) - 1
    target_logits = target(input_ids=full, use_cache=False).logits[0, start:]
    draft_logits = draft(input_ids=full, use_cache=False).logits[0, start:]
    delta = probabilities(target_logits, 0.8) - probabilities(draft_logits, 0.8)
    replacements = 0
    for row in sampled.rounds:
        if row.rejected_at is None:
            continue
        pos = row.prefix_length - ids.size(1) + row.rejected_at
        rejected = row.proposal_ids[row.rejected_at]
        if not (delta[pos, rejected] < 0 and delta[pos, row.replacement_id] > 0):
            raise AssertionError(f"Invalid rejection/replacement at {prompt!r}, {pos=}")
        replacements += 1
    return {
        "prompt": prompt,
        "greedy_k_matched": list(BLOCK_SIZES),
        "greedy_token_ids": baseline.token_ids,
        "greedy_stop_reason": baseline.stop_reason,
        "sample": {
            **options,
            "token_ids": sampled.token_ids,
            "rounds": len(sampled.rounds),
            "replacements_checked": replacements,
            "bonus_tokens": sum(r.bonus_id is not None for r in sampled.rounds),
        },
    }


def normalized(weights):
    """Preserve A's FP32 softmax weights, then account for rounding in their sum."""
    weights = weights.to(device="cpu", dtype=torch.float64)
    total = weights.sum().item()
    if (
        weights.ndim != 1
        or (weights < 0).any()
        or not math.isclose(total, 1, abs_tol=SOFTMAX_SUM_ATOL)
    ):
        raise ValueError("Expected a finite probability vector")
    return weights / total, total


def correction(p, q):
    """Acceptance thresholds and unnormalized weights passed to multinomial."""
    accept = torch.zeros_like(q)
    support = q > 0
    accept[support] = (p[support] / q[support]).clamp(max=1)
    return accept, (p - q).clamp(min=0)


def integrate(p, q, proposal_law):
    """Use p,q for the decision and the normalized draft law for the draw."""
    accept, residual = correction(p, q)
    accept, residual = accept.double(), residual.double()
    if residual.sum() == 0:
        residual = p.double()  # B's numerical fallback, unreachable for exact p=q
    accepted = proposal_law * accept
    rejected = (proposal_law * (1 - accept)).sum().item()
    return accepted + rejected * (residual / residual.sum()), rejected


class FixedPrefix:
    """Reuse a real prefill only for one-token requests at exactly these IDs."""

    def __init__(self, model, ids):
        self.ids = ids
        self.config = model.config
        self.generation_config = model.generation_config
        rows, cache = forward_tokens(model, ids, last_only=True)
        self.output = SimpleNamespace(logits=rows.unsqueeze(0), past_key_values=cache)

    def __call__(self, input_ids, past_key_values, **kwargs):
        # With budget 1 neither decoder appends anything. Rejection only
        # crops back to the existing prefix length, leaving the KV unchanged.
        if input_ids is not self.ids or past_key_values is not None:
            raise ValueError("FixedPrefix only supports the initial prefill")
        return self.output


def sample_check(draft, target, temperature, samples, seed):
    """Exercise both public decoders with disjoint streams of one-token draws."""
    ids = target.ids
    options = dict(mode="sample", temperature=temperature, max_new_tokens=1)
    direct, output = [], []
    accepted = 0
    for i in range(samples):
        a = generate_baseline(target, ids, seed=seed + 2 * i, **options)
        b = generate_speculative(draft, target, ids, k=1, seed=seed + 2 * i + 1, **options)
        direct.append(a.token_ids[0])
        output.append(b.token_ids[0])
        accepted += b.accepted

    # Group only for reporting, after full-vocabulary sampling. Also check the
    # set where the draft undersupplies probability, including rare tokens.
    p, _ = normalized(probabilities(target.output.logits[0, -1], temperature))
    q, _ = normalized(probabilities(draft.output.logits[0, -1], temperature))
    top = p.topk(min(TOP, p.numel())).indices
    deficit = p > q

    def events(weights):
        head = weights[top]
        rest = weights.sum() - head.sum()
        return torch.cat((head, torch.stack((rest, weights[deficit].sum()))))

    expected = events(p)
    direct_counts = events(torch.bincount(torch.tensor(direct), minlength=p.numel()))
    output_counts = events(torch.bincount(torch.tensor(output), minlength=p.numel()))
    max_error = max(
        (direct_counts.double() / samples - expected).abs().max().item(),
        (output_counts.double() / samples - expected).abs().max().item(),
        abs((samples - accepted) / samples - (p - q).abs().sum().item() / 2),
    )
    return {
        "direct_first_seed": seed,
        "speculative_first_seed": seed + 1,
        "accepted": accepted,
        "top_ids": top.tolist(),
        "event_probabilities": expected.tolist(),
        "direct_counts": direct_counts.tolist(),
        "speculative_counts": output_counts.tolist(),
        "max_frequency_error": max_error,
    }


def compare(target_weights, draft_weights):
    """Integrate both paths over the full vocabulary at a single prefix."""
    if target_weights.shape != draft_weights.shape:
        raise ValueError("Expected matching vocabularies")
    p, p_sum = normalized(target_weights)
    q, q_sum = normalized(draft_weights)
    output, reject_prob = integrate(p, q, q)
    # B uses the original FP32 ratios and differences. Integrate them with
    # ideal categorical and uniform draws, separately from the FP64 identity.
    raw_output, _ = integrate(target_weights.float().cpu(), draft_weights.float().cpu(), q)
    draft_tv = (q - p).abs().sum().item() / 2
    output_tv = (output - p).abs().sum().item() / 2
    if output_tv > ATOL or abs(reject_prob - draft_tv) > ATOL:
        raise AssertionError(f"Distribution mismatch: {draft_tv=}, {reject_prob=}, {output_tv=}")
    return {
        "target_softmax_sum": p_sum,
        "draft_softmax_sum": q_sum,
        "draft_tv": draft_tv,
        "accept_probability": 1 - reject_prob,
        "output_tv": output_tv,
        "max_abs_error": (output - p).abs().max().item(),
        "raw_weight_tv": (raw_output - p).abs().sum().item() / 2,
    }


@torch.inference_mode()
def check_prompt(draft, target, tokenizer, prompt, *, samples, seed):
    """Use the same token IDs for both models, including the extended prefix."""
    ids = encode(tokenizer, prompt, target.device)
    extension = generate_baseline(target, ids, mode="greedy", max_new_tokens=3)
    prefixes = [ids]
    if extension.stop_reason != "eos":
        prefixes.append(torch.cat((ids, ids.new_tensor([extension.token_ids])), dim=1))

    results = []
    for prefix in prefixes:
        fixed_target = FixedPrefix(target, prefix)
        fixed_draft = FixedPrefix(draft, prefix)
        for temperature in TEMPERATURES:
            p = probabilities(fixed_target.output.logits[0, -1], temperature)
            q = probabilities(fixed_draft.output.logits[0, -1], temperature)
            first_seed = seed + 2 * samples * len(results)
            results.append({
                "prompt": prompt,
                "prefix_ids": prefix[0].tolist(),
                "temperature": temperature,
                **compare(p, q),
                "sampling": sample_check(fixed_draft, fixed_target, temperature, samples, first_seed),
            })
    return results


def check_frequencies(rows, samples):
    # Two samplers per event, plus the rejection rate, across every prefix.
    tests = sum(2 * len(row["sampling"]["event_probabilities"]) + 1 for row in rows)
    bound = math.sqrt(math.log(2 * tests / ALPHA) / (2 * samples))
    error = max(row["sampling"]["max_frequency_error"] for row in rows)
    if error > bound:
        raise AssertionError(f"Frequency error {error} exceeds Hoeffding bound {bound}")
    return {
        "samples_per_method_per_case": samples,
        "seed_stride": 2,
        "max_new_tokens": 1,
        "k": 1,
        "event_order": "top_ids in order, all remaining IDs, set {i: p[i] > q[i]}",
        "tests": tests,
        "family_alpha": ALPHA,
        "hoeffding_bound": bound,
        "max_frequency_error": error,
    }


def verify(args):
    if args.samples < 1:
        raise ValueError("--samples must be positive")
    exact = verify_exact()
    draft, target, tokenizer = load_pair(args.device, offline=args.offline)
    rows = []
    for prompt in PROMPTS:
        first_seed = args.seed + 2 * args.samples * len(rows)
        rows.extend(
            check_prompt(draft, target, tokenizer, prompt, samples=args.samples, seed=first_seed)
        )
    live_seed = args.seed + 2 * args.samples * len(rows)
    return {
        "exact": exact,
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": str(target.device),
            "dtype": str(target.dtype),
            "threads": torch.get_num_threads(),
        },
        "revisions": REVISIONS,
        "vocab_size": len(tokenizer),
        "softmax_sum_tolerance": SOFTMAX_SUM_ATOL,
        "tv_tolerance": ATOL,
        "decoders": [
            check_decoders(draft, target, tokenizer, prompt, live_seed + i)
            for i, prompt in enumerate(PROMPTS)
        ],
        "sampling": check_frequencies(rows, args.samples),
        "comparisons": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--samples", type=int, default=4096, help="Draws per method and case")
    parser.add_argument("--seed", type=int, default=42, help="First of the distinct RNG seeds")
    parser.add_argument("--output", type=Path, help="Save successful checks as JSON")
    args = parser.parse_args()
    configure_runtime(args)
    report = json.dumps(verify(args), ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
