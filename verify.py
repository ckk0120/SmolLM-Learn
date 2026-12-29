"""Run baseline and KV-cache acceptance checks against both pinned SmolLM2 checkpoints."""

import argparse
import json
import platform
from pathlib import Path

import torch
import transformers

from baseline import (
    DEFAULT_PROMPT,
    add_runtime_args,
    configure_runtime,
    generate_baseline,
)
from models import (
    DRAFT,
    REVISIONS,
    TARGET,
    encode,
    forward_tokens,
    load_pair,
    probabilities,
    score_block,
    truncate_cache,
)

PROMPTS = (DEFAULT_PROMPT, "Once upon a time,", "def square(x):\n    return")
BUDGET = 16
LOGIT_ATOL = 1e-4
PROB_ATOL = 1e-5


def compare(actual, expected, label, *, strict=True):
    """Use absolute tolerances so near-zero and large entries face the same test."""
    result = {}
    for key, x, y, atol in (
        ("logits", actual, expected, LOGIT_ATOL),
        ("probabilities", probabilities(actual), probabilities(expected), PROB_ATOL),
    ):
        if strict:
            torch.testing.assert_close(x, y, atol=atol, rtol=0, msg=lambda msg: f"{label} {key}: {msg}")
        result[key] = (x - y).abs().max().item()
    return result


@torch.inference_mode()
def check_cache(model, tokenizer, *, strict=True):
    prefix = encode(tokenizer, DEFAULT_PROMPT, model.device)
    proposals = encode(tokenizer, " Paris, the capital city", model.device)
    replacement = encode(tokenizer, " London and", model.device)
    length, k = prefix.size(1), proposals.size(1)

    # Independent, uncached reference includes the row predicting proposal 0.
    full = model(input_ids=torch.cat([prefix, proposals], dim=1), use_cache=False)
    reference = full.logits[0, length - 1 :].float()
    last, cache = forward_tokens(model, prefix, last_only=True)
    block = score_block(model, cache, last[-1], proposals)
    if cache.get_seq_length() != length + k:
        raise AssertionError("Block verification did not append all proposals")

    first, step_cache = forward_tokens(model, prefix, last_only=True)
    step_rows = [first]
    for token in proposals.split(1, dim=1):
        row, step_cache = forward_tokens(model, token, step_cache)
        step_rows.append(row)
    errors = {
        "block_vs_full": compare(block, reference, "block vs full", strict=strict),
        "block_vs_step": compare(block, torch.cat(step_rows), "block vs step", strict=strict),
    }

    # Rebuild a candidate branch before each rollback. A different suffix makes
    # reuse of a rejected token observable even if the output length is correct.
    for accepted in (0, k // 2):
        last, branch = forward_tokens(model, prefix, last_only=True)
        score_block(model, branch, last[-1], proposals)
        keep = length + accepted
        if replacement[0, 0] == proposals[0, accepted]:
            raise AssertionError("The replacement must differ from the rejected token")
        truncate_cache(branch, keep)
        if branch.get_seq_length() != keep:
            raise AssertionError("Incorrect length after rollback")
        tail, branch = forward_tokens(model, replacement, branch)
        ids = torch.cat([prefix, proposals[:, :accepted], replacement], dim=1)
        fresh = model(input_ids=ids, use_cache=False).logits[0, keep:].float()
        if branch.get_seq_length() != ids.size(1):
            raise AssertionError("Incorrect length after resuming")
        errors[f"rollback_after_{accepted}_vs_full"] = compare(tail, fresh, f"keep={keep}", strict=strict)
    return {
        "prefix_ids": prefix[0].tolist(),
        "proposal_ids": proposals[0].tolist(),
        "replacement_ids": replacement[0].tolist(),
        "block_shape": list(block.shape),
        "max_abs_error": errors,
    }


@torch.inference_mode()
def check_greedy(target, tokenizer, prompt):
    ids = encode(tokenizer, prompt, target.device)
    ours = generate_baseline(target, ids, max_new_tokens=BUDGET)
    native = target.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=BUDGET,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )[0, ids.size(1) :].tolist()
    if ours.token_ids != native:
        pos = next(
            (i for i, (x, y) in enumerate(zip(ours.token_ids, native)) if x != y),
            min(len(ours.token_ids), len(native)),
        )
        raise AssertionError(
            f"{prompt!r}: mismatch at index {pos}, ours={ours.token_ids}, native={native}"
        )
    if ours.target_calls != len(native):
        raise AssertionError("Expected exactly one forward per emitted token")
    return {
        "prompt": prompt,
        "matches_native": True,
        "token_ids": native,
        "target_calls": ours.target_calls,
        "stop_reason": ours.stop_reason,
    }


def verify(args):
    draft, target, tok = load_pair(args.device, offline=args.offline)
    greedy = [check_greedy(target, tok, prompt) for prompt in PROMPTS]
    ids = encode(tok, DEFAULT_PROMPT, target.device)
    sampling = dict(mode="sample", max_new_tokens=BUDGET, seed=42, temperature=0.8)
    first = generate_baseline(target, ids, **sampling)
    second = generate_baseline(target, ids, **sampling)
    if first.token_ids != second.token_ids:
        raise AssertionError("Seeded sampling differed on the same device")
    return {
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": str(target.device),
            "dtype": str(target.dtype),
            "threads": torch.get_num_threads(),
            "attention": getattr(target.config, "_attn_implementation", None),
        },
        "revisions": REVISIONS,
        "tokenizers": {
            "match": True,
            "vocab_size": len(tok),
            "special_ids": tok.all_special_ids,
            "bos": tok.bos_token_id,
            "eos": tok.eos_token_id,
            "pad": tok.pad_token_id,
        },
        "greedy_max_new_tokens": BUDGET,
        "greedy": greedy,
        "sample_replay": {
            **sampling,
            "prompt": DEFAULT_PROMPT,
            "identical": True,
            "token_ids": first.token_ids,
        },
        "absolute_tolerances": {"logits": LOGIT_ATOL, "probabilities": PROB_ATOL},
        "cache": {DRAFT: check_cache(draft, tok), TARGET: check_cache(target, tok)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--output", type=Path, help="Also save the successful checks as JSON")
    args = parser.parse_args()
    configure_runtime(args)
    report = json.dumps(verify(args), ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
