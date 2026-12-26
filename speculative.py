"""Single-sequence speculative decoding with separate draft and target KV caches."""

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch

from baseline import DEFAULT_PROMPT, DecodeResult, add_runtime_args, configure_runtime, timestamp
from models import (
    DRAFT, REVISIONS, TARGET, encode, forward_tokens, load_pair, probabilities,
    score_block, truncate_cache,
)


@dataclass
class RoundLog:
    prefix_length: int
    proposal_ids: list[int]
    accepted: int
    rejected_at: int | None  # Zero-based; later proposals are discarded, not tested.
    replacement_id: int | None
    bonus_id: int | None
    output_ids: list[int]
    draft_s: float
    verify_s: float


@dataclass
class SpeculativeResult(DecodeResult):
    draft_s: float = 0.0
    verify_s: float = 0.0
    rounds: list[RoundLog] = field(default_factory=list)


def _draw(weights, rng):
    return torch.multinomial(weights, 1, generator=rng).item()


def _verify(scores, proposals, draft_probs, temperature, rng, eos, remaining):
    """Return the accepted prefix length, optional replacement and optional bonus."""
    if rng is None:
        choices = scores.argmax(dim=-1).tolist()
        for i, token in enumerate(proposals):
            if token != choices[i]:
                return i, choices[i], None
    else:
        target_probs = probabilities(scores, temperature)
        for i, token in enumerate(proposals):
            p, q = target_probs[i], draft_probs[i]
            # q[token] is positive because this token was sampled from q.
            if torch.rand((), device=p.device, generator=rng) >= p[token] / q[token]:
                # multinomial normalizes nonnegative weights. Only a rounding
                # discrepancy between nearly identical distributions can empty them.
                residual = (p - q).clamp_min(0)
                return i, _draw(residual if residual.sum() > 0 else p, rng), None

    n = len(proposals)
    if n == remaining or proposals[-1] == eos:
        return n, None, None
    bonus = choices[n] if rng is None else _draw(target_probs[n], rng)
    return n, None, bonus


@torch.inference_mode()
def generate_speculative(
    draft,
    target,
    input_ids: torch.Tensor,
    *,
    k: int = 4,
    max_new_tokens: int = 32,
    mode: str = "greedy",
    temperature: float = 1.0,
    seed: int = 42,
) -> SpeculativeResult:
    """Generate new IDs only. Pass the models in load_pair() order."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if mode not in ("greedy", "sample"):
        raise ValueError("mode must be greedy or sample")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if input_ids.ndim != 2 or input_ids.size(0) != 1 or not input_ids.size(1):
        raise ValueError("Expected non-empty input_ids of shape [1, T]")
    if draft.config.vocab_size != target.config.vocab_size:
        raise ValueError("Draft and target vocabularies must match")
    if any(input_ids.size(1) + max_new_tokens > m.config.max_position_embeddings
           for m in (draft, target)):
        raise ValueError("Prompt plus output budget exceeds the context window")
    result = SpeculativeResult([], "length", 0, 0.0, 0.0)
    if not max_new_tokens:
        return result

    device = input_ids.device
    rng = torch.Generator(device=device).manual_seed(seed) if mode == "sample" else None
    eos = target.generation_config.eos_token_id
    start = timestamp(device)
    target_rows, target_kv = forward_tokens(target, input_ids, last_only=True)
    result.target_calls = 1
    draft_rows, draft_kv = forward_tokens(draft, input_ids, last_only=True)
    prefilled = timestamp(device)
    result.prefill_s = prefilled - start

    while result.output_tokens < max_new_tokens:
        begin = timestamp(device)
        prefix = input_ids.size(1) + result.output_tokens
        remaining = max_new_tokens - result.output_tokens
        # The last proposal is sampled but never fed back during drafting. After
        # all-accept, catch it up together with the bonus in one draft forward.
        if result.output_tokens:
            missing = prefix - draft_kv.get_seq_length()
            tail = input_ids.new_tensor([result.token_ids[-missing:]])
            draft_rows, draft_kv = forward_tokens(draft, tail, draft_kv, last_only=True)
        proposals, draft_probs = [], []
        for i in range(min(k, remaining)):
            if i:
                last = input_ids.new_tensor([[proposals[-1]]])
                draft_rows, draft_kv = forward_tokens(draft, last, draft_kv)
            if rng is None:
                token = draft_rows[-1].argmax().item()
            else:
                q = probabilities(draft_rows[-1], temperature)
                draft_probs.append(q)
                token = _draw(q, rng)
            proposals.append(token)
            if token == eos:
                break
        drafted = timestamp(device)

        # The final proposal needs a score, but not a KV entry or bonus logits
        # if accepting it would stop generation. Prefill may already suffice.
        terminal = len(proposals) == remaining or proposals[-1] == eos
        block = proposals[:-1] if terminal else proposals
        if not result.output_tokens:
            scores = target_rows
            if block:
                scores = score_block(target, target_kv, target_rows[-1], input_ids.new_tensor([block]))
                result.target_calls += 1
        else:
            # Fuse the previous replacement/bonus and new proposals in one call.
            pending = input_ids.new_tensor([[result.token_ids[-1], *block]])
            scores, target_kv = forward_tokens(target, pending, target_kv)
            result.target_calls += 1
        accepted, replacement, bonus = _verify(
            scores, proposals, draft_probs, temperature, rng, eos, remaining
        )
        emitted = proposals[:accepted]
        if replacement is not None:
            truncate_cache(target_kv, prefix + accepted)
            truncate_cache(draft_kv, prefix + accepted)
            emitted.append(replacement)
        elif bonus is not None:
            emitted.append(bonus)
        result.token_ids.extend(emitted)
        result.proposed += len(proposals)
        result.accepted += accepted
        verified = timestamp(device)
        result.draft_s += drafted - begin
        result.verify_s += verified - drafted
        result.rounds.append(RoundLog(
            prefix, proposals, accepted, accepted if replacement is not None else None,
            replacement, bonus, emitted, drafted - begin, verified - drafted,
        ))
        if emitted[-1] == eos:
            result.stop_reason = "eos"
            break

    result.decode_s = timestamp(device) - prefilled
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--mode", choices=("greedy", "sample"), default="greedy")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Also save the JSON including per-round logs")
    args = parser.parse_args()
    output = args.output
    del args.output
    try:
        configure_runtime(args)
        draft, target, tokenizer = load_pair(args.device, offline=args.offline)
        ids = encode(tokenizer, args.prompt, target.device)
        result = generate_speculative(
            draft, target, ids, k=args.k, max_new_tokens=args.max_new_tokens,
            mode=args.mode, temperature=args.temperature, seed=args.seed,
        )
        report = json.dumps({
            "draft": DRAFT, "model": TARGET, "revisions": REVISIONS,
            "dtype": str(target.dtype), **vars(args), "input_tokens": ids.size(1),
            **result.to_dict(),
            "completion": tokenizer.decode(result.token_ids, skip_special_tokens=True),
        }, ensure_ascii=False, indent=2)
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(report + "\n", encoding="utf-8")
        print(report)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
