"""Single-sequence speculative decoding with separate draft and target KV caches."""

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from baseline import DEFAULT_PROMPT, DecodeResult, add_runtime_args, configure_runtime, timestamp
from models import (
    DTYPES, MODEL_REVISIONS, PAIRS, enable_static_compile, encode, eos_token_ids,
    forward_tokens, load_pair, probabilities, score_block, truncate_cache, warmup_compiled,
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

    @property
    def tested(self) -> int:
        """Number of draft proposals actually tested (excluding discarded suffixes)."""
        return self.accepted + sum(r.rejected_at is not None for r in self.rounds)

    @property
    def conditional_acceptance_rate(self) -> float | None:
        """Empirical per-position acceptance probability alpha = accepted / tested."""
        return self.accepted / self.tested if self.tested else None

    def to_dict(self) -> dict:
        return {
            **super().to_dict(),
            "tested": self.tested,
            "conditional_acceptance_rate": self.conditional_acceptance_rate,
        }


def _draw(weights, rng):
    return torch.multinomial(weights, 1, generator=rng).item()


def _normalize_eos(eos) -> frozenset[int]:
    if eos is None:
        return frozenset()
    if isinstance(eos, int) and not isinstance(eos, bool):
        return frozenset((eos,))
    return frozenset(eos)


def _verify(scores, proposals, draft_probs, temperature, rng, eos, remaining):
    """Return the accepted prefix length, optional replacement and optional bonus."""
    eos_ids = _normalize_eos(eos)
    if rng is None:
        choices = scores.argmax(dim=-1).tolist()
        for i, token in enumerate(proposals):
            if token != choices[i]:
                return i, choices[i], None
    else:
        target_probs = probabilities(scores, temperature)
        for i, token in enumerate(proposals):
            p, q = target_probs[i], draft_probs[i]
            if q[token] <= 0:
                raise ValueError(f"Draft probability for proposed token {token} must be positive")
            if torch.rand((), device=p.device, generator=rng) >= p[token] / q[token]:
                # multinomial normalizes nonnegative weights. Only a rounding
                # discrepancy between nearly identical distributions can empty them.
                residual = (p - q).clamp_min(0)
                return i, _draw(residual if residual.sum() > 0 else p, rng), None

    n = len(proposals)
    if n == remaining or proposals[-1] in eos_ids:
        return n, None, None
    bonus = choices[n] if rng is None else _draw(target_probs[n], rng)
    return n, None, bonus


def _draft_round(draft, draft_rows, draft_kv, input_ids, emitted_tokens, prefix, k, remaining,
                 temperature, rng, eos_ids):
    """Catch up the draft KV cache and sample up to min(k, remaining) proposals."""
    # The last proposal is sampled but never fed back during drafting. After
    # all-accept, catch it up together with the bonus in one draft forward.
    if emitted_tokens:
        missing = prefix - draft_kv.get_seq_length()
        tail = input_ids.new_tensor([emitted_tokens[-missing:]])
        draft_rows, draft_kv = forward_tokens(draft, tail, draft_kv, last_only=True)
    proposals, draft_probs = [], []
    for i in range(min(k, remaining)):
        if i:
            draft_rows, draft_kv = forward_tokens(draft, choice.reshape(1, 1), draft_kv)
        if rng is None:
            choice = draft_rows[-1].argmax()
        else:
            q = probabilities(draft_rows[-1], temperature)
            draft_probs.append(q)
            choice = torch.multinomial(q, 1, generator=rng)
        token = choice.item()
        proposals.append(token)
        if token in eos_ids:
            break
    return proposals, draft_probs, draft_rows, draft_kv


def _score_round(target, target_rows, target_kv, input_ids, emitted_tokens, proposals, remaining,
                 eos_ids):
    """Score the drafted block with one fused target forward when needed."""
    # The final proposal needs a score, but not a KV entry or bonus logits
    # if accepting it would stop generation. Prefill may already suffice.
    terminal = len(proposals) == remaining or proposals[-1] in eos_ids
    block = proposals[:-1] if terminal else proposals
    if not emitted_tokens:
        if not block:
            return target_rows, target_kv, 0
        scores = score_block(target, target_kv, target_rows[-1], input_ids.new_tensor([block]))
        return scores, target_kv, 1
    # Fuse the previous replacement/bonus and new proposals in one call.
    pending = input_ids.new_tensor([[emitted_tokens[-1], *block]])
    scores, target_kv = forward_tokens(target, pending, target_kv)
    return scores, target_kv, 1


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
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if mode not in ("greedy", "sample"):
        raise ValueError("mode must be greedy or sample")
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0:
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
    eos_ids = eos_token_ids(target)
    start = timestamp(device)
    target_rows, target_kv = forward_tokens(target, input_ids, last_only=True)
    result.target_calls = 1
    draft_rows, draft_kv = forward_tokens(draft, input_ids, last_only=True)
    prefilled = timestamp(device)
    result.prefill_s = prefilled - start

    while result.output_tokens < max_new_tokens:
        # Both stages already read their decisions on the host (.item/.tolist).
        # Use the same synchronized outer timing boundaries as the baseline.
        begin = time.perf_counter()
        prefix = input_ids.size(1) + result.output_tokens
        remaining = max_new_tokens - result.output_tokens
        proposals, draft_probs, draft_rows, draft_kv = _draft_round(
            draft, draft_rows, draft_kv, input_ids, result.token_ids, prefix, k, remaining,
            temperature, rng, eos_ids,
        )
        drafted = time.perf_counter()

        scores, target_kv, calls = _score_round(
            target, target_rows, target_kv, input_ids, result.token_ids, proposals, remaining,
            eos_ids,
        )
        result.target_calls += calls
        accepted, replacement, bonus = _verify(
            scores, proposals, draft_probs, temperature, rng, eos_ids, remaining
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
        verified = time.perf_counter()
        result.draft_s += drafted - begin
        result.verify_s += verified - drafted
        result.rounds.append(RoundLog(
            prefix, proposals, accepted, accepted if replacement is not None else None,
            replacement, bonus, emitted, drafted - begin, verified - drafted,
        ))
        if emitted[-1] in eos_ids:
            result.stop_reason = "eos"
            break

    result.decode_s = timestamp(device) - prefilled
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--pair", choices=PAIRS, default="small")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="fp32")
    parser.add_argument(
        "--compile",
        choices=("none", "static-eager", "default", "reduce-overhead"),
        default="none",
        help="Optional StaticCache + torch.compile decode mode",
    )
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
        if args.k < 1:
            raise ValueError("k must be a positive integer")
        draft_name, target_name = PAIRS[args.pair]
        draft, target, tokenizer = load_pair(
            args.device, offline=args.offline, dtype=DTYPES[args.dtype],
            draft_name=draft_name, target_name=target_name,
        )
        ids = encode(tokenizer, args.prompt, target.device)
        if args.compile != "none":
            needed = ids.size(1) + args.max_new_tokens + args.k + 16
            max_cache_len = ((needed + 63) // 64) * 64
            compile_mode = None if args.compile == "static-eager" else args.compile
            enable_static_compile(
                draft, max_cache_len=max_cache_len, compile_mode=compile_mode, max_compile_width=2
            )
            enable_static_compile(
                target, max_cache_len=max_cache_len, compile_mode=compile_mode,
                max_compile_width=args.k + 1,
            )
            if compile_mode is not None:
                warmup_compiled(draft)
                warmup_compiled(target)
        result = generate_speculative(
            draft, target, ids, k=args.k, max_new_tokens=args.max_new_tokens,
            mode=args.mode, temperature=args.temperature, seed=args.seed,
        )
        report = json.dumps({
            "draft": draft_name, "model": target_name,
            "revisions": {m: MODEL_REVISIONS[m] for m in (draft_name, target_name)},
            **vars(args), "dtype": str(target.dtype), "input_tokens": ids.size(1),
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
