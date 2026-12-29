"""Target-only decoding. Run 'python baseline.py --help' for the CLI."""

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from models import (
    DTYPES,
    MODEL_REVISIONS,
    PAIRS,
    enable_static_compile,
    encode,
    eos_token_ids,
    forward_tokens,
    load_target,
    probabilities,
    warmup_compiled,
)

DEFAULT_PROMPT = "The capital of France is"


@dataclass
class DecodeResult:
    token_ids: list[int]  # Completion only, including the generated EOS if present.
    stop_reason: str
    target_calls: int
    prefill_s: float
    decode_s: float
    proposed: int = 0
    accepted: int = 0

    @property
    def output_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def elapsed_s(self) -> float:
        return self.prefill_s + self.decode_s

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "output_tokens": self.output_tokens,
            "elapsed_s": self.elapsed_s,
            "tokens_per_s": self.output_tokens / self.elapsed_s if self.elapsed_s else None,
            "target_calls_per_token": self.target_calls / self.output_tokens
            if self.output_tokens
            else None,
            "acceptance_rate": self.accepted / self.proposed if self.proposed else None,
        }


def timestamp(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


@torch.inference_mode()
def generate_baseline(
    model,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 32,
    mode: str = "greedy",
    temperature: float = 1.0,
    seed: int = 42,
) -> DecodeResult:
    """Decode a single unpadded prompt. Timing includes prefill and token selection."""
    if mode not in ("greedy", "sample"):
        raise ValueError("mode must be greedy or sample")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if input_ids.ndim != 2 or input_ids.size(0) != 1 or not input_ids.size(1):
        raise ValueError("Expected non-empty input_ids of shape [1, T]")
    if input_ids.size(1) + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt plus output budget exceeds the context window")
    if not max_new_tokens:
        return DecodeResult([], "length", 0, 0.0, 0.0)

    device = input_ids.device
    rng = torch.Generator(device=device).manual_seed(seed) if mode == "sample" else None
    eos_ids = eos_token_ids(model)
    tokens = []
    reason = "length"

    start = timestamp(device)
    rows, cache = forward_tokens(model, input_ids, last_only=True)
    prefilled = timestamp(device)
    calls = 1
    for step in range(max_new_tokens):
        if mode == "greedy":
            token = rows[-1].argmax()
        else:
            dist = probabilities(rows[-1], temperature)
            token = torch.multinomial(dist, 1, generator=rng)
        tokens.append(token.item())
        if tokens[-1] in eos_ids:
            reason = "eos"
            break
        # The prompt already predicts the first token. Never forward past the budget.
        if step + 1 < max_new_tokens:
            rows, cache = forward_tokens(model, token.reshape(1, 1), cache)
            calls += 1
    end = timestamp(device)
    return DecodeResult(tokens, reason, calls, prefilled - start, end - prefilled)


def add_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    parser.add_argument("--offline", action="store_true", help="Use cached model files only")


def configure_runtime(args) -> None:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use --device cpu or install a CUDA build of PyTorch.")
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    torch.set_num_threads(args.threads)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--pair", choices=PAIRS, default="small", help="Use this model pair's target model")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="fp32")
    parser.add_argument(
        "--compile",
        choices=("none", "static-eager", "default", "reduce-overhead"),
        default="none",
        help="Optional StaticCache + torch.compile decode mode",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--mode", choices=("greedy", "sample"), default="greedy")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling only")
    parser.add_argument("--seed", type=int, default=42, help="Sampling only")
    parser.add_argument("--output", type=Path, help="Also save the JSON result")
    args = parser.parse_args()
    output = args.output
    del args.output
    try:
        configure_runtime(args)
        _, target_name = PAIRS[args.pair]
        target, tokenizer = load_target(
            args.device, offline=args.offline, dtype=DTYPES[args.dtype], target_name=target_name
        )
        ids = encode(tokenizer, args.prompt, target.device)
        if args.compile != "none":
            needed = ids.size(1) + args.max_new_tokens + 16
            max_cache_len = ((needed + 63) // 64) * 64
            compile_mode = None if args.compile == "static-eager" else args.compile
            enable_static_compile(
                target, max_cache_len=max_cache_len, compile_mode=compile_mode, max_compile_width=1
            )
            if compile_mode is not None:
                warmup_compiled(target)
        result = generate_baseline(
            target,
            ids,
            mode=args.mode,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
        )
        report = json.dumps(
            {
                "model": target_name,
                "revision": MODEL_REVISIONS[target_name],
                **vars(args),
                "dtype": str(target.dtype),
                "input_tokens": ids.size(1),
                **result.to_dict(),
                "completion": tokenizer.decode(result.token_ids, skip_special_tokens=True),
            },
            ensure_ascii=False,
            indent=2,
        )
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(report + "\n", encoding="utf-8")
        print(report)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
