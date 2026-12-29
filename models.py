"""Pinned base models and single-sequence KV operations for speculative decoding."""

import json
import math
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, StaticCache

DRAFT = "HuggingFaceTB/SmolLM2-135M"
TARGET = "HuggingFaceTB/SmolLM2-360M"
REVISIONS = {
    DRAFT: "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    TARGET: "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
}
LARGE = "HuggingFaceTB/SmolLM2-1.7B"
QWEN_SMALL = "Qwen/Qwen3-0.6B-Base"
QWEN_MEDIUM = "Qwen/Qwen3-1.7B-Base"
QWEN_TARGET = "Qwen/Qwen3-8B-Base"
GPT2_SMALL = "openai-community/gpt2"
GPT2_MEDIUM = "openai-community/gpt2-medium"
GPT2_XL = "openai-community/gpt2-xl"
MODEL_REVISIONS = {
    **REVISIONS,
    LARGE: "effd688a12921b4cc83e3312b6feb579f70f9c71",
    QWEN_SMALL: "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
    QWEN_MEDIUM: "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",
    QWEN_TARGET: "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
    GPT2_SMALL: "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    GPT2_MEDIUM: "6dcaa7a952f72f9298047fd5137cd6e4f05f41da",
    GPT2_XL: "15ea56dee5df4983c59b2538573817e1667135e2",
}
PAIRS = {
    "small": (DRAFT, TARGET),
    "smol135": (DRAFT, LARGE),
    "smol360": (TARGET, LARGE),
    "qwen06": (QWEN_SMALL, QWEN_TARGET),
    "qwen17": (QWEN_MEDIUM, QWEN_TARGET),
    "gpt2": (GPT2_SMALL, GPT2_XL),
    "gpt2m": (GPT2_MEDIUM, GPT2_XL),
}
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
# Keep downloads out of Git. Respect an existing shared HF cache if configured.
CACHE_DIR = (
    None
    if os.getenv("HF_HOME") or os.getenv("HF_HUB_CACHE")
    else (Path(__file__).resolve().parent / ".cache" / "huggingface" / "hub")
)


def check_tokenizers(draft, target) -> None:
    """Require identical IDs, special roles and actual encoding/decoding rules."""
    if not draft.is_fast or not target.is_fast:
        raise ValueError("Both tokenizers must expose a fast tokenizer backend")
    if draft.get_vocab() != target.get_vocab():
        raise ValueError("Token-to-ID mappings differ")
    if (
        draft.special_tokens_map != target.special_tokens_map
        or draft.all_special_ids != target.all_special_ids
    ):
        raise ValueError("Special tokens or IDs differ")

    # Includes BPE merges in order, added tokens, normalization and pre/post processing.
    left = json.loads(draft.backend_tokenizer.to_str())
    right = json.loads(target.backend_tokenizer.to_str())
    if left != right:
        keys = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
        raise ValueError(f"Tokenizer rules differ in {keys}")
    for text in (" Hello,  world!\n", "中文🙂 café e\u0301", "a<|endoftext|>b"):
        for special in (False, True):
            ids = draft.encode(text, add_special_tokens=special)
            if ids != target.encode(text, add_special_tokens=special) or (
                draft.decode(ids) != target.decode(ids)
            ):
                raise ValueError(f"Tokenizer probe failed for {text!r}")


def _load(
    name: str, device: str, offline: bool, *, dtype: torch.dtype = torch.float32
):
    options = dict(revision=MODEL_REVISIONS[name], cache_dir=CACHE_DIR, local_files_only=offline)
    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True, **options)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=dtype, use_safetensors=True, **options
    ).eval()
    if not (
        model.config.vocab_size
        == model.get_input_embeddings().weight.shape[0]
        == model.get_output_embeddings().weight.shape[0]
    ):
        raise ValueError(f"{name}: embedding and output sizes must agree")
    if model.config.model_type == "qwen3":
        # Base checkpoints pad the output space and have no tokenizer BOS.
        # Both decoders use the complete LM head and never insert BOS/PAD.
        if max(tokenizer.get_vocab().values()) >= model.config.vocab_size or (
            eos_token_ids(model) != {tokenizer.eos_token_id}
        ):
            raise ValueError(f"{name}: invalid tokenizer IDs or EOS")
        return model.to(device), tokenizer
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError(f"{name}: tokenizer and output sizes must agree")
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        expected = getattr(tokenizer, key)
        if (
            getattr(model.config, key) != expected
            or getattr(model.generation_config, key) != expected
        ):
            raise ValueError(f"{name}: inconsistent {key}")
    return model.to(device), tokenizer


def load_target(
    device: str = "cpu", *, offline: bool = False, dtype: torch.dtype = torch.float32,
    target_name: str = TARGET,
):
    """Return (target, tokenizer) without loading draft weights."""
    return _load(target_name, device, offline, dtype=dtype)


def load_pair(
    device: str = "cpu", *, offline: bool = False, dtype: torch.dtype = torch.float32,
    draft_name: str = DRAFT, target_name: str = TARGET,
):
    """Return (draft, target, shared tokenizer) after compatibility checks."""
    target, tokenizer = _load(target_name, device, offline, dtype=dtype)
    draft, other = _load(draft_name, device, offline, dtype=dtype)
    check_tokenizers(other, tokenizer)
    return draft, target, tokenizer


def eos_token_ids(model) -> frozenset[int]:
    """Normalize generation_config.eos_token_id (None, int, or iterable of ints)."""
    gen_config = getattr(model, "generation_config", None)
    eos = None if gen_config is None else gen_config.eos_token_id
    if eos is None:
        return frozenset()
    if isinstance(eos, int) and not isinstance(eos, bool):
        return frozenset((eos,))
    return frozenset(int(token) for token in eos)


def encode(tokenizer, prompt: str, device: str | torch.device = "cpu") -> torch.Tensor:
    ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
    if not ids.numel():
        raise ValueError("The prompt must contain at least one token")
    return ids.to(device)


class StaticCacheBuffer:
    """Fixed-capacity StaticCache wrapper with O(1) logical rollback for compiled decode."""

    def __init__(self, model, max_cache_len: int):
        if isinstance(max_cache_len, bool) or not isinstance(max_cache_len, int) or max_cache_len < 1:
            raise ValueError("max_cache_len must be a positive integer")
        self.max_cache_len = max_cache_len
        self.cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        self._seq_len = 0
        # Materialize static backing tensors with fixed GPU addresses before compilation.
        device = next(model.parameters()).device
        with torch.inference_mode():
            model(
                input_ids=torch.zeros((1, 1), dtype=torch.long, device=device),
                past_key_values=self.cache,
                cache_position=torch.zeros(1, dtype=torch.long, device=device),
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )

    def get_seq_length(self) -> int:
        return self._seq_len

    def crop(self, keep: int) -> None:
        if isinstance(keep, bool) or not isinstance(keep, int) or not 0 <= keep <= self._seq_len:
            raise ValueError("keep must be an absolute length within the current cache")
        self._seq_len = keep

    def reset(self) -> None:
        self._seq_len = 0


def _make_static_step(model, static_buf: StaticCacheBuffer):
    def _step(input_ids: torch.Tensor, cache_position: torch.Tensor) -> torch.Tensor:
        output = model(
            input_ids=input_ids,
            past_key_values=static_buf.cache,
            cache_position=cache_position,
            use_cache=True,
            logits_to_keep=0,
            return_dict=True,
        )
        return output.logits[0]

    return _step


def enable_static_compile(
    model,
    *,
    max_cache_len: int = 512,
    compile_mode: str | None = "reduce-overhead",
    max_compile_width: int = 9,
) -> StaticCacheBuffer:
    """Attach a reusable StaticCache and optional per-width torch.compile decode runners."""
    buf = StaticCacheBuffer(model, max_cache_len)
    compiled: dict[int, object] = {}
    if compile_mode is not None:
        dynamo_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
        if dynamo_cfg is not None:
            dynamo_cfg.cache_size_limit = max(getattr(dynamo_cfg, "cache_size_limit", 8), 32)
            if hasattr(dynamo_cfg, "accumulated_cache_size_limit"):
                dynamo_cfg.accumulated_cache_size_limit = max(
                    dynamo_cfg.accumulated_cache_size_limit, 64
                )
        for width in range(1, max_compile_width + 1):
            compiled[width] = torch.compile(_make_static_step(model, buf), mode=compile_mode)
    model._static_cache = buf
    model._compiled_steps = compiled
    return buf


@torch.inference_mode()
def warmup_compiled(model) -> None:
    """Trigger Triton compilation and CUDA Graph capture for every compiled decode width."""
    buf = getattr(model, "_static_cache", None)
    compiled = getattr(model, "_compiled_steps", None)
    if buf is None or not compiled:
        return
    device = next(model.parameters()).device
    for width in sorted(compiled):
        fn = compiled[width]
        dummy = torch.zeros((1, width), dtype=torch.long, device=device)
        for pos in (0, 1, 2):
            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            _ = fn(dummy, torch.arange(pos, pos + width, device=device, dtype=torch.long))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    buf.reset()


@torch.inference_mode()
def forward_tokens(
    model, input_ids: torch.Tensor, cache: DynamicCache | StaticCacheBuffer | None = None,
    *, last_only: bool = False,
) -> tuple[torch.Tensor, DynamicCache | StaticCacheBuffer]:
    """Append [1, T] uncached IDs. Row i predicts the token AFTER input_ids[0, i].

    The returned cache includes all T tokens. A supplied cache is mutated in place.
    Use last_only for prefill to avoid allocating [prompt_length, vocab_size].
    """
    if input_ids.ndim != 2 or input_ids.size(0) != 1 or input_ids.size(1) == 0:
        raise ValueError("Expected non-empty input_ids of shape [1, T]")
    static_buf = getattr(model, "_static_cache", None)
    if static_buf is not None:
        t_len = input_ids.size(1)
        limit = min(model.config.max_position_embeddings, static_buf.max_cache_len)
        if cache is None:
            static_buf.reset()
            if t_len > limit:
                raise ValueError("KV prefix and input exceed the static cache or context window")
            cache_pos = torch.arange(0, t_len, device=input_ids.device, dtype=torch.long)
            output = model(
                input_ids=input_ids,
                past_key_values=static_buf.cache,
                cache_position=cache_pos,
                use_cache=True,
                logits_to_keep=1 if last_only else 0,
                return_dict=True,
            )
            static_buf._seq_len = t_len
            return output.logits[0].float(), static_buf
        if cache is not static_buf:
            raise ValueError("Mismatched cache for static-compiled model")
        pos = static_buf._seq_len
        if pos + t_len > limit:
            raise ValueError("KV prefix and input exceed the static cache or context window")
        cache_pos = torch.arange(pos, pos + t_len, device=input_ids.device, dtype=torch.long)
        fn = getattr(model, "_compiled_steps", {}).get(t_len)
        if fn is not None:
            if hasattr(torch.compiler, "cudagraph_mark_step_begin"):
                torch.compiler.cudagraph_mark_step_begin()
            logits = fn(input_ids, cache_pos)
            rows = (logits[-1:] if last_only else logits).to(dtype=torch.float32, copy=True)
        else:
            output = model(
                input_ids=input_ids,
                past_key_values=static_buf.cache,
                cache_position=cache_pos,
                use_cache=True,
                logits_to_keep=1 if last_only else 0,
                return_dict=True,
            )
            rows = output.logits[0].float()
        static_buf._seq_len = pos + t_len
        return rows, static_buf

    size = 0 if cache is None else cache.get_seq_length()
    if size + input_ids.size(1) > model.config.max_position_embeddings:
        raise ValueError("KV prefix and input exceed the context window")
    output = model(
        input_ids=input_ids,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1 if last_only else 0,
        return_dict=True,
    )
    return output.logits[0].float(), output.past_key_values


@torch.inference_mode()
def score_block(
    model, cache: DynamicCache | StaticCacheBuffer, next_logits: torch.Tensor, proposals: torch.Tensor
) -> torch.Tensor:
    """Append K proposals in one call. Return [K+1, V] aligned to proposals + bonus."""
    if next_logits.shape != (model.config.vocab_size,) or cache.get_seq_length() == 0:
        raise ValueError("Expected a prefilled cache and its next-token logits [V]")
    rows, _ = forward_tokens(model, proposals, cache)
    return torch.cat((next_logits.float().unsqueeze(0), rows), dim=0)


def truncate_cache(cache: DynamicCache | StaticCacheBuffer, keep: int) -> None:
    """Keep exactly the first 'keep' token positions in every layer, in place."""
    if isinstance(keep, bool) or not isinstance(keep, int) or not 0 <= keep <= cache.get_seq_length():
        raise ValueError("keep must be an absolute length within the current cache")
    cache.crop(keep)


def probabilities(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Full-vocabulary distribution per position, with no top-k or top-p filter."""
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    return torch.softmax(logits.float() / temperature, dim=-1)
