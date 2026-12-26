"""SmolLM2 base models and single-sequence KV operations for M5."""

import json
import math
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

DRAFT = "HuggingFaceTB/SmolLM2-135M"
TARGET = "HuggingFaceTB/SmolLM2-360M"
REVISIONS = {
    DRAFT: "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    TARGET: "f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
}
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


def _load(name: str, device: str, offline: bool):
    options = dict(revision=REVISIONS[name], cache_dir=CACHE_DIR, local_files_only=offline)
    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True, **options)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float32, use_safetensors=True, **options
    ).eval()
    if not (
        len(tokenizer)
        == model.config.vocab_size
        == model.get_input_embeddings().weight.shape[0]
        == model.get_output_embeddings().weight.shape[0]
    ):
        raise ValueError(f"{name}: tokenizer, embedding and output sizes must agree")
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        expected = getattr(tokenizer, key)
        if (
            getattr(model.config, key) != expected
            or getattr(model.generation_config, key) != expected
        ):
            raise ValueError(f"{name}: inconsistent {key}")
    return model.to(device), tokenizer


def load_target(device: str = "cpu", *, offline: bool = False):
    """Return (target, tokenizer) without loading draft weights."""
    return _load(TARGET, device, offline)


def load_pair(device: str = "cpu", *, offline: bool = False):
    """Return (draft, target, shared tokenizer) after compatibility checks."""
    target, tokenizer = load_target(device, offline=offline)
    draft, other = _load(DRAFT, device, offline)
    check_tokenizers(other, tokenizer)
    return draft, target, tokenizer


def encode(tokenizer, prompt: str, device: str | torch.device = "cpu") -> torch.Tensor:
    ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
    if not ids.numel():
        raise ValueError("The prompt must contain at least one token")
    return ids.to(device)


@torch.inference_mode()
def forward_tokens(
    model, input_ids: torch.Tensor, cache: DynamicCache | None = None, *, last_only: bool = False
) -> tuple[torch.Tensor, DynamicCache]:
    """Append [1, T] uncached IDs. Row i predicts the token AFTER input_ids[0, i].

    The returned cache includes all T tokens. A supplied cache is mutated in place.
    Use last_only for prefill to avoid allocating [prompt_length, vocab_size].
    """
    if input_ids.ndim != 2 or input_ids.size(0) != 1 or input_ids.size(1) == 0:
        raise ValueError("Expected non-empty input_ids of shape [1, T]")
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
    model, cache: DynamicCache, next_logits: torch.Tensor, proposals: torch.Tensor
) -> torch.Tensor:
    """Append K proposals in one call. Return [K+1, V] aligned to proposals + bonus."""
    if next_logits.shape != (model.config.vocab_size,) or cache.get_seq_length() == 0:
        raise ValueError("Expected a prefilled cache and its next-token logits [V]")
    rows, _ = forward_tokens(model, proposals, cache)
    return torch.cat((next_logits.unsqueeze(0), rows), dim=0)


def truncate_cache(cache: DynamicCache, keep: int) -> None:
    """Keep exactly the first 'keep' token positions in every layer, in place."""
    if not isinstance(keep, int) or not 0 <= keep <= cache.get_seq_length():
        raise ValueError("keep must be an absolute length within the current cache")
    cache.crop(keep)


def probabilities(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Full-vocabulary distribution per position, with no top-k or top-p filter."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    return torch.softmax(logits.float() / temperature, dim=-1)
