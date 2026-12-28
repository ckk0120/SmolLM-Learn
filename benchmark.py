"""Paired latency measurements for speculative decoding on one device and model pair."""

import argparse
import atexit
import ctypes
import hashlib
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import transformers

from analyze import analyze
from baseline import add_runtime_args, configure_runtime, generate_baseline, timestamp
from models import (
    DRAFT, GPT2_MEDIUM, GPT2_SMALL, GPT2_XL, LARGE, MODEL_REVISIONS,
    QWEN_MEDIUM, QWEN_SMALL, QWEN_TARGET, TARGET,
    enable_static_compile, encode, forward_tokens, load_pair, truncate_cache, warmup_compiled,
)
from speculative import generate_speculative
from verify import check_cache
from verify_distribution import BLOCK_SIZES

PAIRS = {
    "small": (DRAFT, TARGET),
    "smol135": (DRAFT, LARGE),
    "smol360": (TARGET, LARGE),
    "qwen06": (QWEN_SMALL, QWEN_TARGET),
    "qwen17": (QWEN_MEDIUM, QWEN_TARGET),
    "gpt2": (GPT2_SMALL, GPT2_XL),
    "gpt2m": (GPT2_MEDIUM, GPT2_XL),
}


@torch.inference_mode()
def microbench(draft, target, ids, repeats, rng):
    """Measure forward calls at a fixed KV length, excluding prefill and crop."""
    results = {}
    for length in (64, 256):
        sizes = [1, *(k + 1 for k in BLOCK_SIZES)]
        tokens = ids.repeat(1, 1 + (length + max(sizes)) // ids.size(1))
        jobs = []
        for name, model, widths in (("draft", draft, [1]), ("target", target, sizes)):
            _, cache = forward_tokens(model, tokens[:, :length], last_only=True)
            for width in widths:
                jobs.append((f"{name}_{width}", model, cache, tokens[:, length:length + width]))
        samples = {key: [] for key, *_ in jobs}
        for i in range(repeats + 1):
            rng.shuffle(jobs)
            for key, model, cache, block in jobs:
                start = timestamp(ids.device)
                forward_tokens(model, block, cache)
                elapsed = timestamp(ids.device) - start
                truncate_cache(cache, length)
                if i:
                    samples[key].append(elapsed)
        med = {key: statistics.median(values) for key, values in samples.items()}
        results[str(length)] = {
            "seconds": samples, "c": med["draft_1"] / med["target_1"],
            "v": {str(m): med[f"target_{m}"] / med["target_1"] for m in sizes},
        }
    return results


def _derive_seed(base_seed: int, prompt_id: str, temp: float, rep: int, k: int) -> int:
    """Derive a reproducible 63-bit seed independent of other temperatures or configs."""
    payload = f"{base_seed}|{prompt_id}|{temp:.6g}|{rep}|{k}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def prevent_windows_throttling() -> dict | None:
    """Opt out of Windows 11 EcoQoS/idle power throttling and keep 1 ms timer resolution."""
    if sys.platform != "win32":
        return None
    status: dict[str, bool] = {}
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    handle = kernel32.GetCurrentProcess()

    # Prevent idle sleep / display-off throttling while benchmarking.
    kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]
    kernel32.SetThreadExecutionState.restype = ctypes.c_uint32
    es_continuous, es_system, es_display = 0x80000000, 0x00000001, 0x00000002
    status["execution_state"] = bool(
        kernel32.SetThreadExecutionState(es_continuous | es_system | es_display)
    )
    if status["execution_state"]:
        atexit.register(kernel32.SetThreadExecutionState, es_continuous)

    # Elevate process priority so background consoles are not demoted by Windows scheduler.
    kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.SetPriorityClass.restype = ctypes.c_int
    status["high_priority"] = bool(kernel32.SetPriorityClass(handle, 0x00000080))

    # Disable Windows 11 EcoQoS execution-speed and timer-resolution power throttling.
    class _PowerThrottlingState(ctypes.Structure):
        _fields_ = [
            ("Version", ctypes.c_uint32),
            ("ControlMask", ctypes.c_uint32),
            ("StateMask", ctypes.c_uint32),
        ]

    kernel32.SetProcessInformation.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
    ]
    kernel32.SetProcessInformation.restype = ctypes.c_int
    throttling_ok = False
    for mask in (0x1 | 0x4, 0x1):
        state = _PowerThrottlingState(1, mask, 0)
        if kernel32.SetProcessInformation(handle, 4, ctypes.byref(state), ctypes.sizeof(state)):
            throttling_ok = True
            break
    status["power_throttling_disabled"] = throttling_ok

    # Keep 1 ms multimedia timer granularity so CUDA/WDDM waits do not stretch to 15.6 ms.
    try:
        winmm = ctypes.WinDLL("winmm", use_last_error=True)
        winmm.timeBeginPeriod.argtypes = [ctypes.c_uint32]
        winmm.timeBeginPeriod.restype = ctypes.c_uint32
        winmm.timeEndPeriod.argtypes = [ctypes.c_uint32]
        winmm.timeEndPeriod.restype = ctypes.c_uint32
        timer_ok = winmm.timeBeginPeriod(1) == 0
        if timer_ok:
            atexit.register(winmm.timeEndPeriod, 1)
        status["timer_1ms"] = timer_ok
    except OSError:
        status["timer_1ms"] = False
    return status


def gpu_telemetry() -> dict | None:
    """Query current GPU pstate, clocks, temperature and power via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    if len(parts) < 5:
        return None

    def _num(val: str) -> float | None:
        try:
            return float(val)
        except ValueError:
            return None

    return {
        "pstate": parts[0],
        "sm_mhz": _num(parts[1]),
        "mem_mhz": _num(parts[2]),
        "temp_c": _num(parts[3]),
        "power_w": _num(parts[4]),
    }


def schedule(prompts, temperatures, greedy_runs, sample_runs, seed):
    """Keep all methods paired within a block. Seeds depend only on (seed, prompt, T, rep, k)."""
    rng = random.Random(seed)
    blocks = []
    for prompt in prompts:
        for temp in temperatures:
            for rep in range(greedy_runs if temp == 0 else sample_runs):
                methods = [
                    (k, _derive_seed(seed, prompt["id"], float(temp), rep, k))
                    for k in (0, *BLOCK_SIZES)
                ]
                rng.shuffle(methods)
                blocks.append((prompt, temp, rep, methods))
    rng.shuffle(blocks)
    return blocks


def decode(draft, target, ids, k, temp, seed, budget):
    options = dict(max_new_tokens=budget, mode="sample" if temp else "greedy",
                   temperature=temp or 1.0, seed=seed)
    if k:
        return generate_speculative(draft, target, ids, k=k, **options)
    return generate_baseline(target, ids, **options)


def measure_block(draft, target, ids, methods, temp, budget):
    rows = []
    for k, seed in methods:
        result = decode(draft, target, ids, k, temp, seed, budget)
        row = result.to_dict()
        if k:
            row["rounds"] = len(result.rounds)
            row["other_s"] = result.decode_s - result.draft_s - result.verify_s
        rows.append(dict(k=k, seed=seed, **row))
    if not temp:
        base = next(row for row in rows if row["k"] == 0)
        for row in rows:
            row["greedy_match"] = (
                row["token_ids"] == base["token_ids"] and row["stop_reason"] == base["stop_reason"]
            )
    return rows


def resume_keys(out, config, blocks):
    """Reject mixed configurations and duplicate or unscheduled paired blocks."""
    previous = json.loads((out / "config.json").read_text(encoding="utf-8"))
    for key in ("draft", "target", "revisions", "prompts", "blocks", "hardware",
                "python", "torch", "transformers", "cuda", "attention"):
        if previous.get(key) != config[key]:
            raise ValueError(f"Cannot resume: {key} differs from config.json")
    for key, value in config["args"].items():
        if key in {"resume", "offline", "output", "prompts"}:
            continue
        default = "none" if key == "compile" else None
        if previous["args"].get(key, default) != value:
            raise ValueError(f"Cannot resume: {key} differs from config.json")
    scheduled = {(p["id"], temp, rep): dict(methods) for p, temp, rep, methods in blocks}
    done = set()
    with (out / "blocks.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                raise ValueError("Cannot resume: unterminated final line in blocks.jsonl")
            rec = json.loads(line)
            key = (rec["id"], rec["temperature"], rec["repeat"])
            methods = {r["k"]: r["seed"] for r in rec["runs"]}
            if key in done or scheduled.get(key) != methods or len(methods) != len(rec["runs"]):
                raise ValueError(f"Cannot resume: invalid or duplicate block {key}")
            done.add(key)
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--pair", choices=PAIRS, default="small")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument(
        "--compile",
        choices=("none", "static-eager", "default", "reduce-overhead"),
        default="none",
        help="Optional StaticCache + torch.compile decode mode",
    )
    parser.add_argument("--temperatures", nargs="+", type=float, default=[0, 0.8],
                        help="0 denotes greedy decoding")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--greedy-runs", type=int, default=3)
    parser.add_argument("--sample-runs", type=int, default=5)
    parser.add_argument("--micro-runs", type=int, default=20)
    parser.add_argument("--warmup-s", type=float, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompts", type=Path, default=Path("prompts.json"))
    parser.add_argument("--per-task", type=int, help="Take the first N prompts of each task")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run in --output")
    args = parser.parse_args()
    out = args.output
    if args.resume:
        if not all((out / name).is_file() for name in ("config.json", "blocks.jsonl")):
            parser.error("--resume requires config.json and blocks.jsonl in --output")
    elif out.exists():
        parser.error(f"{out} already exists. Choose a new --output directory.")
    if min(args.max_new_tokens, args.micro_runs, args.greedy_runs, args.sample_runs) < 1:
        parser.error("Token budget and repeat counts must be positive")
    if args.per_task is not None and args.per_task < 1:
        parser.error("--per-task must be positive")
    if len(set(args.temperatures)) != len(args.temperatures):
        parser.error("Temperatures must be unique")
    if any(t < 0 or not math.isfinite(t) for t in args.temperatures):
        parser.error("Temperatures must be finite and non-negative")
    configure_runtime(args)
    win_power_lock = prevent_windows_throttling() if args.device == "cuda" else None
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if args.per_task is not None:
        counts = Counter()
        selected = []
        for prompt in prompts:
            if counts[prompt["task"]] < args.per_task:
                selected.append(prompt)
                counts[prompt["task"]] += 1
        prompts = selected
    if not prompts or len({p["id"] for p in prompts}) != len(prompts):
        parser.error("Expected a non-empty prompt list with unique IDs")
    blocks = schedule(prompts, args.temperatures, args.greedy_runs, args.sample_runs, args.seed)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    d, t = PAIRS[args.pair]
    draft, target, tok = load_pair(args.device, offline=args.offline, dtype=dtype,
                                   draft_name=d, target_name=t)
    inputs = {p["id"]: encode(tok, p["text"], target.device) for p in prompts}
    ids = next(iter(inputs.values()))
    if args.compile != "none":
        max_prompt = max(t_ids.size(1) for t_ids in inputs.values())
        needed = max(256 + max(BLOCK_SIZES) + 16, max_prompt + args.max_new_tokens + max(BLOCK_SIZES) + 16)
        max_cache_len = ((needed + 63) // 64) * 64
        compile_mode = None if args.compile == "static-eager" else args.compile
        enable_static_compile(
            draft, max_cache_len=max_cache_len, compile_mode=compile_mode, max_compile_width=2,
        )
        enable_static_compile(
            target, max_cache_len=max_cache_len, compile_mode=compile_mode,
            max_compile_width=max(BLOCK_SIZES) + 1,
        )
        if compile_mode is not None:
            warmup_compiled(draft)
            warmup_compiled(target)
    config = {
        "args": vars(args), "prompts": prompts, "blocks": len(blocks),
        "draft": d, "target": t, "revisions": {m: MODEL_REVISIONS[m] for m in (d, t)},
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "hardware": torch.cuda.get_device_name() if args.device == "cuda" else platform.processor(),
        "attention": getattr(target.config, "_attn_implementation", None),
        "windows_power_lock": win_power_lock,
        "cache": {name: check_cache(model, tok, strict=dtype == torch.float32)
                  for name, model in ((d, draft), (t, target))},
    }
    done_keys = resume_keys(out, config, blocks) if args.resume else set()
    if len(done_keys) == len(blocks):
        analyze(out)
        return
    warmup_start = time.perf_counter()
    # On laptop GPUs, small batch=1 forwards alone can fail to wake the GPU from P8 idle.
    kick = torch.randn(2048, 2048, device=target.device, dtype=dtype) if args.device == "cuda" else None
    while True:
        if kick is not None:
            for _ in range(10):
                _ = kick @ kick
        for temp in args.temperatures:
            for k in (0, *BLOCK_SIZES):
                decode(draft, target, ids, k, temp, args.seed, min(args.max_new_tokens, 12))
        if time.perf_counter() - warmup_start >= args.warmup_s:
            break
    del kick
    if args.device == "cuda":
        torch.cuda.synchronize()
        gpu_after_warmup = gpu_telemetry()
        config["gpu_after_warmup"] = gpu_after_warmup
        if gpu_after_warmup and gpu_after_warmup.get("pstate") == "P8":
            print(
                f"WARNING: GPU is still in P8 idle state ({gpu_after_warmup}). "
                "Switch Windows/OEM power mode to High Performance before formal runs.",
                flush=True,
            )
    if not args.resume:
        config["micro"] = microbench(draft, target, ids, args.micro_runs, random.Random(args.seed))
        out.mkdir(parents=True, exist_ok=False)
        (out / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    mode = "a" if args.resume else "w"
    with (out / "blocks.jsonl").open(mode, encoding="utf-8") as stream:
        for i, (prompt, temp, rep, methods) in enumerate(blocks, 1):
            if (prompt["id"], float(temp), rep) in done_keys:
                continue
            ids = inputs[prompt["id"]]
            block = dict(id=prompt["id"], task=prompt["task"], input_tokens=ids.size(1),
                         temperature=temp, repeat=rep, start_time=time.time())
            if args.device == "cuda":
                block["gpu_before"] = gpu_telemetry()
            block["runs"] = measure_block(draft, target, ids, methods, temp, args.max_new_tokens)
            if args.device == "cuda":
                block["gpu_after"] = gpu_telemetry()
            print(json.dumps(block, allow_nan=False), file=stream, flush=True)
            print(f"{i}/{len(blocks)} {prompt['id']} T={temp:g} repeat={rep}", flush=True)
    analyze(out)


if __name__ == "__main__":
    main()
