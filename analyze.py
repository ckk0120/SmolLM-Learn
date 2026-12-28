"""Summarize paired benchmark blocks, treating prompts as the sampling units."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, geometric_mean, median

import numpy as np


def paired(base, spec, micro):
    n, b = spec["output_tokens"], base["output_tokens"]
    k = spec["k"]
    # A 1-token run stops on the prefill prediction with zero post-prefill decode
    # forwards, making decode-only latency and multi-step theory predictions degenerate.
    decode_valid = n >= 2 and b >= 2
    alpha = spec["accepted"] / spec["tested"] if decode_valid else None
    expected = sum(alpha ** i for i in range(k + 1)) if decode_valid else None
    cost = k * micro["c"]
    return {
        "decode_x": ((base["decode_s"] / b) / (spec["decode_s"] / n)) if decode_valid else None,
        "e2e_x": (base["elapsed_s"] / b) / (spec["elapsed_s"] / n),
        "alpha": alpha,
        "utilization": (spec["accepted"] / spec["proposed"]) if decode_valid else None,
        "calls_per_token": spec["target_calls"] / n,
        "tokens_per_round": (n / spec["rounds"]) if decode_valid else None,
        "expected_tokens": expected,
        "ideal_x": (expected / (cost + 1)) if decode_valid else None,
        "calibrated_x": (expected / (cost + micro["v"][str(k + 1)])) if decode_valid else None,
        "base_ms": (1000 * base["decode_s"] / b) if decode_valid else None,
        "draft_ms": (1000 * spec["draft_s"] / n) if decode_valid else None,
        "verify_ms": (1000 * spec["verify_s"] / n) if decode_valid else None,
        "other_ms": (1000 * spec["other_s"] / n) if decode_valid else None,
        "base_eos": int(base["stop_reason"] == "eos"),
        "spec_eos": int(spec["stop_reason"] == "eos"),
        "one_token_eos": int(not decode_valid),
    }


def interval(rows, values):
    """Resample prompts within task, preserving each task's weight."""
    strata = defaultdict(list)
    used = 0
    for row, value in zip(rows, values):
        if value is None:
            continue
        strata[row["task"]].append(math.log(value))
        used += 1
    if not strata or any(len(vals) < 2 for vals in strata.values()):
        return None, None
    rng = np.random.default_rng(42)
    totals = sum(rng.choice(vals, size=(5000, len(vals))).sum(axis=1)
                 for vals in strata.values())
    return np.exp(np.quantile(totals / used, [0.025, 0.975])).tolist()


def reduce_repeats(values, temp, metric):
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    if not temp:
        return median(valid)
    return geometric_mean(valid) if metric.endswith("_x") else fmean(valid)


def select_micro(config, blocks):
    """Pick the microbenchmark KV length closest to the midpoint sequence length."""
    micro_map = config["micro"]
    budget = config["args"]["max_new_tokens"]
    if blocks and "input_tokens" in blocks[0]:
        midpoint = fmean(b["input_tokens"] for b in blocks) + budget / 2
    else:
        midpoint = 48 + budget / 2
    chosen = min(micro_map, key=lambda key: abs(int(key) - midpoint))
    return micro_map[chosen], int(chosen)


def _paired_sign_flip_p(log_values, *, alternative="two-sided", draws=10000):
    """Exact/Monte-Carlo paired sign-flip permutation p-value on log-ratios."""
    arr = np.asarray([v for v in log_values if v is not None], dtype=float)
    n = arr.size
    if n < 2:
        return None
    obs = arr.mean()
    exact = n <= 16
    if exact:
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        dist = (bits * arr).mean(axis=1)
    else:
        rng = np.random.default_rng(42)
        signs = rng.choice((-1.0, 1.0), size=(draws, n))
        dist = (signs * arr).mean(axis=1)
    if alternative == "greater":
        extreme = dist >= obs
    elif alternative == "less":
        extreme = dist <= obs
    elif alternative == "two-sided":
        extreme = np.abs(dist) >= abs(obs)
    else:
        raise ValueError(f"Unknown alternative: {alternative}")
    # Full enumeration already includes the observed sign assignment.
    extra = 0 if exact else 1
    return (np.count_nonzero(extreme) + extra) / (dist.size + extra)


def _average_ranks(values):
    """Give every member of a tie the midpoint of its 1-based rank interval."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    midpoints = counts.cumsum() - (counts - 1) / 2
    return midpoints[inverse]


def _spearman(xs, ys):
    """Spearman rank correlation without requiring SciPy."""
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    x_arr = np.asarray([p[0] for p in pairs], dtype=float)
    y_arr = np.asarray([p[1] for p in pairs], dtype=float)
    rx = _average_ranks(x_arr)
    ry = _average_ranks(y_arr)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def summarize(blocks, micro, budget):
    repeats = defaultdict(list)
    for block in blocks:
        runs = block["runs"]
        base = next(r for r in runs if r["k"] == 0)
        for spec in runs:
            if spec["k"] == 0:
                continue
            key = (block["temperature"], spec["k"], block["task"], block["id"])
            repeats[key].append((base, spec))

    prompts = []
    groups = defaultdict(list)
    for (temp, k, task, pid), pairs in sorted(repeats.items()):
        samples = [paired(b, s, micro) for b, s in pairs]
        full = [sample for (b, s), sample in zip(pairs, samples)
                if b["output_tokens"] == s["output_tokens"] == budget]
        valid_decode = sum(1 for s in samples if s["decode_x"] is not None)
        means = {m: reduce_repeats([s[m] for s in samples], temp, m) for m in samples[0]}
        row = dict(temperature=temp, k=k, task=task, id=pid,
                   valid_decode_pairs=valid_decode, full_pairs=len(full))
        for m in ("decode_x", "e2e_x"):
            row["full_" + m] = reduce_repeats([s[m] for s in full], temp, m) if full else None
        prompts.append({**row, **means})
        for group in (task, "all"):
            groups[temp, k, group].append((row, means, pairs))

    summary = []
    for (temp, k, task), entries in sorted(groups.items()):
        rows, means, batches = zip(*entries)
        pairs = [pair for batch in batches for pair in batch]
        bases, specs = zip(*pairs)
        equal = [r for r in rows if r["full_pairs"]]
        valid_dec = [r for r in means if r["decode_x"] is not None]
        result = dict(temperature=temp, k=k, task=task, prompts=len(rows), pairs=len(pairs),
                      greedy_mismatches=sum(not r["greedy_match"] for r in specs) if not temp else None,
                      valid_decode_prompts=len(valid_dec),
                      full_prompts=len(equal), full_pairs=sum(r["full_pairs"] for r in rows))
        for m in ("full_decode_x", "full_e2e_x"):
            vals = [r[m] for r in equal if r[m] is not None]
            result[m] = geometric_mean(vals) if vals else None
        for metric in means[0]:
            values = [r[metric] for r in means]
            valid = [v for v in values if v is not None]
            if not valid:
                result[metric] = None
            else:
                result[metric] = geometric_mean(valid) if metric.endswith("_x") else fmean(valid)
            if metric in ("decode_x", "e2e_x"):
                result[metric + "_lo"], result[metric + "_hi"] = interval(rows, values)
                for name, q in zip(("q25", "median", "q75"), (0.25, 0.5, 0.75)):
                    result[metric + "_" + name] = float(np.quantile(valid, q)) if valid else None
        log_e2e = [math.log(r["e2e_x"]) for r in means if r["e2e_x"] is not None]
        log_dec = [math.log(r["decode_x"]) for r in means if r["decode_x"] is not None]
        result["p_e2e_two_sided"] = _paired_sign_flip_p(log_e2e, alternative="two-sided")
        result["p_decode_two_sided"] = _paired_sign_flip_p(log_dec, alternative="two-sided")
        result["spearman_cal_vs_dec"] = _spearman(
            [r["calibrated_x"] for r in means], [r["decode_x"] for r in means]
        )
        for name, runs in (("base", bases), ("spec", specs)):
            result[name + "_tok_s"] = sum(r["output_tokens"] for r in runs) / sum(
                r["elapsed_s"] for r in runs
            )
        result["pooled_e2e_x"] = result["spec_tok_s"] / result["base_tok_s"]
        # Keep the prompt as the unit. A single divergent repeat excludes it
        # from this sensitivity analysis, but never from the primary estimate.
        matched = [] if temp else [
            metrics["e2e_x"] for _, metrics, batch in entries
            if all(spec["greedy_match"] for _, spec in batch)
        ]
        result["matched_prompts"] = None if temp else len(matched)
        result["matched_e2e_x"] = geometric_mean(matched) if matched else None
        summary.append(result)
    return prompts, summary


def load_measurements(out):
    """Compute from raw records so a report never silently uses stale CSVs."""
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    with (out / "blocks.jsonl").open(encoding="utf-8") as stream:
        blocks = [json.loads(line) for line in stream]
    if len(blocks) != config["blocks"]:
        raise ValueError("Incomplete paired benchmark")
    micro, micro_len = select_micro(config, blocks)
    prompts, summary = summarize(blocks, micro, config["args"]["max_new_tokens"])
    return dict(config=config, blocks=blocks, micro=micro, micro_len=micro_len,
                prompts=prompts, summary=summary)


def analyze(out):
    data = load_measurements(out)
    prompts, summary, micro_len = data["prompts"], data["summary"], data["micro_len"]
    for name, rows in (("prompts", prompts), ("summary", summary)):
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    for r in summary:
        if r["task"] == "all":
            dec = f"{r['decode_x']:.3f}x" if r["decode_x"] is not None else "n/a"
            alpha = f"{r['alpha']:.3f}" if r["alpha"] is not None else "n/a"
            print(f"T={r['temperature']:g} K={r['k']} N={r['prompts']} (micro@{micro_len}) "
                  f"e2e={r['e2e_x']:.3f}x pooled={r['pooled_e2e_x']:.3f}x "
                  f"decode={dec} (valid={r['valid_decode_prompts']}/{r['prompts']}) "
                  f"full={r['full_pairs']}/{r['pairs']} "
                  f"calls/tok={r['calls_per_token']:.3f} alpha={alpha} "
                  f"greedy mismatches={r['greedy_mismatches']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    for directory in parser.parse_args().directories:
        analyze(directory)
