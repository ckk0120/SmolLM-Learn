"""Cross-experiment statistical testing, GPU health audit, and publication plots."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, geometric_mean, median

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import TwoSlopeNorm
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from analyze import analyze, select_micro


def _short_model(name: str) -> str:
    leaf = name.split("/")[-1]
    if leaf == "gpt2":
        return "124M"
    if leaf == "gpt2-medium":
        return "355M"
    if leaf == "gpt2-xl":
        return "1.5B"
    return leaf.replace("SmolLM2-", "").replace("Qwen3-", "").replace("-Base", "")


def _short_hw(config: dict) -> str:
    if config["args"]["device"] == "cpu":
        return f"CPU-{config['args']['threads']}T"
    hw = config.get("hardware", "GPU")
    for tag in ("5090", "5060", "4090", "PRO 6000", "A100", "H100"):
        if tag in hw:
            return f"RTX {tag}" if tag[0].isdigit() or tag.startswith("PRO") else tag
    return hw[:18]


def _run_label(path: Path, config: dict) -> str:
    target = config["target"]
    if "Qwen3" in target:
        family = "Qwen3"
    elif "gpt2" in target.lower():
        family = "GPT-2"
    else:
        family = "SmolLM2"
    pair = f"{family} {_short_model(config['draft'])}->{_short_model(target)}"
    dtype = config["args"].get("dtype", "fp32").upper()
    parts = [_short_hw(config), dtype]
    compile_mode = config["args"].get("compile", "none")
    if compile_mode and compile_mode != "none":
        parts.append("compile" if compile_mode == "reduce-overhead" else compile_mode)
    budget = config["args"].get("max_new_tokens", 64)
    if budget != 64:
        parts.append(f"{budget}tok")
    return f"{pair} ({', '.join(parts)})"


def _parse_float(val: str) -> float | None:
    if val in ("", "None", "nan", "NaN"):
        return None
    return float(val)


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = []
        for raw in csv.DictReader(stream):
            row = {}
            for k, v in raw.items():
                if k in ("id", "task"):
                    row[k] = v
                elif k in ("k", "prompts", "pairs", "full_prompts", "full_pairs",
                           "valid_decode_pairs", "valid_decode_prompts", "greedy_mismatches"):
                    row[k] = None if v in ("", "None") else int(float(v))
                else:
                    row[k] = _parse_float(v)
            rows.append(row)
        return rows


def load_run(directory: Path) -> dict:
    if not (directory / "summary.csv").exists() or not (directory / "prompts.csv").exists():
        analyze(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    with (directory / "blocks.jsonl").open(encoding="utf-8") as stream:
        blocks = [json.loads(line) for line in stream]
    micro, micro_len = select_micro(config, blocks)
    return {
        "dir": directory,
        "name": directory.name,
        "label": _run_label(directory, config),
        "config": config,
        "blocks": blocks,
        "micro": micro,
        "micro_len": micro_len,
        "prompts": _read_csv(directory / "prompts.csv"),
        "summary": _read_csv(directory / "summary.csv"),
    }


def holm_adjust(p_values: list[float | None]) -> list[float | None]:
    """Holm-Bonferroni step-down adjustment preserving None slots."""
    indexed = [(i, p) for i, p in enumerate(p_values) if p is not None and math.isfinite(p)]
    adjusted: list[float | None] = [None] * len(p_values)
    m = len(indexed)
    if not m:
        return adjusted
    indexed.sort(key=lambda pair: pair[1])
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def _one_sample_tests(values: list[float], *, alternative: str = "two-sided") -> dict:
    """Return sample size, median, Cohen's dz, t-test p and Wilcoxon p vs 0."""
    arr = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=float)
    n = int(arr.size)
    if n < 2:
        return {"n": n, "mean": float(arr[0]) if n == 1 else None, "median": float(arr[0]) if n == 1 else None,
                "dz": None, "p_t": None, "p_wilcoxon": None}
    sd = float(np.std(arr, ddof=1))
    dz = float(arr.mean() / sd) if sd > 0 else (math.copysign(math.inf, arr.mean()) if arr.mean() != 0 else 0.0)
    if sd == 0:
        if arr.mean() == 0:
            p_t = 1.0
        elif (alternative == "greater" and arr.mean() > 0) or (alternative == "less" and arr.mean() < 0) or alternative == "two-sided":
            p_t = 0.0
        else:
            p_t = 1.0
    else:
        p_t = float(stats.ttest_1samp(arr, 0.0, alternative=alternative).pvalue)
    nonzero = arr[arr != 0]
    if nonzero.size == 0:
        p_w = 1.0
    else:
        p_w = float(stats.wilcoxon(arr, zero_method="wilcox", alternative=alternative).pvalue)
    return {"n": n, "mean": float(arr.mean()), "median": float(np.median(arr)),
            "dz": dz, "p_t": p_t, "p_wilcoxon": p_w}


def audit_gpu_health(runs: list[dict]) -> list[dict]:
    rows = []
    for run in runs:
        if run["config"]["args"]["device"] != "cuda":
            continue
        samples = []
        for blk in run["blocks"]:
            for key in ("gpu_before", "gpu_after"):
                if blk.get(key):
                    samples.append(blk[key])
        if not samples:
            rows.append({
                "run": run["name"], "label": run["label"], "samples": 0,
                "pstates": "unrecorded", "p8_count": None,
                "sm_mhz_median": None, "sm_mhz_iqr": None, "clock_drift_pct": None,
                "mem_mhz_median": None, "temp_c_median": None, "temp_c_max": None,
                "power_w_median": None,
            })
            continue
        pstates = Counter(s["pstate"] for s in samples if s.get("pstate"))
        sm = [s["sm_mhz"] for s in samples if s.get("sm_mhz") is not None]
        mem = [s["mem_mhz"] for s in samples if s.get("mem_mhz") is not None]
        temp = [s["temp_c"] for s in samples if s.get("temp_c") is not None]
        power = [s["power_w"] for s in samples if s.get("power_w") is not None]
        half = max(1, len(sm) // 2)
        drift = None
        if len(sm) >= 4 and median(sm[:half]) > 0:
            drift = 100.0 * (median(sm[half:]) - median(sm[:half])) / median(sm[:half])
        rows.append({
            "run": run["name"], "label": run["label"], "samples": len(samples),
            "pstates": "; ".join(f"{k}:{v}" for k, v in sorted(pstates.items())),
            "p8_count": pstates.get("P8", 0),
            "sm_mhz_median": median(sm) if sm else None,
            "sm_mhz_iqr": float(np.quantile(sm, 0.75) - np.quantile(sm, 0.25)) if len(sm) >= 2 else 0.0,
            "clock_drift_pct": drift,
            "mem_mhz_median": median(mem) if mem else None,
            "temp_c_median": median(temp) if temp else None,
            "temp_c_max": max(temp) if temp else None,
            "power_w_median": median(power) if power else None,
        })
    return rows


def run_hypotheses(runs: list[dict]) -> list[dict]:
    records = []

    def add(family: str, run_name: str, condition: str, test_name: str,
            n: int, estimate: float | None, p_raw: float | None, effect: float | None, note: str = ""):
        records.append({
            "hypothesis": family, "run": run_name, "condition": condition,
            "test": test_name, "n": n, "estimate": estimate,
            "p_raw": p_raw, "p_holm": None, "effect": effect, "note": note,
        })

    for run in runs:
        by_tk = defaultdict(list)
        for r in run["prompts"]:
            by_tk[(r["temperature"], r["k"])].append(r)
        is_cpu = run["config"]["args"]["device"] == "cpu"

        # H1 (calls_per_token < 1), H2 (CPU log(e2e_x) != 0), H5 (GPU log(e2e_x) > 0)
        for (temp, k), rows in sorted(by_tk.items()):
            cond = f"T={temp:g}, K={k}"
            calls_diff = [r["calls_per_token"] - 1.0 for r in rows if r["calls_per_token"] is not None]
            t1 = _one_sample_tests(calls_diff, alternative="less")
            add("H1", run["name"], cond, "Wilcoxon(calls/tok < 1)", t1["n"],
                1.0 + t1["mean"] if t1["mean"] is not None else None, t1["p_wilcoxon"], t1["dz"],
                f"t-test p={t1['p_t']:.4g}" if t1["p_t"] is not None else "")

            log_e2e = [math.log(r["e2e_x"]) for r in rows if r["e2e_x"] is not None]
            if is_cpu:
                t2 = _one_sample_tests(log_e2e, alternative="two-sided")
                add("H2", run["name"], cond, "Wilcoxon(log e2e_x != 0)", t2["n"],
                    math.exp(t2["mean"]) if t2["mean"] is not None else None, t2["p_wilcoxon"], t2["dz"],
                    f"t-test p={t2['p_t']:.4g}" if t2["p_t"] is not None else "")
            else:
                t5 = _one_sample_tests(log_e2e, alternative="greater")
                add("H5", run["name"], cond, "Wilcoxon(log e2e_x > 0)", t5["n"],
                    math.exp(t5["mean"]) if t5["mean"] is not None else None, t5["p_wilcoxon"], t5["dz"],
                    f"t-test p={t5['p_t']:.4g}" if t5["p_t"] is not None else "")

        # H3: Friedman test across K on the same prompts for each temperature
        temps = sorted({r["temperature"] for r in run["prompts"]})
        for temp in temps:
            ks = sorted({r["k"] for r in run["prompts"] if r["temperature"] == temp})
            if len(ks) < 3:
                continue
            by_pid = defaultdict(dict)
            for r in run["prompts"]:
                if r["temperature"] == temp and r["e2e_x"] is not None:
                    by_pid[r["id"]][r["k"]] = math.log(r["e2e_x"])
            complete = [by_pid[pid] for pid in sorted(by_pid) if all(k in by_pid[pid] for k in ks)]
            if len(complete) >= 2:
                cols = [[row[k] for row in complete] for k in ks]
                stat, p_val = stats.friedmanchisquare(*cols)
                best_k = max(ks, key=lambda k: fmean(row[k] for row in complete))
                add("H3", run["name"], f"T={temp:g}, K in {ks}", "Friedman(log e2e_x)",
                    len(complete), float(best_k), float(p_val), float(stat), f"best_K={best_k}")

        # H4a: Kruskal-Wallis across corpus sources (code / fact / story) on alpha
        for (temp, k), rows in sorted(by_tk.items()):
            groups = defaultdict(list)
            for r in rows:
                if r["alpha"] is not None:
                    groups[r["task"]].append(r["alpha"])
            if len(groups) >= 2 and all(len(v) >= 2 for v in groups.values()):
                stat, p_val = stats.kruskal(*groups.values())
                means = ", ".join(f"{t}={fmean(v):.3f}" for t, v in sorted(groups.items()))
                add("H4a", run["name"], f"T={temp:g}, K={k}", "Kruskal-Wallis(alpha)",
                    sum(len(v) for v in groups.values()), None, float(p_val), float(stat), means)

        # H4b: Paired comparison of T=0 vs highest sampling temperature on alpha
        if 0.0 in temps and any(t > 0 for t in temps):
            t_hi = max(t for t in temps if t > 0)
            ks = sorted({r["k"] for r in run["prompts"] if r["temperature"] in (0.0, t_hi)})
            for k in ks:
                low = {r["id"]: r["alpha"] for r in by_tk[(0.0, k)] if r["alpha"] is not None}
                high = {r["id"]: r["alpha"] for r in by_tk[(t_hi, k)] if r["alpha"] is not None}
                common = sorted(low.keys() & high.keys())
                diffs = [low[pid] - high[pid] for pid in common]
                t4b = _one_sample_tests(diffs, alternative="greater")
                add("H4b", run["name"], f"T=0 vs T={t_hi:g}, K={k}", "Wilcoxon(alpha_0 > alpha_T)",
                    t4b["n"], t4b["mean"], t4b["p_wilcoxon"], t4b["dz"],
                    f"t-test p={t4b['p_t']:.4g}" if t4b["p_t"] is not None else "")

    # H6: Predictive validity of calibrated theory across all pooled summary & prompt points
    for scope, xs, ys in (
        (
            "config_means",
            [r["calibrated_x"] for run in runs for r in run["summary"] if r["task"] == "all" and r["calibrated_x"] is not None and r["decode_x"] is not None],
            [r["decode_x"] for run in runs for r in run["summary"] if r["task"] == "all" and r["calibrated_x"] is not None and r["decode_x"] is not None],
        ),
        (
            "all_prompts",
            [r["calibrated_x"] for run in runs for r in run["prompts"] if r["calibrated_x"] is not None and r["decode_x"] is not None],
            [r["decode_x"] for run in runs for r in run["prompts"] if r["calibrated_x"] is not None and r["decode_x"] is not None],
        ),
    ):
        if len(xs) >= 3:
            res = stats.spearmanr(xs, ys, alternative="greater")
            acc = fmean((x > 1.0) == (y > 1.0) for x, y in zip(xs, ys))
            mae = fmean(abs(x - y) for x, y in zip(xs, ys))
            add("H6", "pooled", scope, "Spearman(calibrated_x, decode_x)",
                len(xs), float(res.statistic), float(res.pvalue), float(acc),
                f"break_even_acc={acc:.1%}, MAE={mae:.3f}")

    # Apply Holm-Bonferroni adjustment within each hypothesis family
    by_family = defaultdict(list)
    for idx, rec in enumerate(records):
        by_family[rec["hypothesis"]].append(idx)
    for idxs in by_family.values():
        adjusted = holm_adjust([records[i]["p_raw"] for i in idxs])
        for i, p_adj in zip(idxs, adjusted):
            records[i]["p_holm"] = p_adj
    return records


def _style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 240,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "mathtext.default": "regular",
        "font.size": 10,
    })


_COLORS = (
    "#3b7ea1", "#e67700", "#5ca46a", "#c94c4c", "#8e6bbf", "#8c624d",
    "#d66ba0", "#6e7b8b", "#2b8a3e", "#0ca678", "#0b3c5d", "#b83227",
)
_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">", "p")

_MODEL_LAYERS = {
    "SmolLM2-135M": 30,
    "SmolLM2-360M": 32,
    "SmolLM2-1.7B": 24,
    "Qwen3-0.6B-Base": 28,
    "Qwen3-1.7B-Base": 28,
    "Qwen3-8B-Base": 36,
    "gpt2": 12,
    "gpt2-medium": 24,
    "gpt2-xl": 48,
}


def _run_style(idx: int) -> tuple[str, str]:
    return _COLORS[idx % len(_COLORS)], _MARKERS[idx % len(_MARKERS)]


def _pretty_label(run: dict) -> str:
    return run["label"].replace("->", "→")


def _layer_tag(config: dict) -> str:
    d_leaf = config.get("draft", "").split("/")[-1]
    t_leaf = config.get("target", "").split("/")[-1]
    if d_leaf in _MODEL_LAYERS and t_leaf in _MODEL_LAYERS:
        return f"[{_MODEL_LAYERS[d_leaf]}L/{_MODEL_LAYERS[t_leaf]}L]"
    return ""


def _short_name(run: dict) -> str:
    cfg = run["config"]
    target = cfg["target"]
    d_short = _short_model(cfg["draft"])
    t_short = _short_model(target)
    if "Qwen3" in target:
        base = f"Qwen3 {d_short}"
    elif "gpt2" in target.lower():
        base = f"GPT-2 {d_short}"
    else:
        base = f"Smol {d_short}→{t_short}"
    tags = []
    if cfg["args"]["device"] == "cpu":
        tags.append("CPU")
    elif "5090" in cfg.get("hardware", ""):
        if "SmolLM2" in target:
            tags.append("5090")
    elif cfg["args"].get("dtype", "fp32") == "bf16" and "360M" in target:
        tags.append("BF16")
    elif "360M" in target:
        tags.append("5060")
    if cfg["args"].get("compile", "none") not in ("none", "", None):
        tags.append("compile")
    budget = cfg["args"].get("max_new_tokens", 64)
    if budget != 64:
        tags.append(f"{budget}tok")
    return f"{base} ({', '.join(tags)})" if tags else base


def _best_row(run: dict, temp: float | None = None) -> dict | None:
    all_rows = [r for r in run["summary"] if r["task"] == "all" and r["e2e_x"] is not None]
    if not all_rows:
        return None
    if temp is not None:
        sub = [r for r in all_rows if r["temperature"] == temp]
        if sub:
            all_rows = sub
    return max(all_rows, key=lambda r: r["e2e_x"])


def plot_fig1_speedup_vs_k(runs: list[dict], fig_dir: Path) -> None:
    temps = sorted({r["temperature"] for run in runs for r in run["summary"] if r["task"] == "all"})
    show_temps = [t for t in (0.0, 0.8) if t in temps] or temps[:2]
    all_ks = sorted({r["k"] for run in runs for r in run["summary"] if r["task"] == "all"})
    k_to_x = {k: i for i, k in enumerate(all_ks)}

    ncol = min(3, max(1, len(runs) + 1))
    legend_rows = math.ceil((len(runs) + 1) / ncol)
    fig_h = 4.75 + 0.34 * legend_rows
    fig, axes = plt.subplots(1, len(show_temps), figsize=(6.9 * len(show_temps), fig_h), squeeze=False, sharey=True)
    legend_handles: dict[str, object] = {}

    y_vals_all = []
    for ax_i, (ax, temp) in enumerate(zip(axes[0], show_temps)):
        winner_peaks = []
        for idx, run in enumerate(runs):
            rows = sorted(
                [r for r in run["summary"] if r["task"] == "all" and r["temperature"] == temp],
                key=lambda r: r["k"],
            )
            if not rows:
                continue
            color, marker = _run_style(idx)
            xs = [k_to_x[r["k"]] for r in rows]
            ys = [r["e2e_x"] for r in rows]
            y_vals_all.extend(ys)
            is_winner = max(ys) > 1.03
            lw = 2.4 if is_winner else 1.45
            ms = 6.5 if is_winner else 4.8
            alpha = 0.98 if is_winner else 0.76
            zorder = 5 if is_winner else 3

            has_ci = all(r["e2e_x_lo"] is not None and r["e2e_x_hi"] is not None for r in rows)
            lbl = _pretty_label(run)
            if has_ci:
                yerr = [[y - r["e2e_x_lo"] for y, r in zip(ys, rows)],
                        [r["e2e_x_hi"] - y for y, r in zip(ys, rows)]]
                y_vals_all.extend([r["e2e_x_hi"] for r in rows])
                handle = ax.errorbar(
                    xs, ys, yerr=yerr, color=color, marker=marker, markersize=ms,
                    capsize=3 if is_winner else 2.2, linewidth=lw, elinewidth=1.3 if is_winner else 0.95,
                    alpha=alpha, zorder=zorder, label=lbl,
                )
            else:
                (handle,) = ax.plot(
                    xs, ys, color=color, marker=marker, markersize=ms,
                    linewidth=lw, alpha=alpha, zorder=zorder, label=lbl,
                )
            legend_handles.setdefault(lbl, handle)
            if is_winner:
                best_i = max(range(len(ys)), key=lambda i: ys[i])
                top_y = rows[best_i]["e2e_x_hi"] if has_ci else ys[best_i]
                winner_peaks.append((xs[best_i], top_y, ys[best_i], color))

        for px, py_top, val, color in winner_peaks:
            ax.annotate(
                f"{val:.2f}×", xy=(px, py_top), xytext=(0, 5), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=color, zorder=7,
            )

        ref = ax.axhline(1.0, color="#2d3748", linestyle="--", linewidth=1.2, zorder=2, label="Break-even (1.0×)")
        legend_handles.setdefault("Break-even (1.0×)", ref)
        ax.set_xticks(range(len(all_ks)))
        ax.set_xticklabels([str(k) for k in all_ks])
        ax.set_xlim(-0.28, len(all_ks) - 0.72)
        ax.set_xlabel("Draft length $K$")
        ax.set_title("Greedy ($T = 0$)" if temp == 0 else f"Sampling ($T = {temp:g}$)")

    y_hi = max(1.18, (max(y_vals_all) if y_vals_all else 1.2) + 0.14)
    y_lo = max(0.0, (min(y_vals_all) if y_vals_all else 0.2) - 0.08)
    for ax_i, ax in enumerate(axes[0]):
        ax.set_ylim(y_lo, y_hi)
        ax.axhspan(1.0, y_hi, color="#e6f4ea", alpha=0.5, zorder=0)
        if ax_i == 0:
            ax.text(0.98, 0.96, "Speedup region (> 1.0×)", transform=ax.transAxes,
                    ha="right", va="top", fontsize=8.3, color="#22663a", style="italic")

    axes[0][0].set_ylabel("End-to-end speedup $S_{\\mathrm{e2e}}$ (geometric mean, 95% CI)")
    ordered_labels = [_pretty_label(run) for run in runs if _pretty_label(run) in legend_handles] + ["Break-even (1.0×)"]
    ordered_handles = [legend_handles[lbl] for lbl in ordered_labels]
    bottom = min(0.42, 0.06 + 0.055 * legend_rows)
    fig.legend(ordered_handles, ordered_labels, loc="lower center", ncol=ncol,
               frameon=False, fontsize=8.7, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Fig 1. End-to-End Speedup vs. Draft Length $K$", y=0.985)
    fig.tight_layout(rect=(0, bottom, 1, 0.945))
    fig.savefig(fig_dir / "fig1_speedup_vs_k.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_latency_breakdown(runs: list[dict], fig_dir: Path) -> None:
    n = len(runs)
    ncols = min(n, 4)
    nrows = math.ceil(n / ncols)
    has_spare_cell = (nrows * ncols) > n
    fig_h = 3.25 * nrows + (0.45 if has_spare_cell else 0.95)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.15 * ncols, fig_h), squeeze=False)
    flat_axes = list(axes.flat)

    for ax, run in zip(flat_axes, runs):
        temps = sorted({r["temperature"] for r in run["summary"] if r["task"] == "all"})
        temp = 0.0 if 0.0 in temps else temps[0]
        rows = sorted(
            [r for r in run["summary"] if r["task"] == "all" and r["temperature"] == temp],
            key=lambda r: r["k"],
        )
        if not rows:
            continue
        labels = ["Base", *(f"K={r['k']}" for r in rows)]
        x = np.arange(len(labels))
        base_ms = rows[0]["base_ms"] or 0.0
        draft = [0.0, *(r["draft_ms"] or 0.0 for r in rows)]
        verify = [0.0, *(r["verify_ms"] or 0.0 for r in rows)]
        other = [0.0, *(r["other_ms"] or 0.0 for r in rows)]

        ax.bar([0], [base_ms], color="#6c757d", width=0.68, label="Target baseline")
        ax.bar(x[1:], draft[1:], color="#2b6cb0", width=0.68, label="Draft ($t_{\\mathrm{draft}}$)")
        ax.bar(x[1:], verify[1:], bottom=draft[1:], color="#dd6b20", width=0.68,
               label="Verify + rollback ($t_{\\mathrm{verify}}$)")
        if max(other) > base_ms * 0.01:
            ax.bar(x[1:], other[1:], bottom=[d + v for d, v in zip(draft[1:], verify[1:])],
                   color="#a0aec0", width=0.68)
        ax.axhline(base_ms, color="#4a5568", linestyle=":", linewidth=1.1)

        best_r = max(rows, key=lambda r: r["e2e_x"] if r["e2e_x"] is not None else -1.0)
        best_e2e = best_r["e2e_x"] or 0.0
        is_win = best_e2e > 1.02
        if is_win:
            win_idx = [r["k"] for r in rows].index(best_r["k"]) + 1
            win_h = draft[win_idx] + verify[win_idx] + other[win_idx]
            ax.annotate(f"{best_e2e:.2f}×", xy=(win_idx, win_h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=8.2, fontweight="bold", color="#22663a")
            ax.set_facecolor("#f7fcf8")

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, max(base_ms, max(d + v + o for d, v, o in zip(draft, verify, other))) * 1.15)
        title_color = "#1b5e20" if is_win else "#1a202c"
        ax.set_title(
            f"{_pretty_label(run)}\n$T={temp:g}$  |  Best: {best_e2e:.2f}× ($K={best_r['k']}$)",
            fontsize=8.5, color=title_color,
        )
        ax.set_ylabel("Decode (ms / tok)", fontsize=8.6)

    handles, labels = flat_axes[0].get_legend_handles_labels()
    for i, ax in enumerate(flat_axes[n:]):
        if i == 0 and has_spare_cell:
            ax.axis("off")
            ax.legend(handles, labels, loc="center", frameon=True, framealpha=0.95,
                      edgecolor="#cbd5e0", fontsize=9.8, title="Decode Latency Components",
                      title_fontsize=10.2)
        else:
            ax.set_visible(False)

    if has_spare_cell:
        fig.suptitle("Fig 2. Per-Token Decode Latency Breakdown", y=0.992)
        fig.tight_layout(rect=(0, 0.0, 1, 0.965))
    else:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5,
                   bbox_to_anchor=(0.5, 0.01))
        fig.suptitle("Fig 2. Per-Token Decode Latency Breakdown", y=0.99)
        fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    fig.savefig(fig_dir / "fig2_latency_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_microbench(runs: list[dict], fig_dir: Path) -> None:
    ncol = min(3, max(1, len(runs) + 1))
    legend_rows = math.ceil((len(runs) + 1) / ncol)
    fig_h = max(5.2, 0.48 * len(runs) + 1.55 + 0.34 * legend_rows)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, fig_h), gridspec_kw={"width_ratios": [1.22, 1.0]},
    )

    y = np.arange(len(runs))
    h = 0.36
    c64 = [r["config"]["micro"]["64"]["c"] for r in runs]
    c256 = [r["config"]["micro"]["256"]["c"] for r in runs]
    ax1.axvspan(0, 0.35, color="#e6f4ea", alpha=0.55, zorder=0, label="Low-$c$ zone ($c \\leq 0.35$)")
    ax1.barh(y - h / 2, c64, height=h, label="KV len = 64", color="#2b6cb0", zorder=3)
    ax1.barh(y + h / 2, c256, height=h, label="KV len = 256", color="#90cdf4", zorder=3)
    max_c = max(max(c64), max(c256), 1.0)
    for idx, (v1, v2) in enumerate(zip(c64, c256)):
        ax1.text(v1 + max_c * 0.014, idx - h / 2, f"{v1:.2f}", va="center", fontsize=8.0,
                 fontweight="bold" if v1 <= 0.35 else "normal",
                 color="#1b5e20" if v1 <= 0.35 else "#1a202c")
        ax1.text(v2 + max_c * 0.014, idx + h / 2, f"{v2:.2f}", va="center", fontsize=7.8, color="#4a5568")
    ax1.axvline(1.0, color="#c53030", linestyle="--", linewidth=1.1, zorder=4)
    ax1.text(1.02, len(runs) - 0.55, "$c = 1$ (draft slower)", color="#c53030", fontsize=7.8, va="bottom")

    y_labels = []
    for r in runs:
        ltag = _layer_tag(r["config"])
        lbl = _pretty_label(r)
        if ltag and " (" in lbl:
            head, tail = lbl.split(" (", 1)
            lbl = f"{head} {ltag} ({tail}"
        y_labels.append(lbl)
    ax1.set_yticks(y)
    ax1.set_yticklabels(y_labels, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlabel("Single-step cost ratio $c = t_{\\mathrm{draft}}(1) / t_{\\mathrm{target}}(1)$")
    ax1.set_title("(a) Draft-to-Target Cost Ratio $c$ (with Layer Ratio $[L_d/L_t]$)")
    ax1.set_xlim(0, max_c * 1.24)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.3)

    # Panel (b): evenly spaced m = K + 1 so m=1,2,3 do not crowd
    all_ms = sorted({int(k) for run in runs for k in run["micro"]["v"]})
    m_to_x = {m: i for i, m in enumerate(all_ms)}
    has_cpu = False
    has_compile = False
    has_eager_plateau = False
    for idx, run in enumerate(runs):
        color, marker = _run_style(idx)
        v_map = run["micro"]["v"]
        ms = sorted(int(k) for k in v_map)
        xs = [m_to_x[m] for m in ms]
        vs = [v_map[str(m)] for m in ms]
        is_cpu = run["config"]["args"]["device"] == "cpu"
        is_comp = run["config"]["args"].get("compile", "none") not in ("none", "", None)
        has_cpu = has_cpu or is_cpu
        has_compile = has_compile or is_comp
        if not is_cpu and not is_comp and vs[-1] >= 1.11:
            has_eager_plateau = True
        lw = 2.3 if (is_cpu or is_comp) else 1.45
        alpha = 0.98 if (is_cpu or is_comp) else 0.78
        zorder = 5 if (is_cpu or is_comp) else 3
        ax2.plot(xs, vs, color=color, marker=marker, markersize=6.0 if (is_cpu or is_comp) else 4.8,
                 linewidth=lw, alpha=alpha, zorder=zorder, label=_pretty_label(run))

    ax2.axhline(1.0, color="#2f855a", linestyle="--", linewidth=1.2, zorder=2, label="Ideal free batching ($v = 1$)")
    last_x = len(all_ms) - 1
    if has_cpu:
        ax2.annotate("CPU compute-bound\n(rises to 1.40×)", xy=(last_x, 1.399),
                     xytext=(last_x - 1.45, 1.35), fontsize=8.0, color="#b85c00", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85, edgecolor="none"),
                     arrowprops=dict(arrowstyle="->", color="#b85c00", lw=0.9))
    if has_eager_plateau:
        ax2.text(1.55, 1.225, "Eager GPU plateau (~1.12–1.20×)",
                 ha="center", va="bottom", fontsize=8.0, color="#4a5568", style="italic",
                 bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.8, edgecolor="none"))
    if has_compile:
        ax2.annotate("CUDA Graph\n(1.00–1.05×)", xy=(last_x, 1.046),
                     xytext=(last_x - 0.15, 0.90), ha="right", va="top",
                     fontsize=8.0, color="#0b3c5d", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.88, edgecolor="none"),
                     arrowprops=dict(arrowstyle="->", color="#0b3c5d", lw=0.9))

    ax2.set_xticks(range(len(all_ms)))
    ax2.set_xticklabels([str(m) for m in all_ms])
    ax2.set_xlim(-0.22, len(all_ms) - 0.75)
    ax2.set_xlabel("Target forward width $m = K + 1$")
    ax2.set_ylabel("Relative target latency $v(m) = t(m) / t(1)$")
    ax2.set_title("(b) Target Parallel Verification Scaling $v(K+1)$")

    handles, labels = ax2.get_legend_handles_labels()
    bottom = min(0.36, 0.06 + 0.045 * legend_rows)
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=8.4, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Fig 3. Microbenchmark Diagnostics ($c$ and $v(K+1)$)", y=0.985)
    fig.tight_layout(rect=(0, bottom, 1, 0.945))
    fig.savefig(fig_dir / "fig3_microbench.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_task_temp(runs: list[dict], fig_dir: Path) -> None:
    primary = max(runs, key=lambda r: (len({p["temperature"] for p in r["prompts"]}), r["config"]["args"]["device"] == "cuda"))
    tasks = sorted({r["task"] for r in primary["prompts"]})
    temps = sorted({r["temperature"] for r in primary["prompts"]})
    k_pick = 4 if any(r["k"] == 4 for r in primary["prompts"]) else primary["prompts"][0]["k"]

    # Identify candidate runs for cross-family Δα(T=0.8 - T=0) at K=4
    preferred_order = ("gpu-small", "cloud-q06", "cloud-q17", "cloud-q06-compiled", "cloud-gpt2")
    by_name = {r["name"]: r for r in runs}
    delta_runs = [by_name[n] for n in preferred_order if n in by_name]
    if len(delta_runs) < 2:
        delta_runs = [r for r in runs if 0.0 in {p["temperature"] for p in r["prompts"]}
                      and any(p["temperature"] > 0 for p in r["prompts"])][:5]

    # Identify best winning run for panel (c) corpus speedup showcase
    winner_run = max(
        runs,
        key=lambda r: max((s["e2e_x"] or 0.0) for s in r["summary"] if s["task"] == "all"),
    )
    has_rich_suite = len(delta_runs) >= 3 and max((s["e2e_x"] or 0.0) for s in winner_run["summary"] if s["task"] == "all") > 1.05

    if has_rich_suite:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 4.75), gridspec_kw={"width_ratios": [1.05, 1.15, 1.05]})
    else:
        fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(11.4, 4.5))
        ax2 = None

    # Panel (a): Acceptance rate across temperatures on primary factorial run
    width = 0.74 / max(1, len(temps))
    x = np.arange(len(tasks))
    temp_colors = ("#2b6cb0", "#ed8936", "#38a169", "#e53e3e")
    for idx, temp in enumerate(temps):
        offset = (idx - (len(temps) - 1) / 2) * width
        a_vals = []
        for t_i, task in enumerate(tasks):
            sub = [r for r in primary["prompts"] if r["task"] == task and r["temperature"] == temp and r["k"] == k_pick]
            alphas = [r["alpha"] for r in sub if r["alpha"] is not None]
            a_vals.append(fmean(alphas) if alphas else np.nan)
            ax1.scatter(np.full(len(alphas), t_i + offset), alphas, color="#1a202c", s=14, alpha=0.45, zorder=4)
        lbl = "$T=0$" if temp == 0 else f"$T={temp:g}$"
        ax1.bar(x + offset, a_vals, width=width * 0.88, color=temp_colors[idx % len(temp_colors)],
                alpha=0.84, label=lbl, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks)
    ax1.set_ylim(0.38, 1.05)
    ax1.set_ylabel("Conditional acceptance rate $\\alpha$")
    ax1.set_title(f"(a) Temperature Sweep ({_short_name(primary)}, $K={k_pick}$)", fontsize=9.8)
    ax1.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92, fontsize=8.0)

    # Panel (b): Cross-family matched-prompt Δα = α(T=0.8) - α(T=0) at K=4
    if ax2 is not None:
        task_colors = {"code": "#2b6cb0", "fact": "#dd6b20", "story": "#38a169"}
        x2 = np.arange(len(delta_runs))
        w2 = 0.74 / max(1, len(tasks))
        for t_i, task in enumerate(tasks):
            offset = (t_i - (len(tasks) - 1) / 2) * w2
            deltas = []
            for run in delta_runs:
                t_hi = 0.8 if 0.8 in {p["temperature"] for p in run["prompts"]} else max(
                    p["temperature"] for p in run["prompts"] if p["temperature"] > 0
                )
                p0 = {p["id"]: p["alpha"] for p in run["prompts"]
                      if p["task"] == task and p["temperature"] == 0.0 and p["k"] == k_pick and p["alpha"] is not None}
                p1 = {p["id"]: p["alpha"] for p in run["prompts"]
                      if p["task"] == task and p["temperature"] == t_hi and p["k"] == k_pick and p["alpha"] is not None}
                common = sorted(p0.keys() & p1.keys())
                deltas.append(fmean(p1[pid] - p0[pid] for pid in common) if common else 0.0)
            ax2.bar(x2 + offset, deltas, width=w2 * 0.88, color=task_colors.get(task, "#718096"),
                    alpha=0.86, label=task, zorder=3)
        ax2.axhline(0.0, color="#2d3748", linewidth=1.1, zorder=4)
        ax2.set_xticks(x2)
        ax2.set_xticklabels([_short_name(r).replace("135M→360M", "135→360").replace(" (", "\n(") for r in delta_runs], fontsize=8.0)
        ax2.set_ylabel("$\\Delta\\alpha = \\alpha(T=0.8) - \\alpha(T=0)$")
        ax2.set_title(f"(b) Cross-Family Task × Temp Crossover ($K={k_pick}$)", fontsize=9.8)
        ax2.legend(loc="lower right", ncol=3, frameon=True, framealpha=0.9, fontsize=8.2)

    # Panel (c): Corpus speedup spread on best winning config (or primary if no winner)
    showcase = winner_run if has_rich_suite else primary
    show_ks = [k for k in (4, 8) if any(r["k"] == k for r in showcase["summary"])] or [k_pick]
    show_ts = [t for t in (0.0, 0.8) if any(r["temperature"] == t for r in showcase["summary"])] or temps[:2]
    combos = [(t, k) for k in show_ks for t in show_ts]
    combo_colors = ("#0b3c5d", "#3b7ea1", "#2b8a3e", "#74c69d")
    w3 = 0.76 / max(1, len(combos))
    max_y3 = 1.1
    for c_i, (temp, k_val) in enumerate(combos):
        offset = (c_i - (len(combos) - 1) / 2) * w3
        vals = []
        for task in tasks:
            row = next((r for r in showcase["summary"]
                        if r["task"] == task and r["temperature"] == temp and r["k"] == k_val), None)
            vals.append(row["e2e_x"] if row and row["e2e_x"] is not None else np.nan)
        bars = ax3.bar(x + offset, vals, width=w3 * 0.88, color=combo_colors[c_i % len(combo_colors)],
                       alpha=0.88, label=f"$K={k_val}$, $T={temp:g}$", zorder=3)
        for bar, v in zip(bars, vals):
            if math.isfinite(v):
                max_y3 = max(max_y3, v)
                ax3.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}×",
                         ha="center", va="bottom", fontsize=7.4, rotation=0, color="#1a202c")
    ax3.axhline(1.0, color="#2d3748", linestyle="--", linewidth=1.1, zorder=2)
    ax3.set_xticks(x)
    ax3.set_xticklabels(tasks)
    ax3.set_ylim(0, max_y3 * 1.16)
    ax3.set_ylabel("End-to-end speedup $S_{\\mathrm{e2e}}$")
    panel_tag = "(c)" if ax2 is not None else "(b)"
    ax3.set_title(f"{panel_tag} Corpus Speedup Spread ({_short_name(showcase)})", fontsize=9.8)
    ax3.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.8)

    fig.suptitle("Fig 4. Corpus Predictability & Task–Temperature Interaction", y=0.99)
    fig.tight_layout(rect=(0, 0.0, 1, 0.945))
    fig.savefig(fig_dir / "fig4_task_temp.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_phase_and_theory(runs: list[dict], fig_dir: Path) -> None:
    ncol = min(3, max(1, len(runs)))
    legend_rows = math.ceil(len(runs) / ncol)
    fig_h = 5.0 + 0.34 * legend_rows
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, fig_h))

    # Left panel: (c, alpha) phase diagram with v=1.0 (ideal/compile) & v=1.18 (eager GPU) envelopes
    alpha_grid = np.linspace(0.05, 0.995, 400)
    # Envelope across K in {1, 2, 4, 8}: S_cal = 1 => c = (sum_{i=1}^K alpha^i - (v - 1)) / K
    def _envelope_c(v_val: float, ks=(1, 2, 4, 8)):
        curves = []
        for k in ks:
            acc_sum = sum(alpha_grid ** i for i in range(1, k + 1))
            curves.append((acc_sum - (v_val - 1.0)) / k)
        return np.maximum.reduce(curves)

    c_v1 = _envelope_c(1.0)
    c_v118 = _envelope_c(1.18)
    c_k4_v1 = sum(alpha_grid ** i for i in range(1, 5)) / 4.0
    m118 = c_v118 >= 0.0

    (l1,) = ax1.plot(c_v1, alpha_grid, "-", linewidth=1.8, color="#1b5e20",
                     label="$S_{\\mathrm{cal}}=1$ envelope ($v=1.0$, ideal / compile)")
    (l2,) = ax1.plot(c_v118[m118], alpha_grid[m118], "--", linewidth=1.8, color="#c53030",
                     label="$S_{\\mathrm{cal}}=1$ envelope ($v=1.18$, Eager GPU)")
    (l3,) = ax1.plot(c_k4_v1, alpha_grid, ":", linewidth=1.3, color="#2d3748",
                     label="$S_{\\mathrm{ideal}}=1$ ($K=4, v=1.0$)")
    ax1.fill_betweenx(alpha_grid, 0, np.clip(c_v118, 0, None), color="#c6f6d5", alpha=0.32, zorder=0)
    ax1.fill_betweenx(alpha_grid, np.clip(c_v118, 0, None), c_v1, color="#fef3c7", alpha=0.45, zorder=0)
    boundary_handles = [l1, l2, l3]

    # Plot one clear point per configuration: its best T=0 (or first T) K* speedup
    norm = TwoSlopeNorm(vmin=0.25, vcenter=1.0, vmax=1.55)
    run_handles, run_labels = [], []
    pts = []
    for idx, run in enumerate(runs):
        _, marker = _run_style(idx)
        temps = sorted({r["temperature"] for r in run["summary"] if r["task"] == "all"})
        t_pick = 0.0 if 0.0 in temps else temps[0]
        best = _best_row(run, temp=t_pick)
        if not best or best["alpha"] is None:
            continue
        c_val = run["micro"]["c"]
        a_val = best["alpha"]
        e_val = best["e2e_x"]
        pts.append((c_val, a_val, e_val, marker, run))
        sc = ax1.scatter([c_val], [a_val], c=[e_val], cmap="RdYlGn", norm=norm,
                         marker=marker, s=110, edgecolors="#1a202c", linewidths=0.9, zorder=6)
        run_handles.append(plt.Line2D([0], [0], marker=marker, color="w",
                                      markerfacecolor="#718096", markeredgecolor="#1a202c", markersize=7.5))
        run_labels.append(_pretty_label(run))

    # Add spacious non-overlapping data-coord callouts for the 6 landmark points
    # (only apply in full multi-family plot where x reaches > 1.5; for narrow subsets stay clean)
    max_c = max((p[0] for p in pts), default=1.0)
    landmarks = {
        "cloud-q06-compiled": (0.04, 0.94, "left", "Qwen3 compile\n(1.47×)"),
        "cloud-gpt2m": (0.62, 0.94, "center", "GPT-2M\n(1.02×)"),
        "cloud-gpt2": (0.04, 0.48, "left", "GPT-2 124M\n(1.20×)"),
        "cpu-small": (0.66, 0.46, "center", "CPU-4T\n(1.22×)"),
        "cloud-q17": (1.18, 0.93, "left", "Qwen3 Eager\n(lost to v=1.18)"),
        "gpu-smol360": (1.88, 0.56, "center", "SmolLM2 360M→1.7B\n(c = 2.06)"),
    }
    if max_c > 1.5:
        for c_val, a_val, e_val, _, run in pts:
            if run["name"] in landmarks:
                tx, ty, ha, label_txt = landmarks[run["name"]]
                is_win = e_val >= 1.05
                ax1.annotate(
                    label_txt, xy=(c_val, a_val), xytext=(tx, ty), textcoords="data",
                    ha=ha, va="center", fontsize=7.8,
                    fontweight="bold" if is_win else "normal",
                    color="#1b5e20" if is_win else "#2d3748",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.82, edgecolor="none"),
                    arrowprops=dict(arrowstyle="->", color="#4a5568", lw=0.75, shrinkA=2, shrinkB=5),
                    zorder=7,
                )

    if pts:
        cbar = fig.colorbar(sc, ax=ax1, pad=0.02)
        cbar.set_label("Best end-to-end speedup $S_{\\mathrm{e2e}}$ (center = 1.0×)")
    ax1.set_xlim(0, max(1.08, max_c * 1.12))
    ax1.set_ylim(0.05, 1.04)
    ax1.set_xlabel("Single-step draft/target cost ratio $c$")
    ax1.set_ylabel("Conditional acceptance rate $\\alpha$ (at optimal $K^*$)")
    ax1.set_title("(a) Speedup Condition Phase Diagram $(c, \\alpha)$")
    ax1.legend(handles=boundary_handles, loc="lower right", fontsize=7.9, frameon=True, framealpha=0.92)

    # Right panel: Ideal vs Calibrated theory against empirical decode_x
    ideal_x, cal_x, emp_x = [], [], []
    for run in runs:
        for r in run["summary"]:
            if r["task"] == "all" and r["decode_x"] is not None and r["calibrated_x"] is not None:
                ideal_x.append(r["ideal_x"])
                cal_x.append(r["calibrated_x"])
                emp_x.append(r["decode_x"])
    if emp_x:
        lo = min(min(ideal_x), min(cal_x), min(emp_x)) * 0.85
        hi = max(max(ideal_x), max(cal_x), max(emp_x)) * 1.10
        # Highlight false-positive quadrant (Predicted > 1, Empirical < 1)
        ax2.fill_between([1.0, hi], lo, 1.0, color="#fed7d7", alpha=0.35, zorder=0)
        ax2.plot([lo, hi], [lo, hi], color="#2d3748", linestyle="--", linewidth=1.1, label="$y = x$ (perfect)")
        ax2.scatter(ideal_x, emp_x, facecolors="none", edgecolors="#718096", marker="o", s=54,
                    linewidths=1.2, zorder=3, label="Ideal formula ($v = 1$)")
        ax2.scatter(cal_x, emp_x, color="#2b6cb0", marker="^", s=58, alpha=0.92,
                    zorder=4, label="Calibrated formula ($v(K+1)$)")
        ax2.axvline(1.0, color="#a0aec0", linestyle=":", linewidth=1.0)
        ax2.axhline(1.0, color="#a0aec0", linestyle=":", linewidth=1.0)

        rho_i = stats.spearmanr(ideal_x, emp_x).statistic if len(emp_x) >= 3 else float("nan")
        mae_i = fmean(abs(x - y) for x, y in zip(ideal_x, emp_x))
        acc_i = fmean((x > 1.0) == (y > 1.0) for x, y in zip(ideal_x, emp_x))
        fp_i = sum(1 for x, y in zip(ideal_x, emp_x) if x > 1.0 and y <= 1.0)

        rho_c = stats.spearmanr(cal_x, emp_x).statistic if len(emp_x) >= 3 else float("nan")
        mae_c = fmean(abs(x - y) for x, y in zip(cal_x, emp_x))
        acc_c = fmean((x > 1.0) == (y > 1.0) for x, y in zip(cal_x, emp_x))
        fp_c = sum(1 for x, y in zip(cal_x, emp_x) if x > 1.0 and y <= 1.0)

        ax2.text(
            0.035, 0.95,
            f"Ideal ($v=1$):      $\\rho={rho_i:.3f}$, MAE={mae_i:.3f}, acc={acc_i:.1%}\n"
            f"Calibrated ($v$):  $\\rho={rho_c:.3f}$, MAE={mae_c:.3f}, acc={acc_c:.1%}",
            transform=ax2.transAxes, va="top", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.92, edgecolor="#cbd5e0"),
        )
        if hi > 1.08:
            ax2.text(hi - 0.03, 0.94, f"False-positive zone\n(Ideal: {fp_i}, Cal: {fp_c})",
                     ha="right", va="top", fontsize=7.8, color="#9b2c2c", style="italic")
        ax2.set_xlim(lo, hi)
        ax2.set_ylim(lo, hi)
    ax2.set_xlabel("Predicted decode speedup")
    ax2.set_ylabel("Empirical decode speedup $S_{\\mathrm{dec}}$")
    ax2.set_title("(b) Theoretical Prediction vs. Empirical Decode Speedup")
    ax2.legend(loc="lower right", fontsize=8.4, frameon=True, framealpha=0.92)

    bottom = min(0.36, 0.06 + 0.05 * legend_rows)
    fig.legend(run_handles, run_labels, loc="lower center", ncol=ncol,
               frameon=False, fontsize=8.4, bbox_to_anchor=(0.5, 0.01),
               title="Marker shapes in (a) by configuration", title_fontsize=8.6)
    fig.suptitle("Fig 5. Speedup Conditions & Theory-vs-Empirical Comparison", y=0.985)
    fig.tight_layout(rect=(0, bottom, 1, 0.945))
    fig.savefig(fig_dir / "fig5_phase_and_theory.png", bbox_inches="tight")
    plt.close(fig)


def write_markdown(out: Path, runs: list[dict], gpu_rows: list[dict], hyp_rows: list[dict]) -> None:
    lines = ["# 实验统计检验与诊断汇总", ""]
    lines.append("## 1. 纳入分析的实验目录")
    lines.append("")
    lines.append("| 目录 | 配置说明 | 选用微基准长度 | c | v(2) | v(3) | v(5) | v(9) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for run in runs:
        v = run["micro"]["v"]
        lines.append(
            f"| `{run['name']}` | {run['label']} | {run['micro_len']} | {run['micro']['c']:.3f} | "
            f"{v.get('2', 0):.2f} | {v.get('3', 0):.2f} | {v.get('5', 0):.2f} | {v.get('9', 0):.2f} |"
        )
    if gpu_rows:
        lines.extend(["", "## 2. GPU 频率与温度稳定性核查", ""])
        lines.append("| 目录 | 采样数 | P-State 分布 | P8 次数 | SM 中位(MHz) | SM IQR | 前后半程频漂(%) | 最高温度(°C) |")
        lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
        for g in gpu_rows:
            fmt = lambda x, s="{:.1f}": "n/a" if x is None else s.format(x)
            lines.append(
                f"| `{g['run']}` | {g['samples']} | {g['pstates']} | {g['p8_count']} | "
                f"{fmt(g['sm_mhz_median'], '{:.0f}')} | {fmt(g['sm_mhz_iqr'], '{:.0f}')} | "
                f"{fmt(g['clock_drift_pct'], '{:+.1f}')} | {fmt(g['temp_c_max'], '{:.0f}')} |"
            )
    lines.extend(["", "## 3. 假设检验结果（H1–H6，含 Holm-Bonferroni 校正）", ""])
    lines.append("| 假设 | 目录 | 条件 | 检验方法 | N | 估计值 | 原始 p | Holm p | 效应量 | 备注 |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for h in hyp_rows:
        f3 = lambda x: "n/a" if x is None or not math.isfinite(x) else f"{x:.3f}"
        fp = lambda x: "n/a" if x is None or not math.isfinite(x) else f"{x:.4g}"
        lines.append(
            f"| **{h['hypothesis']}** | `{h['run']}` | {h['condition']} | {h['test']} | {h['n']} | "
            f"{f3(h['estimate'])} | {fp(h['p_raw'])} | {fp(h['p_holm'])} | {f3(h['effect'])} | {h['note']} |"
        )
    (out / "hypotheses.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_report(directories: list[Path], out: Path) -> None:
    runs = [load_run(d) for d in directories]
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    gpu_rows = audit_gpu_health(runs)
    hyp_rows = run_hypotheses(runs)
    if gpu_rows:
        with (out / "gpu_health.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=gpu_rows[0].keys())
            writer.writeheader()
            writer.writerows(gpu_rows)
    if hyp_rows:
        with (out / "hypotheses.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=hyp_rows[0].keys())
            writer.writeheader()
            writer.writerows(hyp_rows)
    write_markdown(out, runs, gpu_rows, hyp_rows)

    _style()
    plot_fig1_speedup_vs_k(runs, fig_dir)
    plot_fig2_latency_breakdown(runs, fig_dir)
    plot_fig3_microbench(runs, fig_dir)
    plot_fig4_task_temp(runs, fig_dir)
    plot_fig5_phase_and_theory(runs, fig_dir)
    print(f"Report written to {out} ({len(hyp_rows)} hypothesis checks, 5 figures)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help="Completed benchmark directories")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for stats & figures")
    args = parser.parse_args()
    build_report(args.directories, args.output)


if __name__ == "__main__":
    main()
