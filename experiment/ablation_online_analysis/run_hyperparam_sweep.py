"""Run and plot a one-at-a-time sensitivity sweep around the verified Online replay."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from datasets import load_replay_history
from experiment.ablation_online_analysis.run_online_analysis import (
    DEEP_REVISIT_TOKENS,
    DEFAULT_COLOR,
    HERE,
    ONLINE_COLOR,
    ROOT,
    analyze,
    describe_history,
)
from logssms.cache.config import LogStateCacheConfig


DEFAULT_RESULT_DIR = HERE / "results" / "falcon-h1-3b-a800-16sessions-c8-256k-tail-prior-0295-20261211"
FACTORS = {
    "hit_half_life": (r"Hit half-life $\tau$", (128, 256, 512, 1024, 2048, 4096)),
    "min_sampling_len": (r"Sampling window $W$", (2048, 4096, 8192, 16384, 32768)),
    "max_density_exponent": (r"Exponent cap $k_{\max}$", (4, 8, 16, 32)),
    "prior_exposure": (r"Prior exposure $E_0$", (8, 16, 32, 64, 128)),
    "prior_tail_alpha": (r"Tail prior $\alpha_{\mathrm{tail}}$", (0.5, 0.8, 0.944, 0.99)),
}
DEFAULTS = {name: getattr(LogStateCacheConfig, name) for name in FACTORS}


def read_json(path):
    return json.loads(path.read_text())


def replay_point(case_path, case, history, path, settings):
    flags = [arg for name, value in settings.items() for arg in ("--" + name.replace("_", "-"), str(value))]
    cmd = [
        sys.executable, "-m", "experiment.utils.cpu_replay.replay", "--mode", "online",
        "--case", str(case_path), "--history", str(history), "--out", str(path),
        "--tree-concurrency", str(case["tree_concurrency"]),
        "--trace-mode", case["trace_mode"], "--trace-sessions", str(case["tree_count"]),
        "--trace-max-context", str(case["max_seq_len"]),
        "--hit-materialization", "--skip-layout-snapshots", "--record-state-usage",
        "--progress-every", "64", "--heartbeat-seconds", "60",
        *flags,
    ]
    log_path = path.with_suffix(".log")
    with log_path.open("w") as log:
        result = subprocess.run(
            cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"},
        )
    if result.returncode:
        raise RuntimeError(f"Replay failed for {path.stem}; see {log_path}")


def summarize_replay(data, metrics, depths, baseline):
    shallow = deep = 0
    for row in data["requests_detail"]:
        if row["uid"] not in depths:
            continue
        if depths[row["uid"]] < DEEP_REVISIT_TOKENS:
            shallow += row["historical_recompute"]
        else:
            deep += row["historical_recompute"]
    total = metrics["historical_recompute_tokens"]
    if (shallow + deep != total
            or metrics["historical_hit_tokens"] + total != data["totals"]["history_tokens"]):
        raise RuntimeError(f"Inconsistent historical recomputation for {data['mode']}")
    return {
        "historical_recompute_tokens": total,
        "shallow_revisit_tokens": shallow,
        "deep_revisit_tokens": deep,
        "reduction_vs_default_pct": (baseline - total) / baseline * 100,
        "historical_hit_tokens": metrics["historical_hit_tokens"],
        "historical_hit_rate": metrics["historical_hit_rate"],
        "eviction_stats": metrics.get("eviction_stats"),
    }


def plot(summary, result_dir):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    default = summary["anchors"]["default"]["historical_recompute_tokens"] / 1000
    fixed = summary["anchors"]["online_fixed_k"]["historical_recompute_tokens"] / 1000
    anchor = summary["anchors"]["online"]["historical_recompute_tokens"] / 1000
    fixed_color = "#6C5B7B"
    marker_style = dict(marker="D", markersize=5.8, markerfacecolor=ONLINE_COLOR,
                        markeredgecolor="white", markeredgewidth=0.8)

    with plt.rc_context({"pdf.fonttype": 42, "font.size": 9}):
        fig, axes = plt.subplots(1, len(FACTORS), sharey=True, figsize=(11, 2.7))
        fig.subplots_adjust(left=0.079, right=0.988, bottom=0.145, top=0.738, wspace=0.23)
        for ax, (factor, (label, _)) in zip(axes, FACTORS.items(), strict=True):
            points = summary["factors"][factor]
            xs = range(len(points))
            ys = [point["historical_recompute_tokens"] / 1000 for point in points]
            anchor_index = next(i for i, point in enumerate(points) if point["is_anchor"])
            ax.axhline(default, color=DEFAULT_COLOR, linestyle="--", linewidth=0.9, alpha=0.65)
            ax.axhline(fixed, color=fixed_color, linestyle=":", linewidth=1.1, alpha=0.85)
            ax.plot(xs, ys, color=ONLINE_COLOR, linewidth=1.65, marker="o", markersize=3.5)
            ax.plot(anchor_index, anchor, color=ONLINE_COLOR, linestyle="none", zorder=4, **marker_style)
            ax.set_title(label, fontsize=10, pad=7)
            ax.set_xticks(list(xs), [f"{point['value']:g}" for point in points])
            ax.set_xlim(-0.32, len(points) - 0.68)
            ax.tick_params(axis="x", labelsize=7.5, length=2.8, color="#777777")
            ax.tick_params(axis="y", labelsize=8, length=2.8, color="#777777")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dedede", linewidth=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("bottom", "left"):
                ax.spines[side].set_color("#888888")
                ax.spines[side].set_linewidth(0.65)
        all_values = [point["historical_recompute_tokens"] / 1000
                      for points in summary["factors"].values() for point in points] + [default, fixed]
        ymin, ymax = min(all_values), max(all_values)
        padding = max(5, (ymax - ymin) * 0.08)
        axes[0].set_ylim(ymin - padding, ymax + padding)
        axes[0].yaxis.set_major_locator(MaxNLocator(5))
        axes[0].set_ylabel("Historical recomputation\n(k tokens)", fontsize=10, labelpad=7)

        fig.legend(handles=[
            Line2D([], [], color=ONLINE_COLOR, linewidth=1.65, marker="o", markersize=3.5, label="Online"),
            Line2D([], [], color=ONLINE_COLOR, linestyle="none", label=f"Online anchor ({anchor:.1f}k)", **marker_style),
            Line2D([], [], color=DEFAULT_COLOR, linestyle="--", alpha=0.65, label=f"Default ({default:.1f}k)"),
            Line2D([], [], color=fixed_color, linestyle=":", alpha=0.85, label=rf"Online ($k=2$) ({fixed:.1f}k)"),
        ], loc="upper center", bbox_to_anchor=(0.532, 0.998),
            frameon=False, ncols=4, fontsize=10, handlelength=2.1, columnspacing=1.7)
        for suffix in ("pdf", "png"):
            fig.savefig(result_dir / f"appendix_online_hyperparams.{suffix}", dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR,
                        help="Existing online-analysis run with verified anchor JSONs")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--plot-only", action="store_true", help="Read all completed point JSONs without replaying")
    args = parser.parse_args()
    result_dir = args.result_dir.resolve()
    out = result_dir / "hyperparam_sweep"
    case_path = result_dir / "case.json"
    case = read_json(case_path)
    verified = read_json(result_dir / "summary.json")
    if case.get("hit_half_life") != DEFAULTS["hit_half_life"]:
        raise RuntimeError("The saved case must use the default Online hit half-life")
    trace = load_replay_history(
        ROOT / case["history"], session_limit=case["tree_count"], max_context=case["max_seq_len"],
        session_ids=case.get("session_ids"),
    )
    history, digest = trace.path, trace.sha256()
    sessions = list(dict.fromkeys(record["tree_id"] for record in trace.requests))
    records, depths = describe_history(trace.requests)
    del trace
    if (digest != verified["history_sha256"] or sessions != verified["session_ids"]
            or len(sessions) != case["tree_count"] or not depths):
        raise RuntimeError("The replay trace does not match the verified Online workload")

    anchor_data = {mode: read_json(result_dir / f"{mode}.json") for mode in ("default", "online_fixed_k", "online")}
    baseline = anchor_data["default"]["totals"]["historical_recompute_tokens"]
    if baseline <= 0:
        raise RuntimeError("The baseline needs positive historical recomputation")
    anchors = {}
    for mode, data in anchor_data.items():
        metrics, _ = analyze(data, records, case, digest, mode)
        if (metrics["historical_recompute_tokens"] != verified["policies"][mode]["historical_recompute_tokens"]
                or any(data.get(name, value) != value for name, value in DEFAULTS.items())):
            raise RuntimeError(f"{mode} does not match its verified default anchor")
        anchors[mode] = summarize_replay(data, metrics, depths, baseline)

    def point(job):
        factor, value = job
        settings = {**DEFAULTS, factor: value}
        is_anchor = settings == DEFAULTS
        if is_anchor:
            metrics = anchors["online"]
            source = "../online.json"
        else:
            path = out / f"{factor}-{value:g}.json"
            source = path.name
            replay_path = path
            if not replay_path.is_file():
                if args.plot_only:
                    raise FileNotFoundError(path)
                replay_path = path.with_suffix(".partial")
                replay_point(case_path, case, history, replay_path, settings)
            data = read_json(replay_path)
            if (data["hardware"] != case or data.get("enable_exponent_fitting") is not True
                    or any(data.get(name) != setting for name, setting in settings.items())):
                raise RuntimeError(f"Incorrect replay configuration in {path}")
            analysis_case = {**case, "hit_half_life": settings["hit_half_life"]}
            verified_metrics, _ = analyze(data, records, analysis_case, digest, "online")
            metrics = summarize_replay(data, verified_metrics, depths, baseline)
            if replay_path != path:
                replay_path.replace(path)
            print(f"{factor}={value:g}: {metrics['historical_recompute_tokens']:,} historical tokens", flush=True)
        return {"value": value, "is_anchor": is_anchor, "source": source, "settings": settings, **metrics}

    jobs = [(factor, value) for factor, (_, values) in FACTORS.items() for value in values]
    if not args.plot_only:
        out.mkdir(parents=True, exist_ok=True)
    print(f"Verified {len(records)} requests from {len(sessions)} sessions at C={case['tree_concurrency']}. "
          f"{sum(record[2] for record in records.values())} full parent prefixes.", flush=True)
    factors = {factor: [] for factor in FACTORS}
    with ThreadPoolExecutor(max_workers=1 if args.plot_only else args.workers) as pool:
        for (factor, _), metrics in zip(jobs, pool.map(point, jobs), strict=True):
            factors[factor].append(metrics)
    summary = {
        "case": case, "history_sha256": digest, "session_ids": sessions,
        "requests": len(records), "requests_with_history": len(depths),
        "verified_parent_prefixes": sum(record[2] for record in records.values()),
        "history_tokens": sum(record[0] for record in records.values()),
        "backtrack_depth_reference": "deepest_completed_descendant",
        "deep_revisit_threshold_tokens": DEEP_REVISIT_TOKENS,
        "default_settings": DEFAULTS, "anchors": anchors, "factors": factors,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(summary, result_dir)
    print(out / "summary.json")


if __name__ == "__main__":
    main()
