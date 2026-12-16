"""Replay recorded OASST2 multiturn requests to compare LogState granularities."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_HISTORY_DIR = ROOT / "experiment/multiturn/oassat/results/qwen36-27b-a800"
GRANULARITIES = (16, 32, 64)
CONCURRENCIES = (16, 32, 48, 64)


def resolve_history(args, concurrency: int) -> tuple[Path, int]:
    if args.history is not None:
        return args.history.resolve(), int(args.tree_count or concurrency)
    path = (args.history_dir / f"logstate-c{concurrency}/history.json").resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing OASST2 history for concurrency {concurrency}: {path}")
    return path, concurrency


def run_point(args, output, base_case, granularity, concurrency):
    history_path, tree_count = resolve_history(args, concurrency)
    digest = hashlib.sha256(history_path.read_bytes()).hexdigest()
    case = dict(base_case, granularity=granularity, tree_count=tree_count)
    name = f"g{granularity}-c{concurrency}"
    config = output / f"{name}-case.json"
    config.write_text(json.dumps(case, indent=2) + "\n")
    result_path = output / f"{name}.json"
    log_path = output / f"{name}.log"
    with log_path.open("w") as log:
        result = subprocess.run([
            sys.executable, "-m", "experiment.utils.cpu_replay.replay",
            "--case", str(config), "--history", str(history_path),
            "--out", str(result_path), "--mode", "online",
            "--batch-size", str(case["max_running_requests"]),
            "--tree-concurrency", str(concurrency), "--hit-materialization", "--skip-layout-snapshots",
        ], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Replay failed for {name}. See {log_path}")
    return summarize_point(result_path, case, digest, granularity, concurrency)


def summarize_point(result_path, case, digest, granularity, concurrency):
    data = json.loads(result_path.read_text())
    if (data["trace_sha256"] != digest or data["tree_count"] != case["tree_count"]
            or data["peak_tree_concurrency"] != concurrency
            or data["request_hit_rate"] is None
            or data["num_frames"] * data["frame_bytes"] > case["cache_bytes_per_rank"]):
        raise RuntimeError(f"Unexpected replay result for {result_path.stem}: {result_path}")
    print(f"{result_path.stem}: request {data['request_hit_rate']:.2%}, "
          f"history {data['historical_hit_rate']:.2%} "
          f"(frames={data['num_frames']}, ckpt={data['checkpoint_frames']}, mat={data['materialize_log_count']})",
          flush=True)
    return {key: data[key] for key in (
        "granularity", "tree_concurrency", "tree_count", "historical_hit_rate", "request_hit_rate",
        "requests", "num_frames", "frame_bytes", "checkpoint_frames", "materialize_log_count",
        "trace_sha256",
    )}


def plot(points, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
    })

    colors = {16: "#863da0", 32: "#00875f", 64: "#d56500"}
    markers = {16: "o", 32: "s", 64: "^"}
    concurrencies = sorted({point["tree_concurrency"] for point in points})
    granularities = sorted({point["granularity"] for point in points})

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.25), layout="constrained", sharex=True)
    panels = [
        (axes[0], "request_hit_rate", "(a) Request-level prefix hit rate", (0.895, 1.002)),
        (axes[1], "historical_hit_rate", "(b) Historical prefix hit rate", (0.935, 1.002)),
    ]

    for ax, metric, title, ylim in panels:
        for g in granularities:
            series = sorted(
                (p for p in points if p["granularity"] == g),
                key=lambda p: p["tree_concurrency"],
            )
            xs = [p["tree_concurrency"] for p in series]
            ys = [p[metric] for p in series]
            frame_kib = series[0]["frame_bytes"] // 1024
            frame_lbl = f"{frame_kib} KiB" if frame_kib < 1024 else f"{frame_kib // 1024} MiB"
            ax.plot(
                xs, ys,
                color=colors[g], marker=markers[g], markersize=6.0, linewidth=2.0,
                markeredgecolor="white", markeredgewidth=0.7,
                label=f"$g={g}$ ({frame_lbl}/frame)",
                zorder=4,
            )
            for x, y in zip(xs, ys, strict=True):
                offset = 9 if g == 16 else -12
                ax.annotate(
                    f"{y * 100:.2f}%",
                    xy=(x, y), xytext=(0, offset), textcoords="offset points",
                    ha="center", va="center", fontsize=8.2, color=colors[g],
                    fontweight="bold" if g == 16 else "normal",
                )
        ax.set_title(title, pad=8)
        ax.set_xlabel("Concurrency ($C$ trees)")
        ax.set_xticks(concurrencies)
        ax.set_xlim(min(concurrencies) - 6, max(concurrencies) + 7)
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(True, axis="y", linestyle="--", alpha=0.28, zorder=1)
        ax.grid(True, axis="x", linestyle=":", alpha=0.18, zorder=1)

    axes[0].set_ylabel("Prefix hit rate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.11),
        ncol=3, frameon=False, handlelength=2.2, columnspacing=1.6,
    )

    for suffix in ("pdf", "png"):
        fig.savefig(output / f"granularity.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-dir", type=Path, default=DEFAULT_HISTORY_DIR,
                        help="Directory containing per-concurrency logstate-c{C}/history.json runs")
    parser.add_argument("--history", type=Path, default=None,
                        help="Optional single history.json to replay across all concurrencies")
    parser.add_argument("--tree-count", type=int, default=None,
                        help="Expected tree count when --history is supplied (default: case.tree_count)")
    parser.add_argument("--case", type=Path, default=HERE / "data/case.json")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--granularity", nargs="+", type=int, choices=GRANULARITIES, default=GRANULARITIES)
    parser.add_argument("--concurrency", nargs="+", type=int, choices=CONCURRENCIES, default=CONCURRENCIES)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plot-only", action="store_true", help="Regenerate the plot from reports in --out")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.plot_only and args.out is None:
        parser.error("--plot-only requires --out with existing reports")
    output = (args.out or HERE / "results" / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    base_case = json.loads(args.case.read_text())
    if args.history is not None and args.tree_count is None:
        args.tree_count = int(base_case["tree_count"])
    output.mkdir(parents=True, exist_ok=True)
    matrix = [(g, c) for c in sorted(set(args.concurrency)) for g in sorted(set(args.granularity))]
    if args.plot_only:
        points = []
        for g, c in matrix:
            history_path, tree_count = resolve_history(args, c)
            digest = hashlib.sha256(history_path.read_bytes()).hexdigest()
            case = dict(base_case, granularity=g, tree_count=tree_count)
            points.append(summarize_point(output / f"g{g}-c{c}.json", case, digest, g, c))
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            points = list(pool.map(lambda point: run_point(args, output, base_case, *point), matrix))

    (output / "summary.json").write_text(json.dumps(dict(
        case=base_case,
        history_dir=str(args.history_dir) if args.history is None else None,
        history=str(args.history) if args.history is not None else None,
        points=points,
    ), indent=2) + "\n")
    plot(points, output)
    print(output / "granularity.pdf")


if __name__ == "__main__":
    main()
