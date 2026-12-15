"""Plot the Claude Code and FreeInference serving experiments."""
from __future__ import annotations

import json
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from math import isfinite
from pathlib import Path

import matplotlib

from experiment.utils.metrics import (
    _AGENTIC_HIT_WINDOW,
    _SUMMARY_ENGINE_ORDER,
    _SUMMARY_ENGINE_STYLES,
    _agentic_hit_curve,
    _request_tpot_ms,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator, PercentFormatter


_ROOT = Path(__file__).resolve().parent
_TTFT_SLO_TICKS = (0.1, 0.25, 1, 5)
_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.titlesize": "medium",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#dfe4ec",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


def _load_runs(parser, name, directories, *, slo_tpot_ms: float | None = 50.0):
    if not directories:
        parser.error(f"No completed runs found for {name}. Supply its run directories.")
    points, fingerprints = {}, {}
    for directory in directories:
        report_path = directory / "report.json"
        history_path = directory / "history.json"
        if not report_path.is_file() or not history_path.is_file():
            parser.error(f"Expected report.json and history.json in {directory}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["status"] != "complete":
            parser.error(f"Incomplete run: {report_path}")
        stats = report["stats"]
        records = json.loads(history_path.read_text(encoding="utf-8"))["requests"]
        if (stats["cache"] is None or not stats["exact_continuations"] or not stats["ttft_requests"]
                or not 0 < stats["duration_s"] < float("inf") or stats["n"] != len(records)):
            parser.error(f"Expected cache counts, verified continuations, and complete timings: {report_path}")
        concurrency = stats["concurrency"]
        fingerprint = report["manifest_sha256"]
        if fingerprints.setdefault(concurrency, fingerprint) != fingerprint:
            parser.error(f"Different {name} workloads at concurrency {concurrency}: {report_path}")
        engine = report.get("engine", report["api"]).lower()
        if engine == "logstate":
            engine = "logssms"
        group = points.setdefault(engine, {})
        if concurrency in group:
            parser.error(f"Duplicate {name} {engine} run at concurrency {concurrency}: {report_path}")
        start = min(record["dispatched_at"] for record in records) + 0.5
        measured = [record for record in records if record["dispatched_at"] >= start]
        ttft = sorted(
            record["tics"][1] - record["tics"][0]
            for record in measured
            if len(record["tics"]) > 3
            and (slo_tpot_ms is None or _request_tpot_ms(record["tics"]) <= slo_tpot_ms)
        )
        duration = max((record["tics"][-1] for record in measured), default=start) - start
        if not ttft or not 0 < duration < float("inf"):
            parser.error(f"No TTFT samples at least 0.5 seconds after first submission: {history_path}")
        gp250 = bisect_right(ttft, 0.25) / duration
        gp1000 = bisect_right(ttft, 1.0) / duration
        print(f"{name} {engine} C={concurrency}: Goodput@0.25s={gp250:.4f} req/s, Goodput@1.0s={gp1000:.4f} req/s")
        group[concurrency] = {
            "hit_curve": _agentic_hit_curve(records),
            "ttft_seconds": ttft,
            "ttft_window_s": duration,
        }

    counts = sorted(fingerprints)
    if any(counts[-1] not in group for group in points.values()):
        parser.error(f"Each {name} engine needs a run at concurrency {counts[-1]}")
    for group in points.values():
        if not any(isfinite(rate) for rate in group[counts[-1]]["hit_curve"]):
            parser.error(f"Each high-concurrency {name} run needs a {_AGENTIC_HIT_WINDOW}-request reuse window")
    return counts[-1], points


def _draw_hits(axis, name, concurrency, points, styles):
    curves = {engine: group[concurrency]["hit_curve"] for engine, group in points.items()}
    for engine, (_, color, _) in styles.items():
        if engine in curves:
            curve = curves[engine]
            axis.plot(range(_AGENTIC_HIT_WINDOW, _AGENTIC_HIT_WINDOW + len(curve)),
                      curve, color=color, linewidth=1.25)
    last = max(map(len, curves.values())) + _AGENTIC_HIT_WINDOW - 1
    lowest = min(rate for curve in curves.values() for rate in curve if isfinite(rate))
    axis.set(title=f"{name} (C = {concurrency})", xlabel="Submitted requests",
             ylabel="Request hit rate", xlim=(0, last),
             ylim=(min(0.99, max(0, lowest - 0.005)), 1.003))
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=(1, 2, 2.5, 5, 10)))
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))


def _draw_ttft_sensitivity(axis, name, concurrency, points, styles, *, sampled_concurrency=None):
    low, high = _TTFT_SLO_TICKS[0], _TTFT_SLO_TICKS[-1]
    marker_style = dict(linestyle="none", marker="o", markersize=2.2, markeredgewidth=0.6)
    has_samples = False
    for engine, group in points.items():
        _, color, _ = styles[engine]
        point = group[concurrency]
        latencies = point["ttft_seconds"]
        duration = point["ttft_window_s"]
        first = bisect_right(latencies, low)
        last = bisect_left(latencies, high)
        thresholds = [low, *latencies[first:last], high]
        counts = [*range(first, last + 1), bisect_right(latencies, high)]
        axis.step(thresholds, [value / duration for value in counts], where="post", color=color, linewidth=1.25)

        if sampled_concurrency != concurrency and sampled_concurrency in group:
            sample = group[sampled_concurrency]
            goodput = [bisect_right(sample["ttft_seconds"], slo) / sample["ttft_window_s"]
                       for slo in _TTFT_SLO_TICKS]
            axis.plot(_TTFT_SLO_TICKS, goodput, color=color, clip_on=False, zorder=4, **marker_style)
            has_samples = True

    if has_samples:
        axis.legend(handles=[Line2D([], [], color="#333333", label=f"C = {sampled_concurrency}", **marker_style),
                             Line2D([], [], color="#333333", linewidth=1.25, label=f"C = {concurrency}")],
                    loc="lower right", ncol=1, handlelength=1.5, handletextpad=0.5,
                    borderaxespad=0.3, labelspacing=0.35, frameon=True,
                    facecolor="white", edgecolor="none", framealpha=0.95)
    axis.set(title=name, xlabel="TTFT SLO (s)", ylabel="Goodput (req/s)",
             xscale="log", xlim=(low, high), ylim=(0, None))
    axis.set_xticks(_TTFT_SLO_TICKS, [f"{value:g}" for value in _TTFT_SLO_TICKS])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4))


def _save(figure, out_dir: Path, name: str) -> None:
    for suffix in ("pdf", "png"):
        output = out_dir / f"{name}.{suffix}"
        figure.savefig(output, dpi=300)
        print(f"Saved: {output}")
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cctraces", "freeinference"), help="Plot one dataset")
    parser.add_argument("--cctraces-runs", nargs="+", type=Path, help="Completed Claude Code runs")
    parser.add_argument("--freeinference-runs", nargs="+", type=Path, help="Completed FreeInference runs")
    parser.add_argument("--out-dir", type=Path, default=_ROOT / "figures")
    parser.add_argument("--slo-tpot-ms", type=float, default=50.0)
    args = parser.parse_args(argv)
    slo_tpot_ms = args.slo_tpot_ms if args.slo_tpot_ms and args.slo_tpot_ms > 0 else None

    datasets = []
    for name, dataset, directories, sampled_concurrency in (
        ("Claude Code", "cctraces", args.cctraces_runs, 4),
        ("FreeInference", "freeinference", args.freeinference_runs, 8),
    ):
        if args.dataset is not None and dataset != args.dataset:
            continue
        if directories is None:
            directories = sorted(path.parent for path in (_ROOT / dataset / "results").glob("*/report.json"))
        concurrency, points = _load_runs(parser, name, directories, slo_tpot_ms=slo_tpot_ms)
        datasets.append((name, concurrency, points, sampled_concurrency))

    rank = {engine: index for index, engine in enumerate(_SUMMARY_ENGINE_ORDER)}
    engines = sorted(
        {engine for _, _, points, _ in datasets for engine in points},
        key=lambda engine: (rank.get(engine, len(rank)), engine),
    )
    styles = {
        engine: _SUMMARY_ENGINE_STYLES.get(engine, (engine, f"C{index % 10}", ""))
        for index, engine in enumerate(engines)
    }
    engine_handles = [Line2D([], [], color=color, label=label) for label, color, _ in styles.values()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    count = len(datasets)
    summary_name = f"{args.dataset}_summary" if args.dataset else "agentic_summary"
    with plt.rc_context(_STYLE):
        figure = plt.figure(figsize=(3.4, 3.5 if count == 1 else 4.8), layout="constrained")
        grid = figure.add_gridspec(count + 1, count, height_ratios=[1] * count + [1.15])
        figure.legend(handles=engine_handles, loc="outside upper center", ncol=len(engine_handles),
                      fontsize=6, handlelength=1.3, handletextpad=0.4, columnspacing=0.8)
        for index, (name, concurrency, points, sampled_concurrency) in enumerate(datasets):
            _draw_hits(figure.add_subplot(grid[index, :]), name, concurrency, points, styles)
            _draw_ttft_sensitivity(figure.add_subplot(grid[-1, index]), name if count > 1 else "",
                                   concurrency, points, styles, sampled_concurrency=sampled_concurrency)
        _save(figure, args.out_dir, summary_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
