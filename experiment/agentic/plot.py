"""Plot the Claude Code and FreeInference serving experiments."""
from __future__ import annotations

import json
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

import matplotlib

from experiment.utils.metrics import (
    _AGENTIC_HIT_WINDOW,
    _SUMMARY_ENGINE_ORDER,
    _SUMMARY_ENGINE_STYLES,
    _agentic_goodput,
    _agentic_hit_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter


_ROOT = Path(__file__).resolve().parent
_TTFT_MARKERS = (("P50", "o"), ("P90", "s"), ("P99", "^"))
_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 7,
    "axes.titlesize": 8,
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


def _load_runs(parser, name, directories, ttft_slo_ms, tpot_slo_ms):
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
        group[concurrency] = {
            "hit_curve": _agentic_hit_curve(records),
            "ttft_ms": stats["ttft_ms"][1:4],
            "throughput": stats["req_per_s"],
            "goodput": _agentic_goodput(records, stats["duration_s"], ttft_slo_ms, tpot_slo_ms),
        }

    counts = sorted(fingerprints)
    if len(counts) != 2 or any(set(group) != set(counts) for group in points.values()):
        parser.error(f"Each {name} engine needs runs at the same two concurrency points")
    for group in points.values():
        if not any(isfinite(rate) for rate in group[counts[-1]]["hit_curve"]):
            parser.error(f"Each high-concurrency {name} run needs a {_AGENTIC_HIT_WINDOW}-request reuse window")
    return counts, points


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
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))


def _draw_ttft(axis, name, counts, points, styles):
    engines = [engine for engine in styles if engine in points]
    width = 0.74 / len(engines)
    for index, engine in enumerate(engines):
        color = styles[engine][1]
        for position, concurrency in enumerate(counts):
            x = position + (index - (len(engines) - 1) / 2) * width
            latencies = points[engine][concurrency]["ttft_ms"]
            axis.vlines(x, latencies[0], latencies[-1], color=color, linewidth=0.85)
            for latency, (_, marker) in zip(latencies, _TTFT_MARKERS, strict=True):
                axis.plot(x, latency, marker=marker, color=color, markersize=3, linestyle="none")
    latencies = [value for group in points.values() for point in group.values() for value in point["ttft_ms"]]
    if 0 < min(latencies) < max(latencies) / 10:
        axis.set_yscale("log")
    axis.set(title=name, xlabel="Concurrency", ylabel="TTFT (ms)")
    axis.set_xticks(range(len(counts)), counts)


def _draw_rates(axis, name, counts, points, styles):
    engines = [engine for engine in styles if engine in points]
    width = 0.78 / len(engines)
    for index, engine in enumerate(engines):
        color = styles[engine][1]
        for position, concurrency in enumerate(counts):
            x = position + (index - (len(engines) - 1) / 2) * width
            point = points[engine][concurrency]
            total = point["throughput"]
            axis.bar(x, total, width=width * 0.88, color=color, alpha=0.24)
            axis.bar(x, point["goodput"], width=width * 0.88, color=color)
            axis.annotate(f"{total:.2f}", (x, total), xytext=(0, 3),
                          textcoords="offset points", ha="center", fontsize=7)
    axis.set(title=name, xlabel="Concurrency", ylabel="Requests/s")
    axis.set_xticks(range(len(counts)), counts)
    axis.margins(y=0.18)


def _save(figure, out_dir: Path, name: str) -> None:
    for suffix in ("pdf", "png"):
        output = out_dir / f"{name}.{suffix}"
        figure.savefig(output, dpi=300)
        print(f"Saved: {output}")
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cctraces-runs", nargs="+", type=Path, help="Completed Claude Code runs")
    parser.add_argument("--freeinference-runs", nargs="+", type=Path, help="Completed FreeInference runs")
    parser.add_argument("--out-dir", type=Path, default=_ROOT / "figures")
    parser.add_argument("--slo-ttft-ms", type=float, default=250.0)
    parser.add_argument("--slo-tpot-ms", type=float, default=40.0)
    args = parser.parse_args(argv)
    if not all(isfinite(value) and value > 0 for value in (args.slo_ttft_ms, args.slo_tpot_ms)):
        parser.error("SLO thresholds must be positive and finite")

    datasets = []
    for name, dataset, directories in (
        ("Claude Code", "cctraces", args.cctraces_runs),
        ("FreeInference", "freeinference", args.freeinference_runs),
    ):
        if directories is None:
            directories = sorted(path.parent for path in (_ROOT / dataset / "results").glob("*/report.json"))
        counts, points = _load_runs(parser, name, directories, args.slo_ttft_ms, args.slo_tpot_ms)
        datasets.append((name, counts, points))

    rank = {engine: index for index, engine in enumerate(_SUMMARY_ENGINE_ORDER)}
    engines = sorted(
        {engine for _, _, points in datasets for engine in points},
        key=lambda engine: (rank.get(engine, len(rank)), engine),
    )
    styles = {
        engine: _SUMMARY_ENGINE_STYLES.get(engine, (engine, f"C{index % 10}", ""))
        for index, engine in enumerate(engines)
    }
    engine_handles = [Line2D([], [], color=color, label=label) for label, color, _ in styles.values()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(_STYLE):
        figure = plt.figure(figsize=(3.4, 4.8), layout="constrained")
        grid = figure.add_gridspec(3, 2, height_ratios=(1, 1, 1.15))
        figure.legend(handles=engine_handles, loc="outside upper center", ncol=3)
        for index, (name, counts, points) in enumerate(datasets):
            _draw_hits(figure.add_subplot(grid[index, :]), name, counts[-1], points, styles)
            _draw_ttft(figure.add_subplot(grid[2, index]), name, counts, points, styles)
        figure.legend(handles=[
            Line2D([], [], color="#333333", marker=marker, linestyle="none", label=label, markersize=3.5)
            for label, marker in _TTFT_MARKERS
        ], loc="outside lower center", ncol=3)
        _save(figure, args.out_dir, "agentic_summary")

        figure, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), layout="constrained")
        figure.legend(handles=engine_handles, loc="outside upper center", ncol=len(engines))
        for axis, (name, counts, points) in zip(axes, datasets, strict=True):
            _draw_rates(axis, name, counts, points, styles)
        figure.legend(handles=[
            Patch(facecolor="#555555", alpha=0.24, label="Total throughput"),
            Patch(facecolor="#555555", label="Goodput"),
        ], loc="outside lower center", ncol=2,
            title=f"SLO · TTFT ≤ {args.slo_ttft_ms:g} ms, TPOT ≤ {args.slo_tpot_ms:g} ms")
        _save(figure, args.out_dir, "appendix_throughput")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
