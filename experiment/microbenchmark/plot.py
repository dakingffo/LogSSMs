"""Plot the Section 5.4 microbenchmarks and write percentile tables."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DEFAULT_OUT = Path("experiment/microbenchmark/results")
SERIES_2 = (
    ("prefill", "Prefill", "#28638c"),
    ("parallel_construction", "ParallelConstructionKernel", "#287d66"),
)
SERIES_3 = (
    ("prefill_pure", "Pure Prefill", "#5b8db8"),
    ("prefill", "Prefill (+ Log)", "#28638c"),
    ("parallel_construction", "ParallelConstructionKernel", "#287d66"),
)


def active_series(results: list[dict]) -> tuple[tuple[str, str, str], ...]:
    if results and all("prefill_pure" in row for row in results):
        return SERIES_3
    return SERIES_2
GPU_BAR_COLOR = "#7062a3"
CPU_BAR_COLOR = "#c46d2d"
CPU_PANEL = {
    "request.match": "Match request",
    "prepare.allocate_and_evict": "Allocate and evict",
    "process.output": "Process output",
}
GPU_PANEL = {
    "decode.total": "Total forward",
    "decode.prepare": "Prepare",
    "decode.graph_replay": "Graph replay",
}


def context_label(length: int) -> str:
    return f"{length // 1024}K" if length % 1024 == 0 else str(length)


def number(value: float | None) -> str:
    if value is None:
        return "—"
    if value and abs(value) < 0.01:
        return f"{value:.2g}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def tabular(headers: list[str], rows: list[list[str]]) -> tuple[str, str]:
    def markdown_row(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    def latex_row(cells: list[str]) -> str:
        escaped = (cell.replace("_", r"\_").replace("µ", r"$\mu$").replace("—", "---") for cell in cells)
        return " & ".join(escaped) + r" \\"

    markdown = "\n".join([markdown_row(headers), markdown_row(["---"] + ["---:"] * (len(headers) - 1)),
                          *(markdown_row(row) for row in rows)])
    latex = "\n".join([
        r"\begin{tabular}{" + "l" + "r" * (len(headers) - 1) + "}",
        r"\hline",
        latex_row(headers),
        r"\hline",
        *(latex_row(row) for row in rows),
        r"\hline",
        r"\end{tabular}",
    ])
    return markdown, latex


def write_tables(out_dir: Path, results: list[dict], overhead: dict | None) -> None:
    series = active_series(results)
    has_pure = any(key == "prefill_pure" for key, _, _ in series)
    columns = ["Context"] + [f"{label} {tail} (ms)" for _, label, _ in series for tail in ("P50", "P99")]
    if has_pure:
        columns.append("Log Writeback P50 Overhead")
    rows = []
    for row in results:
        cells = [context_label(row["context_length"])] + [
            number(row[key][tail]) for key, _, _ in series for tail in ("p50_ms", "p99_ms")
        ]
        if has_pure:
            pure_p50 = row["prefill_pure"]["p50_ms"]
            delta_ms = row["prefill"]["p50_ms"] - pure_p50
            pct = 100.0 * delta_ms / pure_p50 if pure_p50 > 0 else 0.0
            cells.append(f"{delta_ms:+.2f} ms ({pct:+.1f}%)")
        rows.append(cells)
    markdown, latex = tabular(columns, rows)
    if overhead is not None:
        serving_rows = []
        panels = (
            (GPU_PANEL, overhead["forward_gpu_ms"], "ms"),
            (CPU_PANEL, overhead["scheduler_cpu_us"], "µs"),
        )
        for labels, items, unit in panels:
            for key, label in labels.items():
                if key in items:
                    entry = items[key]
                    serving_rows.append([label, unit, str(entry["count"])] +
                                        [number(entry[f"p{tail}"]) for tail in (50, 95, 99)])
        extra_md, extra_tex = tabular(["Stage", "Unit", "Samples", "P50", "P95", "P99"], serving_rows)
        heading = f'Serving run with concurrency {overhead["concurrency"]}'
        reuse = overhead["prefix_reuse"]
        if reuse["verified_reuse"]:
            note = (f'{reuse["observed_reusable_history_hit_fraction"]:.1%} of reusable history tokens hit, '
                    f'including {reuse["cached_generated_prefix_tokens"]:,} parent-generated tokens.')
        else:
            note = "Prefix reuse unverified."
        if overhead.get("mixed_batches") is None:
            note += " Mixed batch count unverified."
        elif overhead["mixed_batches"]:
            note += f' Pure-phase GPU timings exclude {overhead["mixed_batches"]:,} mixed batches recorded by the server.'
        markdown += f"\n\n### {heading}\n\n{note}\n\n" + extra_md
        latex += f"\n\n% {heading}\n% {note}\n" + extra_tex
    for extension, content in (("md", markdown), ("tex", latex)):
        (out_dir / f"microbenchmark_table.{extension}").write_text(content + "\n", encoding="utf-8")


def plot_kernel(axis, results: list[dict]) -> None:
    series = active_series(results)
    width = 0.25 if len(series) == 3 else 0.30
    values = [row[key]["p50_ms"] for row in results for key, _, _ in series]
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("Kernel medians must be finite and positive for the log-scale plot")
    bottom = min(values) / 1.8
    for index, (key, label, color) in enumerate(series):
        offset = index - (len(series) - 1) / 2
        heights = [row[key]["p50_ms"] for row in results]
        bars = axis.bar(
            [i + offset * width for i in range(len(results))],
            [value - bottom for value in heights], width * 0.9, bottom=bottom, color=color,
            label=label,
        )
        axis.bar_label(bars, labels=[number(value) for value in heights], padding=2, fontsize=7 if len(series) == 3 else 8)
    axis.set(yscale="log", ylim=(bottom, max(values) * 2.3), ylabel="P50 latency (ms)", xlabel="Context length")
    axis.set_xticks(range(len(results)), [context_label(row["context_length"]) for row in results])
    axis.legend(ncols=len(series), loc="lower center", bbox_to_anchor=(0.5, 1), borderpad=0, borderaxespad=0.15,
                fontsize=7.5 if len(series) == 3 else None, columnspacing=0.8)


def plot_stage_times(axis, samples: dict, labels: dict, color: str) -> None:
    from matplotlib.transforms import offset_copy

    rows = [(label, samples[key]) for key, label in labels.items() if key in samples]
    if not rows:
        axis.text(0.5, 0.5, "No matching profile samples", ha="center", va="center",
                  transform=axis.transAxes)
        axis.set_xticks([])
        axis.set_yticks([])
        return
    labels, stats = zip(*rows, strict=True)
    positions = range(len(rows))
    median_bar = axis.barh(positions, [row["p50"] for row in stats], color=color, height=0.55)
    p95_marker = axis.scatter([row["p95"] for row in stats], positions, marker="|", color="#242b32")
    p99_marker = axis.scatter([row["p99"] for row in stats], positions, marker="o", s=12, color="#242b32")
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.legend((median_bar, p95_marker, p99_marker), ("P50", "P95", "P99"),
                ncols=3, loc="upper center", bbox_to_anchor=(0.5, 0),
                bbox_transform=offset_copy(axis.transAxes, fig=axis.figure, y=-33, units="points"),
                borderaxespad=0, borderpad=0, columnspacing=1.1, handlelength=1.6, handletextpad=0.4)


def plot_serving(decode_axis, cpu_axis, overhead: dict) -> None:
    title = f'Pure decode GPU (concurrency {overhead["concurrency"]})'
    if not overhead["prefix_reuse"]["verified_reuse"]:
        title += "\nPrefix reuse unverified"
    decode_axis.set(title=title, xlabel="CUDA event time (ms)")
    plot_stage_times(decode_axis, overhead["forward_gpu_ms"], GPU_PANEL, GPU_BAR_COLOR)
    cpu_axis.set(title="CPU scheduler stages", xlabel="Host time (µs)")
    plot_stage_times(cpu_axis, overhead["scheduler_cpu_us"], CPU_PANEL, CPU_BAR_COLOR)


def render(out_dir: Path, kernel: dict, overhead: dict | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = sorted(kernel["results"], key=lambda row: row["context_length"])
    if not results:
        raise ValueError("No kernel measurements")
    out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 9, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "grid.color": "#dce2e8", "grid.linewidth": 0.65, "pdf.fonttype": 42,
    }):
        figure = plt.figure(figsize=(6.4, 2.8 if overhead is None else 3.7), layout="constrained")
        if overhead is None:
            axis = figure.subplots()
        else:
            figure.get_layout_engine().set(h_pad=0.03, hspace=0.02)
            grid = figure.add_gridspec(2, 2, height_ratios=(1.25, 1))
            axis = figure.add_subplot(grid[0, :])
            decode_axis = figure.add_subplot(grid[1, 0])
            cpu_axis = figure.add_subplot(grid[1, 1])
            decode_axis.grid(axis="x")
            cpu_axis.grid(axis="x")
            plot_serving(decode_axis, cpu_axis, overhead)
        axis.grid(axis="y")
        plot_kernel(axis, results)
        for extension in ("pdf", "png"):
            figure.savefig(out_dir / f"microbenchmark.{extension}", dpi=300)
        plt.close(figure)
    write_tables(out_dir, results, overhead)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-json", type=Path, default=DEFAULT_OUT / "kernel_microbench.json")
    parser.add_argument("--overhead-json", type=Path)
    parser.add_argument("--out-dir", default=DEFAULT_OUT, type=Path)
    args = parser.parse_args(argv)
    kernel = json.loads(args.kernel_json.read_text(encoding="utf-8"))
    overhead = json.loads(args.overhead_json.read_text(encoding="utf-8")) if args.overhead_json else None
    render(args.out_dir, kernel, overhead)


if __name__ == "__main__":
    main()
