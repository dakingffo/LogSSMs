"""Plot the Section 5.4 microbenchmarks and write percentile tables."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DEFAULT_OUT = Path("experiment/microbenchmark/results")
SERIES = (
    ("prefill", "Prefill", "#28638c"),
    ("decode", "Decode", "#c96627"),
    ("parallel_construction", "ParallelConstructionKernel", "#287d66"),
)
CPU_PANEL = {
    "request.match_req": "Match",
    "request.init_with_handle": "Init with handle",
    "prepare.allocate": "Allocate",
    "prepare.cache_prepare": "Cache prepare",
    "process.ar_process": "AR process",
    "process.release": "Release",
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
    columns = ["Context"] + [f"{label} {tail} (ms)" for _, label, _ in SERIES for tail in ("P50", "P99")]
    rows = [
        [context_label(row["context_length"])] +
        [number(row[key][tail]) for key, _, _ in SERIES for tail in ("p50_ms", "p99_ms")]
        for row in results
    ]
    markdown, latex = tabular(columns, rows)
    if overhead is not None:
        serving_rows = []
        for items, unit in ((overhead["decode"], "ms"), (overhead["scheduler_cpu_us"], "µs")):
            for key, entry in items.items():
                label = {"tpot_ms": "TPOT", "itl_ms": "ITL"}.get(key, key)
                serving_rows.append([label, unit, str(entry["count"])] +
                                    [number(entry[f"p{tail}"]) for tail in (50, 95, 99)])
        serving_rows.extend(
            [stage, "µs", "0", "—", "—", "—"] for stage in overhead["unavailable_scheduler_stages"]
        )
        extra_md, extra_tex = tabular(["Stage", "Unit", "Samples", "P50", "P95", "P99"], serving_rows)
        heading = f'Serving run with concurrency {overhead["concurrency"]}'
        reuse = overhead["prefix_reuse"]
        if reuse["verified_reuse"]:
            note = (f'{reuse["observed_reusable_history_hit_fraction"]:.1%} of reusable history tokens hit, '
                    f'including {reuse["cached_generated_prefix_tokens"]:,} parent-generated tokens.')
        else:
            note = "Prefix reuse unverified."
        markdown += f"\n\n### {heading}\n\n{note}\n\n" + extra_md
        latex += f"\n\n% {heading}\n% {note}\n" + extra_tex
    for extension, content in (("md", markdown), ("tex", latex)):
        (out_dir / f"microbenchmark_table.{extension}").write_text(content + "\n", encoding="utf-8")


def plot_kernel(axis, results: list[dict], decode_bs: int) -> None:
    width = 0.25
    values = [row[key]["p50_ms"] for row in results for key, _, _ in SERIES]
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("Kernel medians must be finite and positive for the log-scale plot")
    bottom = min(values) / 1.8
    for offset, (key, label, color) in enumerate(SERIES, start=-1):
        heights = [row[key]["p50_ms"] for row in results]
        bars = axis.bar(
            [i + offset * width for i in range(len(results))],
            [value - bottom for value in heights], width * 0.9, bottom=bottom, color=color,
            label=f"{label} (BS {decode_bs})" if key == "decode" else label,
        )
        axis.bar_label(bars, labels=[number(value) for value in heights], padding=3, fontsize=8)
    axis.set(yscale="log", ylim=(bottom, max(values) * 2.1), ylabel="P50 latency (ms)", xlabel="Context length")
    axis.set_xticks(range(len(results)), [context_label(row["context_length"]) for row in results])
    axis.legend(ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1))


def plot_serving(decode_axis, cpu_axis, overhead: dict) -> None:
    decode_axis.set_title(f'Serving Decode (concurrency {overhead["concurrency"]})')
    decode_axis.set_ylabel("Latency (ms)")
    decode_axis.set_xticks((0, 1), ("TPOT", "ITL"))
    if not overhead["prefix_reuse"]["verified_reuse"]:
        decode_axis.set_title(decode_axis.get_title() + "\nPrefix reuse unverified")
    for offset, (tail, color) in enumerate(((50, "#b3d1e3"), (95, "#5d98bd"), (99, "#28638c")), start=-1):
        for position, key in enumerate(("tpot_ms", "itl_ms")):
            value = overhead["decode"][key][f"p{tail}"]
            if value is not None:
                decode_axis.bar(position + offset * 0.24, value, 0.21, color=color,
                                label=f"P{tail}" if position == 0 else None)
    if overhead["decode"]["tpot_ms"]["count"]:
        decode_axis.legend(ncols=3, loc="upper left")
        decode_axis.margins(y=0.30)

    cpu_axis.set(title="CPU scheduler stages", xlabel="Host time (µs)")
    samples = overhead["scheduler_cpu_us"]
    rows = [(label, samples[key]) for key, label in CPU_PANEL.items() if key in samples]
    if not rows:
        cpu_axis.text(0.5, 0.5, "No matching scheduler samples", ha="center", va="center",
                      transform=cpu_axis.transAxes)
        cpu_axis.set_xticks([])
        cpu_axis.set_yticks([])
        return
    labels, stats = zip(*rows, strict=True)
    positions = range(len(rows))
    median_bar = cpu_axis.barh(positions, [row["p50"] for row in stats], color="#287d66", height=0.55)
    p95_marker = cpu_axis.scatter([row["p95"] for row in stats], positions, marker="|", color="#242b32")
    p99_marker = cpu_axis.scatter([row["p99"] for row in stats], positions, marker="o", s=12, color="#242b32")
    cpu_axis.set_yticks(positions, labels)
    cpu_axis.invert_yaxis()
    cpu_axis.legend((median_bar, p95_marker, p99_marker), ("P50", "P95", "P99"),
                    ncols=3, loc="lower center", bbox_to_anchor=(0.5, -0.45))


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
        figure = plt.figure(figsize=(6.4, 2.8 if overhead is None else 5.4), layout="constrained")
        if overhead is None:
            axis = figure.subplots()
        else:
            grid = figure.add_gridspec(2, 2, height_ratios=(1.1, 1))
            axis = figure.add_subplot(grid[0, :])
            decode_axis = figure.add_subplot(grid[1, 0])
            cpu_axis = figure.add_subplot(grid[1, 1])
            decode_axis.grid(axis="y")
            cpu_axis.grid(axis="x")
            plot_serving(decode_axis, cpu_axis, overhead)
        axis.grid(axis="y")
        plot_kernel(axis, results, kernel["decode_bs"])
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
