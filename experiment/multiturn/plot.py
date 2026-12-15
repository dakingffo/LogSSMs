"""Render the OASST2 and ShareGPT multi-turn figures."""
from __future__ import annotations

import json
from argparse import ArgumentParser, Namespace
from pathlib import Path

import matplotlib

from experiment.utils.metrics import (
    _SUMMARY_ENGINE_ORDER,
    _SUMMARY_ENGINE_STYLES,
    _quantile,
    _steady_state_window,
    _window_output_counts,
    print_cache_stats,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


_ROOT = Path(__file__).resolve().parent
_CONCURRENCY_MARKERS = {16: "o", 32: "s", 48: "^", 64: "D"}
_TTFT_SCALES = tuple(step / 20 for step in range(10, 41))


def _load_points(
    parser: ArgumentParser, directories: list[Path], args: Namespace,
    *, sensitivity: bool = False,
) -> tuple[list[int], dict[str, dict[int, dict]]]:
    points: dict[str, dict[int, dict]] = {}
    fingerprints: dict[int, str] = {}
    scales = _TTFT_SCALES if sensitivity else (1.0,)
    ttft_limits = tuple(args.slo_ttft_ms * scale for scale in scales)
    for directory in directories:
        report_path = directory / "report.json"
        history_path = directory / "history.json"
        if not report_path.is_file() or not history_path.is_file():
            parser.error(f"Expected report.json and history.json in {directory}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "complete":
            parser.error(f"Incomplete run: {report_path}")
        stats = report["stats"]
        if stats.get("cache") is None or not stats.get("exact_continuations"):
            parser.error(f"Expected measured cache counts and verified continuations: {report_path}")
        concurrency = int(stats["concurrency"])
        fingerprint = report["manifest_sha256"]
        if fingerprints.setdefault(concurrency, fingerprint) != fingerprint:
            parser.error(f"Different workloads at concurrency {concurrency}: {report_path}")

        reqs = json.loads(history_path.read_text(encoding="utf-8"))["requests"]
        t0, window_end = _steady_state_window(reqs, stats.get("steady_cutoff_quantile", 0.5))
        window_start = t0 + args.cold_start_s
        duration = window_end - window_start
        if duration <= 0:
            parser.error(f"No steady-state measurement window: {history_path}")
        steady_reqs = [
            r for r in reqs
            if r["tics"][0] >= window_start and len(r["tics"]) >= 4
        ]
        steady_ttfts = sorted((r["tics"][1] - r["tics"][0]) * 1000.0 for r in steady_reqs)
        if not steady_ttfts:
            parser.error(f"No TTFT samples after {args.cold_start_s}s: {history_path}")
        tpot_limit_ms = args.slo_tpot_ms if args.slo_tpot_ms and args.slo_tpot_ms > 0 else None
        total_tokens, slo_tokens = _window_output_counts(
            reqs, window_start, window_end, ttft_limits, tpot_limit_ms=tpot_limit_ms,
        )
        goodput = {limit: tokens / duration for limit, tokens in zip(ttft_limits, slo_tokens, strict=True)}

        conts = [r for r in reqs if r["expected_reusable_len"] > 0]
        req_hit_rate = (
            sum(min(r["expected_reusable_len"], r["cached_tokens"]) / r["expected_reusable_len"] for r in conts)
            / len(conts)
        )
        hist_hit_rate = stats["cache"]["admitted_hit_fraction"]

        engine_key = report.get("engine", report["api"]).lower()
        if engine_key == "logstate":
            engine_key = "logssms"
        group = points.setdefault(engine_key, {})
        if concurrency in group:
            parser.error(f"Duplicate {engine_key} run at concurrency {concurrency}: {report_path}")
        group[concurrency] = {
            "stats": stats,
            "ttft_p50": _quantile(steady_ttfts, 0.50),
            "ttft_p90": _quantile(steady_ttfts, 0.90),
            "ttft_p99": _quantile(steady_ttfts, 0.99),
            "request_hit_rate": req_hit_rate,
            "historical_hit_rate": hist_hit_rate,
            "throughput": total_tokens / duration,
            "goodput": goodput,
        }
        print(f"{_SUMMARY_ENGINE_STYLES.get(engine_key, (engine_key,))[0]}, concurrency {concurrency}")
        print_cache_stats(stats)
        slo_desc = (
            f"TTFT <= {args.slo_ttft_ms:g} ms, TPOT <= {args.slo_tpot_ms:g} ms"
            if tpot_limit_ms is not None
            else f"TTFT <= {args.slo_ttft_ms:g} ms"
        )
        print(f"Steady-window throughput {total_tokens / duration:,.1f} tok/s, "
              f"Goodput ({slo_desc}) {goodput[args.slo_ttft_ms]:,.1f} tok/s")

    return sorted(fingerprints), points


def _draw_ttft(ax_ttft, title, counts, points, styles, ymax, *, legend: bool = False):
    engines = [engine for engine in styles if engine in points]
    width = 0.78 / len(engines)
    bar_w = width * 0.86
    for idx, e in enumerate(engines):
        _, color, hatch = styles[e]
        light = tuple(0.38 * ch + 0.62 for ch in to_rgb(color))
        for pos, c in enumerate(counts):
            if c not in points[e]:
                continue
            p50 = points[e][c]["ttft_p50"]
            p90 = points[e][c]["ttft_p90"]
            p99 = points[e][c]["ttft_p99"]
            x = pos + width * (idx - (len(engines) - 1) / 2)
            clipped = p90 > ymax
            p50_draw = min(p50, ymax)
            p90_draw = min(p90, ymax)
            ax_ttft.bar(
                x, p50_draw, width=bar_w, color=color,
                edgecolor="#222222", linewidth=0.55, hatch=hatch, zorder=3,
            )
            if p90_draw > p50_draw:
                ax_ttft.bar(
                    x, p90_draw - p50_draw, bottom=p50_draw, width=bar_w,
                    color=light, edgecolor="#222222", linewidth=0.55, hatch=hatch, zorder=3,
                )
            if clipped:
                for offset in (-ymax * 0.012, ymax * 0.012):
                    by = ymax * 0.90 + offset
                    ax_ttft.plot(
                        [x - bar_w * 0.52, x + bar_w * 0.52], [by - ymax * 0.013, by + ymax * 0.013],
                        color="white", linewidth=2.2, zorder=4,
                    )
                    ax_ttft.plot(
                        [x - bar_w * 0.52, x + bar_w * 0.52], [by - ymax * 0.013, by + ymax * 0.013],
                        color="#222222", linewidth=0.75, zorder=5,
                    )
                ax_ttft.annotate(
                    f"P90: {p90:,.0f}\nP99: {p99:,.0f} ms",
                    xy=(x, ymax),
                    xytext=(x - 0.14, ymax * 0.99),
                    ha="right", va="center",
                    fontsize=7.0, fontweight="bold", color=color,
                    linespacing=1.08,
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 0.85, "shrinkA": 2, "shrinkB": 2},
                    zorder=6,
                )
            else:
                p99_draw = min(p99, ymax)
                ax_ttft.plot(
                    [x, x], [p90_draw, p99_draw],
                    color="#222222", linewidth=0.9, zorder=4,
                )
                ax_ttft.scatter(
                    [x], [p99_draw],
                    color="#222222", edgecolors="white", linewidths=0.4,
                    s=18, marker="o", zorder=5,
                )
                if p99 > ymax:
                    ax_ttft.annotate(
                        f"P99: {p99:,.0f} ms",
                        xy=(x, ymax),
                        xytext=(x - 0.14, ymax * 0.96),
                        ha="right", va="center",
                        fontsize=7.3, fontweight="bold", color=color,
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 0.8, "shrinkA": 2, "shrinkB": 2},
                        zorder=6,
                    )

    if legend:
        ttft_shade_handles = [
            Patch(facecolor="#3a424e", edgecolor="#222222", linewidth=0.55, label="P50"),
            Patch(facecolor="#d1d6de", edgecolor="#222222", linewidth=0.55, label="P50 to P90"),
            Line2D([], [], color="#222222", marker="o", markersize=4.5, linewidth=0.9, label="P99"),
        ]
        ax_ttft.legend(
            handles=ttft_shade_handles, loc="upper left", ncol=3, fontsize=7.3,
            frameon=True, facecolor="white", framealpha=0.9, edgecolor="#cfd5de",
            columnspacing=0.8, handlelength=1.1, handletextpad=0.4,
        )
    ax_ttft.set(
        xlabel="Concurrency",
        ylabel="TTFT (ms)",
        ylim=(0, ymax * 1.14),
    )
    ax_ttft.set_xticks(range(len(counts)), counts)
    ax_ttft.set_title(f"{title} Time to First Token", pad=5)


def _draw_hit(ax_hit, title, counts, points, styles, *, left: bool):
    engines = [engine for engine in styles if engine in points]
    ax_hit.spines["top"].set_visible(True)
    ax_hit.spines["right"].set_visible(True)
    ax_hit.grid(True, axis="both", linestyle="--", linewidth=0.5, alpha=0.75)
    for e in engines:
        _, color, _ = styles[e]
        series = sorted(points[e].items())
        xs = [pt["request_hit_rate"] for _, pt in series]
        ys = [pt["historical_hit_rate"] for _, pt in series]
        ax_hit.plot(xs, ys, "--", color=color, linewidth=1.25, alpha=0.9, zorder=2)
        for c, pt in series:
            ax_hit.scatter(
                pt["request_hit_rate"], pt["historical_hit_rate"],
                color=color, marker=_CONCURRENCY_MARKERS.get(c, "o"),
                s=46, edgecolors="white", linewidths=0.65, zorder=4,
            )

    ax_hit.set_xlabel("Request hit rate")
    ax_hit.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_hit.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_hit.margins(x=0.09, y=0.10)
    if left:
        ax_hit.set_ylabel("Reusable prefix hit rate")
        conc_handles = [
            Line2D([], [], color="#222222", linestyle="None",
                   marker=_CONCURRENCY_MARKERS.get(c, "o"), markersize=5.4, label=str(c))
            for c in counts
        ]
        ax_hit.legend(
            handles=conc_handles, title="Concurrency", title_fontsize=7.8,
            loc="lower right", ncol=2, frameon=True, facecolor="white",
            framealpha=0.92, edgecolor="#cfd5de", fontsize=7.6,
        )
    ax_hit.set_title(f"{title} Prefix Hit Rate", pad=5)

def _draw_throughput(ax_tput, counts, points, styles, args):
    c_tput = args.throughput_concurrency if args.throughput_concurrency in counts else counts[-1]
    tput_engines = [e for e in styles if c_tput in points.get(e, {})]
    tput_vals = [points[e][c_tput]["throughput"] for e in tput_engines]
    gput_vals = [points[e][c_tput]["goodput"][args.slo_ttft_ms] for e in tput_engines]
    tput_colors = [styles[e][1] for e in tput_engines]
    tput_hatches = [styles[e][2] for e in tput_engines]
    tput_labels = [styles[e][0] for e in tput_engines]

    xs_t = range(len(tput_engines))
    tput_bar_w = 0.84
    for x_i, tval, gval, col, hat, e in zip(
        xs_t, tput_vals, gput_vals, tput_colors, tput_hatches, tput_engines, strict=True,
    ):
        light = tuple(0.38 * ch + 0.62 for ch in to_rgb(col))
        ax_tput.bar(
            x_i, gval, width=tput_bar_w, color=col,
            edgecolor="#222222", linewidth=0.55, hatch=hat, zorder=3,
        )
        if tval > gval:
            ax_tput.bar(
                x_i, tval - gval, bottom=gval, width=tput_bar_w, color=light,
                edgecolor="#222222", linewidth=0.55, hatch=hat, zorder=3,
            )
        weight = "bold" if e == "logssms" else "normal"
        ax_tput.text(
            x_i,
            tval + max(tput_vals) * 0.02,
            f"{tval:,.0f}\n({gval:,.0f})",
            ha="center", va="bottom", fontsize=7.2, fontweight=weight, color="#111111",
            linespacing=1.08,
        )
    goodput_label = (
        f"Goodput (≤{args.slo_ttft_ms:g}/{args.slo_tpot_ms:g} ms)"
        if args.slo_tpot_ms and args.slo_tpot_ms > 0
        else f"Goodput (≤{args.slo_ttft_ms:g} ms)"
    )
    tput_shade_handles = [
        Patch(facecolor="#d1d6de", edgecolor="#222222", linewidth=0.55, label="Total"),
        Patch(facecolor="#3a424e", edgecolor="#222222", linewidth=0.55,
              label=goodput_label),
    ]
    ax_tput.legend(
        handles=tput_shade_handles, loc="upper right", ncol=2, fontsize=7.3,
        frameon=True, facecolor="white", framealpha=0.9, edgecolor="#cfd5de",
        columnspacing=0.8, handlelength=1.1,
    )
    ax_tput.set(
        ylabel="Output tok/s",
        ylim=(0, max(tput_vals) * 1.32),
        xlim=(-0.5, len(tput_engines) - 0.5),
    )
    ax_tput.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax_tput.set_xticks(list(xs_t), tput_labels, fontsize=7.0)
    ax_tput.set_title(f"OASST2 Throughput & Goodput (C = {c_tput})", pad=5)


def _draw_slo_sensitivity(ax, counts, points, styles, args):
    concurrency = args.throughput_concurrency if args.throughput_concurrency in counts else counts[-1]
    target = args.slo_ttft_ms
    for engine, (_, color, _) in styles.items():
        if concurrency not in points.get(engine, {}):
            continue
        goodput = points[engine][concurrency]["goodput"]
        ax.step(list(goodput), list(goodput.values()), where="post", color=color, linewidth=1.5)
        ax.scatter(target, goodput[target], color=color, s=16, zorder=3)
    ax.axvline(target, color="#aab3bf", linewidth=0.9, linestyle="--")
    ax.set(
        xlabel="TTFT SLO (ms)",
        ylabel="Goodput (tok/s)",
        ylim=(0, None),
        xlim=(target * _TTFT_SCALES[0], target * _TTFT_SCALES[-1]),
        xticks=[target * scale for scale in (0.5, 1.0, 1.5, 2.0)],
    )
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_title(f"ShareGPT SLO Sensitivity (C = {concurrency})", pad=5)



_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.labelsize": 9.2,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#cfd5de",
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
    "hatch.linewidth": 0.45,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


def _save(figure, out_dir: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        path = out_dir / f"{name}.{ext}"
        figure.savefig(path, dpi=300)
        print(f"Saved: {path}")
    plt.close(figure)


def _draw_appendix(name, counts, points, styles, out_dir: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 2.75), layout="constrained")
    axes[0].set_ylabel("P99 stream ITL (ms)")
    axes[1].set_ylabel("Reusable prefix hit rate")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    for engine, (label, color, _) in styles.items():
        if engine not in points:
            continue
        group = points[engine]
        series = sorted(group)
        values = (
            [group[c]["stats"]["itl_ms"][3] for c in series],
            [group[c]["historical_hit_rate"] for c in series],
        )
        for axis, field in zip(axes, values, strict=True):
            axis.plot(series, field, color=color, marker="o", markersize=4.2,
                      linewidth=1.35, label=label)
    for axis in axes:
        axis.set(xlabel="Concurrency", xticks=counts)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=len(handles))
    _save(figure, out_dir, f"appendix_{name}")


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--oassat-runs", nargs="+", type=Path)
    parser.add_argument("--sharegpt-runs", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path, default=_ROOT / "figures")
    parser.add_argument("--cold-start-s", type=float, default=0.5,
                        help="Exclude requests submitted in this initial period from TTFT and output rates (seconds)")
    parser.add_argument("--ttft-ymax", type=float, default=900.0,
                        help="TTFT plot cap (ms) before annotating the measured value")
    parser.add_argument("--throughput-concurrency", type=int, default=64)
    parser.add_argument("--slo-ttft-ms", type=float, default=250.0)
    parser.add_argument("--slo-tpot-ms", type=float, default=50.0)
    args = parser.parse_args(argv)

    if args.oassat_runs is None and args.sharegpt_runs is None:
        args.oassat_runs = sorted(
            run for run in (_ROOT / "oassat/results/qwen36-27b-a800").glob("*-c[0-9]*")
            if run.is_dir()
        )
        args.sharegpt_runs = sorted(
            run for run in (_ROOT / "sharegpt/results/falcon-h1-34b-pro6000").glob("*-c[0-9]*")
            if run.is_dir()
        )
    datasets = {}
    for name, title, directories in (
        ("oasst2", "OASST2", args.oassat_runs),
        ("sharegpt", "ShareGPT", args.sharegpt_runs),
    ):
        if directories is None:
            continue
        if not directories:
            parser.error(f"No {title} run directories found. Supply the run paths explicitly.")
        counts, points = _load_points(
            parser, directories, args, sensitivity=name == "sharegpt",
        )
        datasets[name] = title, counts, points

    rank = {engine: index for index, engine in enumerate(_SUMMARY_ENGINE_ORDER)}
    engines = sorted(
        {engine for _, _, points in datasets.values() for engine in points},
        key=lambda engine: (rank.get(engine, len(rank)), engine),
    )
    styles = {
        engine: _SUMMARY_ENGINE_STYLES.get(engine, (engine, f"C{i % 10}", ""))
        for i, engine in enumerate(engines)
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(_STYLE):
        if len(datasets) == 2:
            figure = plt.figure(figsize=(15.0, 5.5), layout="constrained")
            handles = [
                Patch(facecolor=color, edgecolor="#222222", linewidth=0.55,
                      hatch=hatch, label=label)
                for label, color, hatch in styles.values()
            ]
            figure.legend(handles=handles, loc="outside upper center",
                          ncol=len(handles), fontsize=9, columnspacing=1.25)
            grid = figure.add_gridspec(2, 4, hspace=0.11, width_ratios=(1, 1, 1.14, 1.09))
            ttft_grid = grid[0, :].subgridspec(1, 2, wspace=0.12)
            for column, (title, counts, points) in enumerate(datasets.values()):
                _draw_ttft(figure.add_subplot(ttft_grid[0, column]), title, counts,
                           points, styles, args.ttft_ymax, legend=column == 0)
            oasst_title, oasst_counts, oasst_points = datasets["oasst2"]
            share_title, share_counts, share_points = datasets["sharegpt"]
            oasst_hit = figure.add_subplot(grid[1, 0])
            share_hit = figure.add_subplot(grid[1, 1], sharex=oasst_hit, sharey=oasst_hit)
            _draw_hit(oasst_hit, oasst_title, oasst_counts, oasst_points, styles, left=True)
            _draw_hit(share_hit, share_title, share_counts, share_points, styles, left=False)
            share_hit.tick_params(axis="y", labelleft=False)
            _draw_throughput(figure.add_subplot(grid[1, 2]), oasst_counts, oasst_points, styles, args)
            _draw_slo_sensitivity(figure.add_subplot(grid[1, 3]), share_counts, share_points, styles, args)
            _save(figure, args.out_dir, "multiturn_summary")
        for name, (_, counts, points) in datasets.items():
            _draw_appendix(name, counts, points, styles, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
