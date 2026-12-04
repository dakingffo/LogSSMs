"""Engine-independent client-observed metrics for AR token-ID streams."""
from __future__ import annotations

import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from experiment.utils.serving_client import summarize_response_cache


def parse_int_list(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def save_json(path: str | Path, data: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _stats(values: list[float], scale: float = 1000.0) -> list[float]:
    if not values:
        return [0.0] * 5
    ordered = sorted(values)
    return [
        scale * sum(values) / len(values),
        *(scale * ordered[min(len(ordered) - 1, int(len(ordered) * p))]
          for p in (0.5, 0.9, 0.99)),
        scale * ordered[-1],
    ]


def summarize(
    tics_all      : list[list[float]],
    input_lengths : list[int],
    output_lengths: list[int],
    *,
    ignore_eos    : bool = True,
) -> dict:
    if not tics_all:
        raise ValueError("Cannot summarize an empty request set")
    # Tics are normalized by the API adapter: start, one per generated token,
    # finish, DONE. The token count comes from actual IDs, not SSE chunk count.
    actual = [len(tics) - 3 for tics in tics_all]
    requested = sum(output_lengths)
    out_tokens = sum(actual)
    start = min(tics[0] for tics in tics_all)
    end = max(tics[-1] for tics in tics_all)
    duration = end - start
    ttft = [
        tics[1] - tics[0] for tics, count in zip(tics_all, actual, strict=True)
        if count > 0
    ]
    e2e = [tics[-1] - tics[0] for tics in tics_all]
    tpot = [
        (tics[-1] - tics[1]) / (count - 1) if count > 1 else 0.0
        for tics, count in zip(tics_all, actual, strict=True)
        if ignore_eos or count > 1
    ]
    output_rate = out_tokens / duration if duration > 0 else 0.0
    return {
        "n": len(tics_all),
        "ignore_eos": ignore_eos,
        "in_tokens": sum(input_lengths),
        "requested_out": requested,
        "early_stops": sum(
            count < length
            for count, length in zip(actual, output_lengths, strict=True)
        ),
        "out_tokens": out_tokens,
        "duration_s": duration,
        "prefill_tok_per_s": sum(input_lengths) / max(ttft) if ttft and max(ttft) > 0 else 0.0,
        "output_tok_per_s": output_rate,
        "decode_tok_per_s": output_rate,
        "req_per_s": len(tics_all) / duration if duration > 0 else 0.0,
        "ttft_ms": _stats(ttft),
        "tpot_ms": _stats(tpot),
        "ttft_requests": len(ttft),
        "tpot_requests": len(tpot),
        "e2e_s": _stats(e2e, scale=1.0),
        "rounds": 0,
        "avg_accept": 0.0,
        "is_mtp": False,
        "chunks_ok": (
            actual == output_lengths if ignore_eos else
            all(0 <= count <= length for count, length in zip(actual, output_lengths, strict=True))
        ),
    }


def _steady_state_throughput(
    records: list[dict], cutoff_quantile: float = 0.5,
) -> tuple[float, float, int]:
    """Compute output throughput over the non-tail window while >= (1 - q) streams remain active."""
    stream_ends: dict[Any, float] = {}
    window_start = min(record["tics"][0] for record in records)
    for record in records:
        key = record.get("tree_id")
        if key is None:
            key = record.get("session_id")
        if key is None:
            key = record["uid"]
        end = record["tics"][-1]
        prev = stream_ends.get(key)
        if prev is None or end > prev:
            stream_ends[key] = end
    ordered_ends = sorted(stream_ends.values())
    if len(ordered_ends) <= 1:
        window_end = ordered_ends[0]
    else:
        idx = min(len(ordered_ends) - 1, max(0, int((len(ordered_ends) - 1) * cutoff_quantile)))
        window_end = ordered_ends[idx]
    duration = window_end - window_start
    steady_tokens = sum(
        1 for record in records for ts in record["tics"][1:-2]
        if window_start <= ts <= window_end
    )
    rate = steady_tokens / duration if duration > 0 else 0.0
    return rate, duration, steady_tokens


def summarize_requests(
    records: list[dict], output_len: int, api: str, *, ignore_eos: bool,
    verified_prefixes: bool = False,
) -> dict:
    """Summarize closed-loop requests using token arrays or replay-verified prefix lengths."""
    by_uid = {record["uid"]: record for record in records}
    cache = summarize_response_cache([{"turns": records}], api)
    continuations = 0
    continued_hits = 0
    generated_hits = 0
    for record in records:
        if verified_prefixes and (not record.get("prefix_exact") or not (
            0 <= record["expected_reusable_len"] <= record["actual_parent_prefix_len"]
            <= record["prompt_len"]
        )):
            raise ValueError(f"{record['uid']}: broken shared token prefix")
        if record["parent"] is None:
            continue
        parent = by_uid[record["parent"]]
        if verified_prefixes:
            shared_len = record["expected_reusable_len"]
            parent_prompt_len = parent["prompt_len"]
            if record["actual_parent_prefix_len"] > parent_prompt_len + parent["output_len"]:
                raise ValueError(f"{record['uid']}: broken shared token prefix")
            if shared_len == 0:
                continue
        else:
            parent_prompt = parent["prompt_token_ids"]
            parent_prompt_len = len(parent_prompt)
            shared = parent_prompt + parent["generated_token_ids"]
            shared_len = len(shared)
            prompt = record["prompt_token_ids"]
            if (
                prompt[:shared_len] != shared
                or shared_len != record["expected_reusable_len"]
                or len(prompt) <= shared_len
            ):
                raise ValueError(f"{record['uid']}: broken shared token prefix")
        continuations += 1
        if cache is not None:
            cached = min(record["cached_tokens"], shared_len)
            continued_hits += cached > 0
            generated_hits += max(0, cached - parent_prompt_len)

    tics_all = [record["tics"] for record in records]
    input_lengths = (
        [record["prompt_len"] for record in records] if verified_prefixes
        else [len(record["prompt_token_ids"]) for record in records]
    )
    output_lengths = (
        [record["output_len"] for record in records] if verified_prefixes
        else [output_len] * len(records)
    )
    stats = summarize(
        tics_all, input_lengths, output_lengths, ignore_eos=ignore_eos,
    )
    if not stats["chunks_ok"]:
        raise ValueError("Unexpected stream token counts")
    del stats["prefill_tok_per_s"]
    if cache is not None:
        total_cached = sum(record["cached_tokens"] for record in records)
        cache.update(
            total_cached_tokens=total_cached,
            overall_hit_fraction=total_cached / stats["in_tokens"],
            continuations_with_hits=continued_hits,
            cached_generated_prefix_tokens=generated_hits,
        )
    intervals = [
        later - earlier for tics in tics_all
        for earlier, later in zip(tics[1:-3], tics[2:-2], strict=True)
    ]
    steady_rate, steady_window_s, steady_out_tokens = _steady_state_throughput(records)
    raw_output_rate = stats["output_tok_per_s"]
    stats.update(
        output_tok_per_s=steady_rate,
        decode_tok_per_s=steady_rate,
        raw_output_tok_per_s=raw_output_rate,
        steady_window_s=steady_window_s,
        steady_out_tokens=steady_out_tokens,
        steady_cutoff_quantile=0.5,
        cache=cache, exact_continuations=continuations,
        single_token_responses=sum(len(tics) == 4 for tics in tics_all),
        empty_responses=sum(len(tics) == 3 for tics in tics_all),
        itl_ms=_stats(intervals), itl_samples=len(intervals),
    )
    token_fields = (
        ("prompt_sha256", "generated_sha256") if verified_prefixes
        else ("prompt_token_ids", "generated_token_ids")
    )
    for label, field in zip(("input", "output"), token_fields, strict=True):
        trace = [(record["uid"], record[field]) for record in records]
        stats[f"{label}_trace_sha256"] = hashlib.sha256(
            json.dumps(trace, separators=(",", ":")).encode()
        ).hexdigest()
    return stats


def print_cache_stats(stats: dict) -> None:
    exact = stats["exact_continuations"]
    cache = stats["cache"]
    if cache is None:
        print(f"Verified token prefixes: {exact}. Admission cache counts unavailable.")
        return
    print(
        f"Verified token prefixes: {exact}. Admission hits on "
        f"{cache['continuations_with_hits']}/{exact} continuations."
    )
    print(
        f"Prefix token hit rate: {cache['overall_hit_fraction']:.2%}. "
        f"Reusable history hit rate: {cache['admitted_hit_fraction']:.2%}. "
        f"Cached tokens from prior generations: {cache['cached_generated_prefix_tokens']}."
    )


def plot_sweep(unit: str, argv: list[str] | None = None) -> int:
    """Render the same figures for either tree or linear-session runs."""
    parser = ArgumentParser(description=f"Plot completed multi-turn {unit.lower()} sweeps")
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="Run directories")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    points: dict[str, dict[int, dict]] = {}
    fingerprints: dict[int, str] = {}
    for directory in args.runs:
        path = directory / "report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["status"] != "complete":
            parser.error(f"Incomplete run: {path}")
        stats = report["stats"]
        if stats["cache"] is None or not stats["exact_continuations"]:
            parser.error(f"Expected measured cache counts and verified continuations: {path}")
        if not stats["ttft_requests"]:
            parser.error(f"No TTFT samples: {path}")
        concurrency = stats["concurrency"]
        fingerprint = report["manifest_sha256"]
        if fingerprints.setdefault(concurrency, fingerprint) != fingerprint:
            parser.error(f"Different workloads at concurrency {concurrency}: {path}")
        engine = report.get("engine", report["api"])
        group = points.setdefault(engine, {})
        if concurrency in group:
            parser.error(f"Duplicate {engine} run at concurrency {concurrency}: {path}")
        group[concurrency] = stats
        print(f"{engine}, concurrency {concurrency}")
        print_cache_stats(stats)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    colors = {
        "logssms": ("LogSSMs", "#2563a6"),
        "logstate": ("LogState", "#2563a6"),
        "marconi": ("MARCONI", "#7062a3"),
        "radix": ("Radix", "#7062a3"),
        "vllm": ("vLLM", "#b45c17"),
        "sglang": ("SGLang", "#237c63"),
        "flashstates": ("FlashStates", "#aa4679"),
    }
    extra_colors = ("#59632a", "#496780", "#a24948", "#70685b")
    markers = ("o", "s", "^", "D", "v", "P", "X")
    engines = sorted(points, key=str.casefold)
    used_colors = set()
    styles = {}
    for index, engine in enumerate(engines):
        label, color = colors.get(engine.lower(), (engine, None))
        if color is None or color in used_colors:
            color = next((candidate for candidate in extra_colors if candidate not in used_colors), f"C{index % 10}")
        used_colors.add(color)
        styles[engine] = label, color, markers[index % len(markers)]

    counts = sorted(fingerprints)
    x_label = f"Concurrency ({unit.lower()})"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def save(figure, name: str) -> None:
        for extension in ("pdf", "png"):
            figure.savefig(args.out_dir / f"{name}.{extension}", dpi=300)
        plt.close(figure)

    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": "#dfe4ec", "grid.linewidth": 0.65, "legend.frameon": False,
        "pdf.fonttype": 42,
    }):
        figure, axis = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
        point_labels = []
        for engine in engines:
            label, color, marker = styles[engine]
            group = sorted(points[engine].items())
            throughput = [stats["output_tok_per_s"] for _, stats in group]
            hit_rate = [100 * stats["cache"]["overall_hit_fraction"] for _, stats in group]
            axis.plot(throughput, hit_rate, color=color, marker=marker, label=label)
            point_labels.extend(
                (x, y, count, color)
                for (count, _), x, y in zip(group, throughput, hit_rate, strict=True)
            )
        axis.margins(x=0.10)
        axis.set(
            xlabel="Output throughput (tok/s)", ylabel="Prefix token hit rate (%)",
            ylim=(0, 105),
        )
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=min(len(engines), 5))
        # Place labels after layout so nearby engine points can use distinct offsets.
        figure.canvas.draw()
        filled = []
        for x, y, count, color in point_labels:
            display_x, display_y = axis.transData.transform((x, y))
            for dx, dy in ((0, 8), (12, 2), (-12, 2), (0, -12), (13, 12), (-13, 12), (0, 22)):
                anchor = display_x + dx * figure.dpi / 72, display_y + dy * figure.dpi / 72
                if all(abs(anchor[0] - px) > 20 or abs(anchor[1] - py) > 12 for px, py in filled):
                    break
            filled.append(anchor)
            axis.annotate(
                str(count), (x, y), xytext=(dx, dy), textcoords="offset points",
                ha="center", va="center", color=color, fontsize=8,
            )
        save(figure, "hit_rate_throughput")

        figure, axis = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
        width = 0.8 / len(engines)
        for index, engine in enumerate(engines):
            _, color, _ = styles[engine]
            light = tuple(0.45 * channel + 0.55 for channel in to_rgb(color))
            for position, count in enumerate(counts):
                if count not in points[engine]:
                    continue
                _, p50, _, p99, _ = points[engine][count]["ttft_ms"]
                x = position + width * (index - (len(engines) - 1) / 2)
                axis.bar(x, p50, width=width * 0.9, color=color)
                axis.bar(x, p99 - p50, bottom=p50, width=width * 0.9, color=light, edgecolor=color, linewidth=0.45)
        handles = [Patch(color=styles[engine][1], label=styles[engine][0]) for engine in engines]
        handles.extend([Patch(color="#303742", label="P50"), Patch(color="#c5cbd3", label="P50 to P99")])
        axis.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=min(len(handles), 4))
        axis.set(xlabel=x_label, ylabel="Time to first token (ms)", ylim=(0, None))
        axis.set_xticks(range(len(counts)), counts)
        save(figure, "ttft_percentiles")

        figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), layout="constrained")
        appendix = (
            ("TPOT (ms)", ("P50", "P99"), "tpot_ms", "tpot_requests"),
            ("Stream ITL (ms)", ("P50", "P99"), "itl_ms", "itl_samples"),
            ("Prefix token hit rate (%)", ("All input", "Reusable history"), "cache", None),
        )
        for axis, (ylabel, legend, field, samples) in zip(axes, appendix, strict=True):
            for engine in engines:
                _, color, marker = styles[engine]
                group = points[engine]
                if samples is None:
                    values = {
                        c: (100 * stats["cache"]["overall_hit_fraction"],
                            100 * stats["cache"]["admitted_hit_fraction"])
                        for c, stats in group.items()
                    }
                else:
                    values = {
                        c: (stats[field][1], stats[field][3])
                        for c, stats in group.items() if stats[samples]
                    }
                for column, linestyle in enumerate(("-", "--")):
                    y = [values[c][column] if c in values else float("nan") for c in counts]
                    axis.plot(counts, y, color=color, marker=marker, linestyle=linestyle, markersize=4)
            axis.set(xlabel=x_label, ylabel=ylabel, ylim=(0, 105 if samples is None else None))
            axis.set_xticks(counts)
            if samples is None:
                axis.yaxis.set_major_formatter(PercentFormatter(decimals=0))
            axis.legend(handles=[
                Line2D([], [], color="#303742", linestyle=linestyle, label=label)
                for linestyle, label in zip(("-", "--"), legend, strict=True)
            ], loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2)
        figure.legend(handles=[
            Line2D([], [], color=styles[engine][1], marker=styles[engine][2], label=styles[engine][0])
            for engine in engines
        ], loc="outside upper center", ncol=min(len(engines), 5))
        save(figure, "appendix")
    return 0


_SUMMARY_ENGINE_ORDER = ("logssms", "logstate", "marconi", "flashstates", "vllm", "sglang")
_SUMMARY_ENGINE_STYLES = {
    "logssms": ("LogSSMs", "#2563a6"),
    "logstate": ("LogSSMs", "#2563a6"),
    "marconi": ("MARCONI", "#7062a3"),
    "flashstates": ("FlashStates", "#aa4679"),
    "vllm": ("vLLM", "#b45c17"),
    "sglang": ("SGLang", "#237c63"),
}
_SUMMARY_CONCURRENCY_MARKERS = {16: "o", 32: "s", 48: "^", 64: "D"}


def _quantile(sorted_vals: list[float], q: float) -> float:
    return sorted_vals[min(len(sorted_vals) - 1, int(len(sorted_vals) * q))]


def plot_multiturn_summary(
    unit: str,
    prefix: str,
    argv: list[str] | None = None,
) -> int:
    """Render a compact 3-panel summary figure for multi-turn tree/session sweeps."""
    parser = ArgumentParser(description=f"Plot 3-panel multi-turn {unit.lower()} summary")
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="Completed run directories")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cold-start-s", type=float, default=0.5,
                        help="Exclude initial burst requests dispatched within this window (seconds)")
    parser.add_argument("--ttft-ymax", type=float, default=480.0,
                        help="Y-axis cap (ms) for TTFT panel; taller bars are annotated")
    parser.add_argument("--throughput-concurrency", type=int, default=64,
                        help="Concurrency shown in the bottom-right throughput bar chart")
    args = parser.parse_args(argv)

    points: dict[str, dict[int, dict]] = {}
    fingerprints: dict[int, str] = {}
    for directory in args.runs:
        report_path = directory / "report.json"
        history_path = directory / "history.json"
        if not report_path.is_file():
            continue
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
        t0 = min(r["tics"][0] for r in reqs)
        steady_ttfts = sorted(
            (r["tics"][1] - r["tics"][0]) * 1000.0
            for r in reqs
            if (r["tics"][0] - t0) >= args.cold_start_s and len(r["tics"]) >= 4
        )
        if not steady_ttfts:
            parser.error(f"No TTFT samples after {args.cold_start_s}s: {history_path}")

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
            "request_hit_rate": req_hit_rate,
            "historical_hit_rate": hist_hit_rate,
            "throughput": stats["output_tok_per_s"],
        }
        print(f"{_SUMMARY_ENGINE_STYLES.get(engine_key, (engine_key,))[0]}, concurrency {concurrency}")
        print_cache_stats(stats)

    counts = sorted(fingerprints)
    rank = {name: i for i, name in enumerate(_SUMMARY_ENGINE_ORDER)}
    engines = sorted(points, key=lambda k: (rank.get(k, len(_SUMMARY_ENGINE_ORDER)), k))
    styles = {
        e: _SUMMARY_ENGINE_STYLES.get(e, (e, f"C{i % 10}"))
        for i, e in enumerate(engines)
    }

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter

    args.out_dir.mkdir(parents=True, exist_ok=True)

    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#dfe4ec",
        "grid.linewidth": 0.65,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }):
        fig = plt.figure(figsize=(8.0, 5.0), layout="constrained")
        gs = GridSpec(2, 2, figure=fig, height_ratios=[1.02, 1.0], width_ratios=[1.06, 1.06], hspace=0.14, wspace=0.08)

        ax_ttft = fig.add_subplot(gs[0, :])
        ax_hit = fig.add_subplot(gs[1, 0])
        ax_tput = fig.add_subplot(gs[1, 1])

        engine_handles = [Patch(color=styles[e][1], label=styles[e][0]) for e in engines]
        fig.legend(
            handles=engine_handles,
            loc="outside upper center",
            ncol=len(engines),
            fontsize=9.2,
            columnspacing=1.2,
            handlelength=1.3,
        )

        # (a) Top: TTFT (P50 & P90, excluding cold start)
        width = 0.80 / len(engines)
        ymax = args.ttft_ymax
        for idx, e in enumerate(engines):
            _, color = styles[e]
            light = tuple(0.45 * ch + 0.55 for ch in to_rgb(color))
            for pos, c in enumerate(counts):
                if c not in points[e]:
                    continue
                p50 = points[e][c]["ttft_p50"]
                p90 = points[e][c]["ttft_p90"]
                x = pos + width * (idx - (len(engines) - 1) / 2)
                bar_w = width * 0.88
                clipped = p90 > ymax
                p50_draw = min(p50, ymax)
                p90_draw = min(p90, ymax)
                ax_ttft.bar(x, p50_draw, width=bar_w, color=color, zorder=3)
                if p90_draw > p50_draw:
                    ax_ttft.bar(
                        x, p90_draw - p50_draw, bottom=p50_draw, width=bar_w,
                        color=light, edgecolor=color, linewidth=0.55, zorder=3,
                    )
                if clipped:
                    by = ymax * 0.91
                    ax_ttft.plot(
                        [x - bar_w * 0.48, x + bar_w * 0.48], [by - 7, by + 7],
                        color="white", linewidth=2.2, zorder=4,
                    )
                    ax_ttft.plot(
                        [x - bar_w * 0.48, x + bar_w * 0.48], [by - 7, by + 7],
                        color=color, linewidth=0.8, zorder=5,
                    )
                    ax_ttft.annotate(
                        f"{p90:,.0f} ms",
                        xy=(x, ymax),
                        xytext=(x - 0.16, ymax * 0.955),
                        ha="right", va="center",
                        fontsize=8.0, fontweight="bold", color=color,
                        arrowprops={"arrowstyle": "->", "color": color, "lw": 0.85, "shrinkA": 2, "shrinkB": 2},
                        zorder=6,
                    )

        ttft_shade_handles = [
            Patch(color="#303742", label="P50"),
            Patch(facecolor="#c5cbd3", edgecolor="#303742", linewidth=0.55, label="P50 to P90"),
        ]
        ax_ttft.legend(handles=ttft_shade_handles, loc="upper left", ncol=2, fontsize=8.5)
        ax_ttft.set(
            xlabel=f"Concurrency ({unit.lower()})",
            ylabel="TTFT (ms)",
            ylim=(0, ymax * 1.06),
        )
        ax_ttft.set_xticks(range(len(counts)), counts)
        ax_ttft.set_title("(a) TTFT (P50 & P90)", pad=5)

        # (b) Bottom-left: Granularity-style Prefix Hit Rate across Engines
        ax_hit.grid(True, axis="both", alpha=0.45)
        for e in engines:
            _, color = styles[e]
            series = sorted(points[e].items())
            xs = [pt["request_hit_rate"] for _, pt in series]
            ys = [pt["historical_hit_rate"] for _, pt in series]
            ax_hit.plot(xs, ys, "--", color=color, linewidth=1.2, alpha=0.85, zorder=2)
            for c, pt in series:
                ax_hit.scatter(
                    pt["request_hit_rate"], pt["historical_hit_rate"],
                    color=color, marker=_SUMMARY_CONCURRENCY_MARKERS.get(c, "o"),
                    s=46, edgecolors="white", linewidths=0.55, zorder=4,
                )

        ax_hit.set(
            xlabel="Request-level prefix hit rate",
            ylabel="Historical prefix hit rate",
        )
        ax_hit.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax_hit.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax_hit.margins(x=0.09, y=0.10)
        conc_handles = [
            Line2D([], [], color="#465162", linestyle="None",
                   marker=_SUMMARY_CONCURRENCY_MARKERS.get(c, "o"), markersize=5.8, label=str(c))
            for c in counts
        ]
        ax_hit.legend(
            handles=conc_handles, title="Concurrency", title_fontsize=8.2,
            loc="lower right", ncol=2, frameon=True, facecolor="white",
            framealpha=0.88, edgecolor="#dfe4ec", fontsize=8.0,
        )
        ax_hit.set_title("(b) Prefix Hit Rate across Concurrencies", pad=5)

        # (c) Bottom-right: Output Throughput at peak concurrency
        c_tput = args.throughput_concurrency
        if c_tput not in counts:
            c_tput = counts[-1]
        tput_engines = [e for e in engines if c_tput in points[e]]
        tput_vals = [points[e][c_tput]["throughput"] for e in tput_engines]
        tput_colors = [styles[e][1] for e in tput_engines]
        tput_labels = [styles[e][0] for e in tput_engines]

        xs_t = range(len(tput_engines))
        bars = ax_tput.bar(xs_t, tput_vals, width=0.58, color=tput_colors, zorder=3)
        for bar, val, e in zip(bars, tput_vals, tput_engines, strict=True):
            weight = "bold" if e == "logssms" else "normal"
            ax_tput.text(
                bar.get_x() + bar.get_width() / 2,
                val + max(tput_vals) * 0.018,
                f"{val:,.0f}",
                ha="center", va="bottom", fontsize=8.0, fontweight=weight, color="#1f2937",
            )
        ax_tput.set(
            ylabel="Output throughput (tok/s)",
            ylim=(0, max(tput_vals) * 1.16),
        )
        ax_tput.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax_tput.set_xticks(list(xs_t), tput_labels, fontsize=7.8)
        ax_tput.set_title(f"(c) Output Throughput (C = {c_tput})", pad=5)

        for ext in ("pdf", "png"):
            out_path = args.out_dir / f"{prefix}.{ext}"
            fig.savefig(out_path, dpi=300)
            print(f"Saved: {out_path}")
        plt.close(fig)

    return 0
