import argparse
import hashlib
import json
import mmap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from experiment.utils.cpu_replay.flashstates.source import REVISION
from experiment.utils.metrics import _SUMMARY_ENGINE_STYLES

from .run_memory_sweep import EXTRAPOLATED_RATIOS, MEMORY_RATIOS, REPLAY_CACHE, RESULTS

budgets = (0.5, 0.7, 0.9)
pressure_ratios = tuple(map(float, MEMORY_RATIOS))

online_color = "#0072B2"
default_color = "#777777"
online_styles = {0.5: ("#BD6F2C", "^"), 0.7: ("#1E7E6C", "s"), 0.9: (online_color, "D")}


def read_results(results, trace, trace_sha256, *, extrapolate=False):
    summary = []
    raw_results = {}
    layouts = {}
    extra = tuple(map(float, EXTRAPOLATED_RATIOS)) if extrapolate else ()
    for ratio in pressure_ratios + extra:
        directory = results / "extrapolated" if ratio in extra else results
        data = json.loads((directory / f"{ratio:.1f}.json").read_text())
        assert data["mode"] == "online" and data["hardware"]["memory_ratio"] == ratio
        assert data["requests"] == len(trace["requests"]) == data["state_usage"][-1]["completed"]
        assert data["peak_tree_concurrency"] == 16
        assert data["totals"]["history_tokens"] == trace["historical_tokens"]
        raw_results[ratio] = data
        totals = data["totals"]
        fs = json.loads((directory / f"{ratio:.1f}-flashstates.json").read_text())
        assert fs["mode"] == "flashstates" and "calibration" not in fs
        assert fs["trace_sha256"] == trace_sha256 and fs["trace_mode"] == data["trace_mode"]
        assert fs["peak_tree_concurrency"] == data["peak_tree_concurrency"]
        assert fs["requests"] == data["requests"] and fs["memory_ratio"] == ratio
        assert fs["cache_bytes_per_rank"] == data["num_frames"] * data["frame_bytes"]
        assert fs["flashstates"]["revision"] == REVISION
        assert fs["flashstates"]["blocks"] == fs["cache_bytes_per_rank"] // fs["flashstates"]["block_bytes"]
        assert fs["totals"]["history_tokens"] == totals["history_tokens"]
        assert {r["uid"]: r["history_tokens"] for r in fs["requests_detail"]} == {
            r["uid"]: r["history_tokens"] for r in data["requests_detail"]
        }
        summary.append({
            "ratio": ratio, "completed": data["requests"],
            "reusable_hit_pct": 100 * data["historical_hit_rate"],
            "frame_pool_gib": data["num_frames"] * data["frame_bytes"] / 2**30,
            "historical_recompute_tokens": totals["historical_recompute_tokens"],
            "flashstates_recompute_tokens": fs["totals"]["historical_recompute_tokens"],
            "flashstates_reusable_hit_pct": 100 * fs["historical_hit_rate"],
            "flashstates_preemptions": fs["flashstates"]["preemptions"],
            "flashstates_preemption_replay_tokens": fs["flashstates"]["preemption_replay_tokens"],
            "kv_gap_tokens": totals["historical_kv_gap"],
            "state_gap_tokens": totals["historical_state_gap"],
            "alignment_gap_tokens": totals["historical_alignment_gap"],
            "checkpoint_count": sum(
                entry["kind"] == "checkpoint" for node in data["final_layout"] for entry in node["entries"]
            ),
        })
        if ratio in budgets:
            layouts[ratio] = {
                (node["prefix_sha256"], node["begin"], node["end"]): node
                for node in data["final_layout"]
            }

    assert {d["trace_sha256"] for d in raw_results.values()} == {trace_sha256}
    default = json.loads((results / "0.9-default.json").read_text())
    assert default["mode"] == "default"
    for field in ("trace_sha256", "requests", "num_frames", "frame_bytes", "hardware"):
        assert default[field] == raw_results[0.9][field], field
    default_layout = {
        (node["prefix_sha256"], node["begin"], node["end"]): node
        for node in default["final_layout"]
    }
    return summary, layouts, default_layout


def checkpoint_intervals(node):
    return [(entry["begin"], entry["end"]) for entry in node["entries"]
            if entry["kind"] == "checkpoint"]


def interval_points(tail, intervals):
    return np.array([
        ((tail - 0.5 * (begin + end)) / 1000, (end - begin) / 1000)
        for begin, end in intervals
    ]).reshape(-1, 2)


def first_observed_intervals(intervals_by_ratio):
    seen = set()
    observations = {}
    for ratio in budgets:
        intervals = set(intervals_by_ratio[ratio])
        observations[ratio] = sorted(intervals - seen)
        seen.update(intervals)
    return observations


def full_prefix_samples(keys, layouts, default_layout, trace, prompt_path):
    nodes_by_end = {ratio: {(end, sha): node for (sha, _, end), node in layout.items()}
                    for ratio, layout in {**layouts, "default": default_layout}.items()}
    shared_endpoints = {(end, sha) for sha, begin, end in keys if begin > 0}
    all_endpoints = set.union(*(set(nodes) for nodes in nodes_by_end.values()))
    depths = sorted({end for end, _ in all_endpoints})
    with prompt_path.open("rb") as prompt_file, \
            mmap.mmap(prompt_file.fileno(), 0, access=mmap.ACCESS_READ) as prompts:
        for record in trace["requests"]:
            length = record["prompt_len"]
            start = record["offset"] * 4
            payload = prompts[start:start + length * 4]
            cursor = 0
            digest = hashlib.sha256()
            path = []
            for depth in depths:
                if depth > length:
                    break
                digest.update(payload[cursor:depth * 4])
                cursor = depth * 4
                endpoint = depth, digest.hexdigest()
                if endpoint in all_endpoints:
                    path.append(endpoint)
            if not path or path[-1][0] != length or path[-1] not in shared_endpoints:
                continue
            end, sha = path[-1]
            prefix = (sha, 0, end)
            ancestors = {(ancestor_sha, 0, depth) for depth, ancestor_sha in path[:-1]}
            yield prefix, ancestors, {
                ratio: [
                    interval for endpoint in path if endpoint in nodes_by_end[ratio]
                    for interval in checkpoint_intervals(nodes_by_end[ratio][endpoint])
                ]
                for ratio in nodes_by_end
            }
            shared_endpoints.remove((end, sha))


def fit_spacing(points):
    log_a, log_h = np.log(points).T
    slope, intercept = np.polyfit(log_a, log_h, 1)
    residuals = log_h - (slope * log_a + intercept)
    variance = np.sum((log_h - log_h.mean()) ** 2)
    r2 = 1 - np.sum(residuals ** 2) / variance if variance > 0 else 0
    return float(slope), float(intercept), float(r2)


def plot_memory_sweep(results, cache_dir, *, extrapolate=False):
    trace_bytes = (cache_dir / "trace.json").read_bytes()
    trace = json.loads(trace_bytes)
    trace_sha256 = hashlib.sha256(trace_bytes).hexdigest()
    summary, layouts, default_layout = read_results(results, trace, trace_sha256, extrapolate=extrapolate)
    if extrapolate:
        results = results / "extrapolated"
    summary_fits = []

    keys = set.intersection(*(set(layout) for layout in layouts.values()))
    samples = {
        key: {
            **{ratio: checkpoint_intervals(layouts[ratio][key]) for ratio in budgets},
            "default": checkpoint_intervals(default_layout[key]) if key in default_layout else [],
        }
        for key in keys
    }
    segment_keys = set(samples)
    prefix_ancestors = {}
    for key, ancestors, intervals in full_prefix_samples(keys, layouts, default_layout, trace, cache_dir / "prompts.i32"):
        samples[key] = intervals
        prefix_ancestors[key] = ancestors
    observations = {key: first_observed_intervals(intervals) for key, intervals in samples.items()}
    counts = {key: tuple(map(len, bins.values())) for key, bins in observations.items()}
    candidates = [
        key for key, groups in counts.items()
        if all(groups) and 15 <= sum(groups) <= 50 and samples[key]["default"]
    ]
    point_clouds = {
        key: interval_points(key[2], [interval for group in observations[key].values() for interval in group])
        for key in candidates
    }
    fits = {key: fit_spacing(points) for key, points in point_clouds.items()}

    def select_prefix(eligible_keys):
        full_prefixes = eligible_keys & prefix_ancestors.keys()
        return min(full_prefixes or eligible_keys,
                   key=lambda key: (fits[key][0] <= 0, -fits[key][2], key[0]))

    left_candidates = {key for key in candidates if 15 <= sum(counts[key]) <= 25}
    right_candidates = {key for key in candidates if 25 < sum(counts[key]) <= 50}
    left = select_prefix(left_candidates)
    right_prefixes = right_candidates & prefix_ancestors.keys()
    distinct_right_prefixes = {
        key for key in right_prefixes
        if left not in prefix_ancestors[key] and key not in prefix_ancestors.get(left, ())
    }
    right = select_prefix(distinct_right_prefixes or right_candidates)
    selected = [left, right]

    def spacing_deviation(key):
        points_by_ratio = {ratio: interval_points(key[2], samples[key][ratio]) for ratio in budgets}
        if min(map(len, points_by_ratio.values())) < 3:
            return None
        pooled = np.unique(np.vstack(list(points_by_ratio.values())), axis=0)
        slope, intercept, _ = fit_spacing(pooled)
        deviations = []
        for ratio, points in points_by_ratio.items():
            log_distance, log_span = np.log2(points).T
            residual = log_span - (slope * log_distance + intercept / np.log(2))
            deviations.append({
                "ratio": ratio,
                "checkpoints": len(points),
                "rmse_log2_span": float(np.sqrt(np.mean(residual ** 2))),
                "residual_std_log2_span": float(np.std(residual)),
            })
        return deviations

    prefix_deviations = [
        deviations for key in sorted(set(samples) - segment_keys)
        if (deviations := spacing_deviation(key)) is not None
    ]

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
        "axes.spines.right": False, "axes.spines.top": False,
        "pdf.fonttype": 42, "text.color": "#1c2730",
    })
    fig = plt.figure(figsize=(7.15, 6.2), layout="constrained")
    layout = fig.add_gridspec(3, 2, height_ratios=(1.13, 0.13, 1))
    ax = fig.add_subplot(layout[0, :])
    displayed = list(summary)
    gib_by_ratio = {row["ratio"]: row["frame_pool_gib"] for row in displayed}
    xs = np.array([row["frame_pool_gib"] for row in displayed])
    total = np.array([row["historical_recompute_tokens"] for row in displayed]) / 1000
    kv = np.array([row["kv_gap_tokens"] for row in displayed]) / 1000
    alignment = np.array([row["alignment_gap_tokens"] for row in displayed]) / 1000
    flash = np.array([row["flashstates_recompute_tokens"] for row in displayed]) / 1000
    flash_line, = ax.plot(xs, flash, "s-", color=_SUMMARY_ENGINE_STYLES["flashstates"][1],
                          ms=4.3, lw=1.7, label="FlashStates", zorder=4)
    total_line, = ax.plot(xs, total, "o-", color="#1B4F72", ms=4.5, lw=1.7,
                          label="LogState Online", zorder=5)
    state = ax.fill_between(xs, kv, total, color="#CFE3F0", label="State-only misses")
    kv_loss = ax.fill_between(xs, alignment, kv, color="#F0DBDF", label="Additional KV misses")
    baseline, = ax.plot(xs, alignment, "--", color="#A16472", lw=1.2, label="KV alignment loss")
    step = float(xs[1] - xs[0])
    split_x = float(0.5 * (xs[0] + xs[1]))
    x_left = float(xs[0] - 0.35 * step)
    x_right = float(xs[-1] + 0.35 * step)
    ax.axvspan(x_left, split_x, color="#f2f4f7", zorder=0)
    ax.axvline(split_x, color="#b8c2cc", linestyle=":", linewidth=0.9, zorder=1)
    ax.set(xlabel="Cache capacity per rank (GiB)", ylabel="Historical recomputation\n(tokens)",
           yscale="log", xlim=(x_left, x_right),
           ylim=(min(alignment) * 0.72, max(max(total), max(flash)) * 2.8))
    ax.set_xticks(xs, [f"{x:.1f}" for x in xs])
    ax.yaxis.set_major_locator(FixedLocator([15, 50, 150, 500, 2000, 10000]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}M" if x >= 1000 else f"{x:g}K"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title("(a) FreeInference C = 16", loc="left", pad=8)
    ax.legend(handles=(total_line, flash_line, state, kv_loss, baseline), ncols=2, frameon=False,
              loc="upper right", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    legend = fig.add_subplot(layout[1, :])
    legend.axis("off")
    handles = [
        Line2D([], [], color=color, marker=marker, linestyle="none", ms=5,
               label=f"{gib_by_ratio[ratio]:.1f} GiB Online")
        for ratio, (color, marker) in online_styles.items()
    ]
    handles.append(Line2D([], [], color=default_color, marker="o", linestyle="none", ms=5,
                          label=f"{gib_by_ratio[0.9]:.1f} GiB Default"))
    legend.legend(handles=handles, loc="center", frameon=False, ncols=4,
                  columnspacing=1.1, handletextpad=0.35, fontsize=8.5)

    default_points = {key: interval_points(key[2], samples[key]["default"]) for key in selected}
    all_points = np.vstack([points for key in selected for points in (point_clouds[key], default_points[key])])
    xmin, ymin = all_points.min(axis=0)
    xmax, ymax = all_points.max(axis=0)
    axes = [fig.add_subplot(layout[2, 0]), fig.add_subplot(layout[2, 1])]
    for index, (ax, key) in enumerate(zip(axes, selected, strict=True)):
        baseline_points = default_points[key]
        ax.scatter(*baseline_points.T, color=default_color, marker="o", s=43, alpha=0.7,
                   linewidths=0, zorder=3)
        for ratio, intervals in observations[key].items():
            color, marker = online_styles[ratio]
            ax.scatter(*interval_points(key[2], intervals).T, color=color, marker=marker,
                       s=29, linewidths=0, zorder=4)
        slope, intercept, r2 = fits[key]
        a_values = point_clouds[key][:, 0]
        fit_x = np.geomspace(a_values.min(), a_values.max(), 100)
        ax.plot(fit_x, np.exp(intercept) * fit_x ** slope, color=online_color, linewidth=1.6,
                label=rf"Online fit $h \propto a^{{{slope:.2f}}}$")
        baseline_distances, baseline_spans = baseline_points.T
        default_scale = np.exp(np.mean(np.log(baseline_spans / baseline_distances)))
        baseline_x = np.geomspace(baseline_distances.min(), baseline_distances.max(), 100)
        ax.plot(baseline_x, default_scale * baseline_x, color=default_color, linewidth=1.4,
                linestyle="--", label=rf"{gib_by_ratio[0.9]:.1f} GiB Default ($k=2$) $h \propto a^{{1.0}}$")
        ax.legend(loc="upper left", frameon=False, fontsize=8.5)
        ax.set(xscale="log", yscale="log",
               xlabel="Distance from prefix tail (K tokens)")
        span = key[2] - key[1]
        scope = "prefix" if key[1] == 0 else "prefix segment"
        panel_scope = "segment" if key[1] else "prefix"
        ax.set_title(f"({chr(98+index)}) Request {chr(65+index)}  ·  {span/1000:.1f}K-token {panel_scope}", loc="left")
        ticks = [0.1, 0.3, 1, 3, 10, 30, 100]
        ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
        ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
        ax.set_xlim(xmin / 1.45, xmax * 1.2)
        ax.set_ylim(ymin / 1.2, ymax * 1.2)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(which="major", alpha=0.24)
        if index == 0:
            ax.set_ylabel("Checkpoint span (K tokens)")
        if index == 1:
            ax.tick_params(labelleft=False)
        summary_fits.append({
            "prefix_sha256": key[0], "node_begin": key[1], "node_end": key[2],
            "online_distinct_checkpoints": sum(counts[key]),
            "online_observations": [
                {"ratio": ratio, "source_ratios": [ratio], "intervals": observations[key][ratio]}
                for ratio in budgets
            ],
            "scope": scope, "fit_slope": slope, "fit_r2": r2,
            "default_0.9_reference": {"checkpoints": len(baseline_points), "slope": 1.0,
                                      "scale": float(default_scale)},
            "full_layout_deviation": spacing_deviation(key),
        })
    fig.savefig(results / "memory_sweep.pdf", facecolor="white")
    fig.savefig(results / "memory_sweep.png", dpi=200, facecolor="white")
    plt.close(fig)

    (results / "summary.json").write_text(
        json.dumps({
            "flashstates_revision": REVISION,
            "points": summary,
            "prefixes": summary_fits,
            "matched_prefix_spacing": {
                "prefix_count": len(prefix_deviations),
                "per_ratio": [
                    {"ratio": ratio, **{
                        f"median_{metric}": float(np.median([row[metric] for row in rows]))
                        for metric in ("checkpoints", "rmse_log2_span", "residual_std_log2_span")
                    }}
                    for ratio, rows in zip(budgets, zip(*prefix_deviations, strict=True), strict=True)
                ] if prefix_deviations else [],
            },
        }, indent=2) + "\n"
    )



def main():
    parser = argparse.ArgumentParser(description="Plot the FreeInference memory sweep.")
    parser.add_argument("--out", default=RESULTS, type=Path)
    parser.add_argument("--cache-dir", default=REPLAY_CACHE, type=Path)
    parser.add_argument("--extrapolate", action="store_true", help="Include extended CPU budgets in a separate figure")
    args = parser.parse_args()
    plot_memory_sweep(args.out, args.cache_dir, extrapolate=args.extrapolate)


if __name__ == "__main__":
    main()
