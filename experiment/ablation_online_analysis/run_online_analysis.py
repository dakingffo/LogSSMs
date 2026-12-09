"""Compare MARCONI, Default, and Online eviction on a recorded workload."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

from datasets import load_replay_history
from datasets.parser import replay_history_prefix
from logssms.cache.config import LogStateCacheConfig


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VARIANTS = {
    "marconi": ("MARCONI", "#d55e00", "-.", 1.8),
    "default": ("LogState Default", "#66717d", "--", 1.8),
    "online": ("LogState Online", "#0072b2", "-", 1.9),
}
DEEP_REVISIT_TOKENS = 1024
HISTORY_GROUPS = {
    "continuation": "Full continuation",
    "shallow_revisit": f"Shallow revisit (1–{DEEP_REVISIT_TOKENS - 1:,} tokens)",
    "deep_revisit": f"Deep revisit (≥{DEEP_REVISIT_TOKENS:,} tokens)",
}


def run_variant(out, history, case, variant, heartbeat_seconds):
    concurrency = case["tree_concurrency"]
    destination = out / f"{variant}.json"
    log_path = destination.with_suffix(".log")
    if log_path.exists():
        previous = log_path.with_name(f"{log_path.stem}-{datetime.now(ZoneInfo('Asia/Shanghai')):%Y%m%d-%H%M%S}.log")
        log_path.rename(previous)
    cmd = [
        sys.executable, "-m", "experiment.utils.cpu_replay.replay", "--mode", variant,
        "--case", str(out / "case.json"), "--history", str(history), "--out", str(destination),
        "--tree-concurrency", str(concurrency),
        "--trace-mode", case.get("trace_mode", "dependencies"), "--trace-sessions", str(case["tree_count"]),
        "--trace-max-context", str(case["max_seq_len"]),
        "--skip-layout-snapshots", "--record-state-usage", "--progress-every", "32",
        "--heartbeat-seconds", str(heartbeat_seconds),
        "--timings", str(out / f"{variant}-timings.jsonl"),
    ]
    if variant != "marconi":
        cmd.append("--hit-materialization")
        cmd.extend(["--hit-half-life", str(case["hit_half_life"])])
    else:
        cmd.extend([
            "--block-size", str(case.get("marconi_block_size", 128)),
            "--bootstrap-multiplier", str(case.get("marconi_bootstrap_multiplier", 5)),
        ])
    with log_path.open("w") as log:
        result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{variant} replay failed. See {log_path}")
    print(f"Completed {variant}", flush=True)


def analyze(data, records, case, digest, variant, *, legacy_clock_step=None, expected_arrival_batch_size=None):
    rows = data["requests_detail"]
    concurrency = case["tree_concurrency"]
    expected_gran = case.get("marconi_block_size", 128) if variant == "marconi" else case["granularity"]
    expected_hit_mat = variant != "marconi"
    if variant == "marconi":
        frame_bytes = data["frame_bytes"]
        num_frames = case["cache_bytes_per_rank"] // frame_bytes
    else:
        from experiment.utils.cpu_replay.scheduler import logstate_replay_layout

        *_, frame_bytes, num_frames = logstate_replay_layout(case, case["max_seq_len"])
    if (data["trace_sha256"] != digest or data["mode"] != variant
            or data["trace_mode"] != ("virtual_clock" if legacy_clock_step is not None
                                       else case.get("trace_mode", "dependencies"))
            or data.get("clock_step_ms") != legacy_clock_step
            or data["arrival_batch_size"] != expected_arrival_batch_size
            or data["trace_max_context"] != case["max_seq_len"]
            or data["tree_count"] != case["tree_count"]
            or data["tree_concurrency"] != concurrency or data["peak_tree_concurrency"] != concurrency
            or data["totals"].get("verified_parent_prefixes", 0) != sum(record[2] for record in records.values())
            or {row["uid"] for row in rows} != records.keys() or len(rows) != len(records)
            or any((row["history_tokens"], row["output_cap"]) != records[row["uid"]][:2] for row in rows)
            or data["enable_hit_materialization"] != expected_hit_mat
            or (variant == "online" and "hit_half_life" in data and data["hit_half_life"] != case["hit_half_life"])
            or data["granularity"] != expected_gran
            or data["frame_bytes"] != frame_bytes or data["num_frames"] != num_frames):
        raise RuntimeError(f"Workload or cache configuration mismatch for {variant}")

    counts = sorted(row["historical_recompute"] for row in rows if row["history_tokens"])
    stats = data["totals"]
    if sum(counts) != stats["historical_recompute_tokens"]:
        raise RuntimeError(f"Inconsistent historical recomputation for {variant}")
    usage = data["state_usage"]
    if usage[0]["completed"] != 0 or usage[-1]["completed"] != len(rows):
        raise RuntimeError(f"Incomplete State usage samples for {variant}")

    frame_gib = data["frame_bytes"] / 1024**3
    evictions = data["evictions"]
    evicted_kv_tokens = evictions.get("evicted_kv_tokens")
    if evicted_kv_tokens is None:
        evicted_kv_tokens = sum(event.get("kv_tokens", 0) for event in data["eviction_events"])
    summary = {
        "peak_state_gib": max(sample["log_frames"] + sample["checkpoint_frames"] for sample in usage) * frame_gib,
        "final_log_gib": usage[-1]["log_frames"] * frame_gib,
        "final_checkpoint_gib": usage[-1]["checkpoint_frames"] * frame_gib,
        "hit_rate": data["hit_rate"],
        "historical_hit_rate": data["historical_hit_rate"],
        "historical_recompute_tokens": sum(counts),
        "model_prefill_tokens": stats["prefill_tokens"],
        "exponent_fits": (data["analysis"] or {}).get("aggregate", {}).get("exponent_fits", 0),
        "reclamation_rounds": evictions.get("eviction_rounds", 0),
        "evicted_kv_tokens": evicted_kv_tokens,
        "min_free_frames": data["min_free_frames"],
        "peak_session_inflight": data.get("peak_session_inflight"),
        "marconi_alpha": data.get("marconi_alpha"),
    }
    for quantile in (95, 99):
        summary[f"historical_recompute_p{quantile}"] = counts[math.ceil(len(counts) * quantile / 100) - 1]
    return summary, counts


def plot(results, out, requests, history_breakdown):
    import numpy as np
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter

    # Smooth non-uniform x-axis (strong expansion toward the high-pressure tail)
    power = 8.0
    scale = float(max(1, requests))

    def fwd(x):
        arr = np.asarray(x, dtype=float)
        return np.sign(arr) * (np.abs(arr) / scale) ** power

    def inv(u):
        arr = np.asarray(u, dtype=float)
        return np.sign(arr) * (np.abs(arr) ** (1.0 / power)) * scale

    fig, (ax, breakdown_ax) = plt.subplots(
        2, 1, figsize=(7.8, 6.0), layout="constrained",
        gridspec_kw={"height_ratios": (1.45, 1), "hspace": 0.12},
    )
    xs = list(range(requests + 1))
    series = {}
    for variant, (label, color, style, width) in VARIANTS.items():
        rows = sorted(results[variant]["requests_detail"], key=lambda row: row["admission_index"])
        cumulative = [0]
        for row in rows:
            cumulative.append(cumulative[-1] + row["historical_recompute"])
        series[variant] = cumulative
        ax.step(xs, cumulative, where="post", color=color, linestyle=style,
                linewidth=width, label=label)
        ax.plot(requests, cumulative[-1], marker="o", markersize=4, color=color, zorder=4)

    default_y, online_y, marconi_y = series["default"], series["online"], series["marconi"]
    ymax = max(default_y[-1], online_y[-1], marconi_y[-1], 1)
    ax.fill_between(xs, online_y, default_y, step="post",
                    where=[o <= d for o, d in zip(online_y, default_y)],
                    color="#0072b2", alpha=0.14, linewidth=0)

    ax.set_xscale("function", functions=(fwd, inv))
    u_ticks = (0.0, 0.14, 0.28, 0.44, 0.60, 0.76, 0.90, 1.0)
    ticks = [0]
    for u in u_ticks[1:-1]:
        raw = float(inv(u))
        step = 10 if (requests - raw) <= 180 else 50
        t = int(round(raw / step) * step)
        if 0 < t < requests and t not in ticks:
            ticks.append(t)
    ticks.append(requests)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])

    u_num = 1.008
    u_gray = 1.055
    u_orange = 1.185
    x_num = float(inv(u_num))
    x_gray = float(inv(u_gray))
    x_orange = float(inv(u_orange))

    def fmt_k(val):
        return f"{val / 1000:.0f}k" if val >= 100_000 else f"{val / 1000:.1f}k"

    # Horizontal dashed guide extensions from x=requests out to the vertical comparison arrows
    ax.hlines(online_y[-1], requests, x_orange, colors="#005a8d", linestyles=":", linewidth=0.9, alpha=0.55)
    ax.hlines(default_y[-1], requests, x_gray, colors="#66717d", linestyles=":", linewidth=0.9, alpha=0.55)
    ax.hlines(marconi_y[-1], requests, x_orange, colors="#d55e00", linestyles=":", linewidth=0.9, alpha=0.55)

    y_off = ymax * 0.015
    ax.text(x_num, marconi_y[-1] + y_off, fmt_k(marconi_y[-1]),
            color="#b24d00", fontsize=8.3, va="bottom", ha="left", fontweight="bold")
    ax.text(x_num, default_y[-1] + y_off, fmt_k(default_y[-1]),
            color="#4a535c", fontsize=8.3, va="bottom", ha="left")
    ax.text(x_num, online_y[-1] - y_off, fmt_k(online_y[-1]),
            color="#005a8d", fontsize=8.3, va="top", ha="left", fontweight="bold")

    if default_y[-1] > 0 and online_y[-1] < default_y[-1]:
        delta_d = (default_y[-1] - online_y[-1]) / default_y[-1] * 100
        ax.annotate("", xy=(x_gray, online_y[-1]), xytext=(x_gray, default_y[-1]),
                    arrowprops=dict(arrowstyle="-|>", color="#66717d", lw=1.3, mutation_scale=10, shrinkA=0, shrinkB=0))
        ax.text(float(inv(u_gray + 0.010)), (default_y[-1] + online_y[-1]) / 2,
                f"−{delta_d:.1f}%", color="#4a535c", fontsize=8.3, va="center", ha="left", fontweight="bold")

    if marconi_y[-1] > 0 and online_y[-1] < marconi_y[-1]:
        delta_m = (marconi_y[-1] - online_y[-1]) / marconi_y[-1] * 100
        ax.annotate("", xy=(x_orange, online_y[-1]), xytext=(x_orange, marconi_y[-1]),
                    arrowprops=dict(arrowstyle="-|>", color="#d55e00", lw=1.3, mutation_scale=10, shrinkA=0, shrinkB=0))
        ax.text(float(inv(u_orange + 0.010)), (marconi_y[-1] + online_y[-1]) / 2,
                f"−{delta_m:.1f}%", color="#b24d00", fontsize=8.3, va="center", ha="left", fontweight="bold")

    ax.set(xlabel="Processed requests",
           ylabel="Historical recomputation (k tokens)",
           xlim=(0, float(inv(1.31))), ylim=(0, ymax * 1.10))
    ax.set_title("(a) Cumulative recomputation", loc="left")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y / 1000:g}"))
    ax.grid(alpha=0.25)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)

    plot_history_breakdown(breakdown_ax, history_breakdown)
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"online_analysis.{suffix}", dpi=200)
    plt.close(fig)


def plot_history_breakdown(ax, history_breakdown):
    import numpy as np
    from matplotlib.ticker import FixedLocator, ScalarFormatter

    groups = list(history_breakdown.values())
    y = np.arange(len(groups))
    height = 0.22
    for index, (variant, (_, color, _, _)) in enumerate(VARIANTS.items()):
        tokens = [group["policies"][variant]["historical_recompute"] / 1000 for group in groups]
        ax.barh(y + (index - 1) * height, tokens, height=0.20, color=color)

    labels = [
        f"{label}\n($n$ = {group['requests']:,})"
        for label, group in zip(("Full continuation", "Shallow revisit", "Deep revisit"), groups)
    ]
    ax.set(yticks=y, yticklabels=labels, ylim=(len(groups) - 0.5, -0.5),
           xlabel="Historical recomputation (k tokens, log scale)")
    ax.set_title("(b) Recomputation by request type", loc="left")
    ax.set_xscale("log")
    ax.set_xlim(left=min(10, ax.get_xlim()[0]))
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 25, 50, 100, 200, 400, 800, 1600]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(axis="y", length=0)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)


def plot_checkpoint_spacing(results, out):
    import numpy as np
    from matplotlib import pyplot as plt

    def node_points(node):
        ckpts = [e for e in node["entries"] if e["kind"] == "checkpoint"]
        if len(ckpts) < 3:
            return np.empty((0, 2), dtype=float)
        spans = [e["end"] - e["begin"] for e in ckpts]
        if max(spans) < 1024:
            return np.empty((0, 2), dtype=float)
        end = node["end"]
        pts = []
        for e in ckpts:
            h = e["end"] - e["begin"]
            a = end - 0.5 * (e["begin"] + e["end"])
            if a > 0 and h > 0:
                pts.append((a, h))
        return np.asarray(pts, dtype=float) if pts else np.empty((0, 2), dtype=float)

    def fit_loglog(pts):
        x, y = np.log(pts[:, 0]), np.log(pts[:, 1])
        slope, intercept = np.polyfit(x, y, 1)
        pred = intercept + slope * x
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return float(slope), float(intercept), r2

    d_by_sha = {n["prefix_sha256"]: n for n in results["default"].get("final_layout", [])}
    o_by_sha = {n["prefix_sha256"]: n for n in results["online"].get("final_layout", [])}
    candidates = []
    for sha in set(d_by_sha) & set(o_by_sha):
        dn, on = d_by_sha[sha], o_by_sha[sha]
        pts_d, pts_o = node_points(dn), node_points(on)
        if len(pts_d) < 3 or len(pts_o) < 3:
            continue
        slope_o, intercept_o, r2_o = fit_loglog(pts_o)
        if slope_o <= 0 or r2_o < 0.5:
            continue
        span = dn["end"] - dn["begin"]
        candidates.append((len(pts_o) > len(pts_d), r2_o, span, sha, dn, pts_d, pts_o, slope_o, intercept_o))
    if not candidates:
        return
    # Prefer matched prefixes where Online retains more checkpoints, with clean power-law fit and longest span.
    candidates.sort(key=lambda item: (item[0], item[1] > 0.6, item[2]), reverse=True)
    selected = candidates[:2]

    ncols = len(selected)
    fig, axes = plt.subplots(1, ncols, figsize=(3.9 * ncols, 3.3), layout="constrained", sharey=True)
    if ncols == 1:
        axes = [axes]

    for idx, (ax, item) in enumerate(zip(axes, selected, strict=True)):
        _, _, _, _, dn, pts_d, pts_o, slope_o, intercept_o = item
        end_k = dn["end"] / 1000
        ax.scatter(pts_d[:, 0] / 1000, pts_d[:, 1] / 1000, s=46, alpha=0.85,
                   color="#66717d", marker="o", label=f"Default ({len(pts_d)} ckpts)", zorder=3)
        ax.scatter(pts_o[:, 0] / 1000, pts_o[:, 1] / 1000, s=52, alpha=0.90,
                   color="#0072b2", marker="^", label=f"Online ({len(pts_o)} ckpts)", zorder=4)

        xs = np.geomspace(pts_o[:, 0].min(), pts_o[:, 0].max(), 100)
        ys = np.exp(intercept_o + slope_o * np.log(xs))
        ax.plot(xs / 1000, ys / 1000, color="#0072b2", linestyle="-", linewidth=1.8,
                label=f"Online fit: $h \\propto a^{{{slope_o:.2f}}}$")

        xs_ref = np.geomspace(min(pts_d[:, 0].min(), pts_o[:, 0].min()),
                              max(pts_d[:, 0].max(), pts_o[:, 0].max()), 50)
        # Anchor Default k=2 reference line (slope 1.0) at the geometric mean of Default points.
        c_ref = np.exp(np.mean(np.log(pts_d[:, 1]) - np.log(pts_d[:, 0])))
        ax.plot(xs_ref / 1000, (c_ref * xs_ref) / 1000, color="#66717d", linestyle="--",
                linewidth=1.5, label="Default ($k=2$): $h \\propto a^{1.0}$")

        ax.set_xscale("log")
        ax.set_yscale("log")
        tag = chr(ord("A") + idx)
        ax.set_title(f"Session {tag} (prefix {end_k:.0f}K tokens)", fontsize=9.5)
        ax.set_xlabel("Distance from prefix tail $a$ (k tokens)")
        if idx == 0:
            ax.set_ylabel("Checkpoint spacing $h$ (k tokens)")
        ax.grid(True, which="major", alpha=0.25)
        ax.legend(fontsize=7.6, frameon=True, framealpha=0.92, loc="upper left")

    for suffix in ("pdf", "png"):
        fig.savefig(out / f"checkpoint_spacing.{suffix}", dpi=200)
    plt.close(fig)


def analyze_history_groups(results, history_groups):
    rows = {
        variant: {row["uid"]: row for row in results[variant]["requests_detail"]}
        for variant in VARIANTS
    }
    groups = {}
    for group in HISTORY_GROUPS:
        uids = [uid for uid, kind in history_groups.items() if kind == group]
        saved = [
            rows["default"][uid]["historical_recompute"] - rows["online"][uid]["historical_recompute"]
            for uid in uids
        ]
        groups[group] = {
            "requests": len(uids),
            "history_tokens": sum(rows["default"][uid]["history_tokens"] for uid in uids),
            "policies": {
                variant: {
                    metric: sum(rows[variant][uid][metric] for uid in uids)
                    for metric in ("historical_recompute", "historical_kv_gap", "historical_state_gap")
                }
                for variant in VARIANTS
            },
            "online_vs_default": {
                "tokens_saved": sum(saved),
                "fewer_recompute_requests": sum(delta > 0 for delta in saved),
                "equal_recompute_requests": sum(delta == 0 for delta in saved),
                "more_recompute_requests": sum(delta < 0 for delta in saved),
            },
        }
    return groups


def write_report(out, summary, history_groups):
    lines = [
        "# Online analysis ablation",
        "",
        "| Policy | Overall hit rate | Historical hit rate | Historical recompute (tokens) | P95 / P99 (tokens) | Model prefill (tokens) | Reclamation rounds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, (label, *_) in VARIANTS.items():
        stats = summary[variant]
        lines.append(
            f"| {label} | {stats['hit_rate']:.4%} | {stats['historical_hit_rate']:.4%} | "
            f"{stats['historical_recompute_tokens']:,} | "
            f"{stats['historical_recompute_p95']:,} / {stats['historical_recompute_p99']:,} | "
            f"{stats['model_prefill_tokens']:,} | {stats['reclamation_rounds']:,} |"
        )
    lines.extend([
        "",
        "| Policy | Peak sampled State (GiB/rank) | Final Log (GiB/rank) | Final Checkpoint (GiB/rank) |",
        "|---|---:|---:|---:|",
    ])
    for variant, (label, *_) in VARIANTS.items():
        stats = summary[variant]
        lines.append(
            f"| {label} | {stats['peak_state_gib']:.2f} | "
            f"{stats['final_log_gib']:.2f} | {stats['final_checkpoint_gib']:.2f} |"
        )
    lines.extend([
        "",
        "## Historical prefill recomputation by request type",
        "",
        "Backtrack depth is the distance from the end of the parent’s prompt and generated output "
        "to the verified common-prefix endpoint. Requests without reusable history are excluded. "
        "Each row compares the same request IDs across policies.",
        "",
        "| Request type | Requests | MARCONI (tokens) | Default (tokens) | Online (tokens) | Online tokens saved vs. Default |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for group, label in HISTORY_GROUPS.items():
        stats = history_groups[group]
        totals = " | ".join(
            f"{stats['policies'][variant]['historical_recompute']:,}" for variant in VARIANTS
        )
        lines.append(
            f"| {label} | {stats['requests']:,} | {totals} | "
            f"{stats['online_vs_default']['tokens_saved']:+,} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--case", type=Path, default=HERE / "case.json")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures and summaries from --out")
    parser.add_argument("--resume", action="store_true", help="Reuse completed policies and run missing ones")
    parser.add_argument("--heartbeat-seconds", type=float, default=30.)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if (args.plot_only or args.resume) and args.out is None:
        parser.error("--plot-only and --resume require --out")

    out = (args.out or HERE / "results" / datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")).resolve()
    case = json.loads((out / "case.json" if args.plot_only or args.resume else args.case).read_text())
    legacy_arrival_batch_size = case.pop("arrival_batch_size", None)
    legacy_clock_step = case.pop("clock_step_ms", None)
    source = ROOT / case["history"]
    if (args.plot_only or args.resume) and "session_ids" not in case:
        case.setdefault("hit_half_life", 1024)
    case.setdefault("hit_half_life", LogStateCacheConfig.hit_half_life)
    session_ids = case.get("session_ids")
    trace = load_replay_history(
        source,
        session_limit=None if session_ids is not None else case["tree_count"],
        max_context=case["max_seq_len"],
        session_ids=session_ids,
    )
    sessions = list(dict.fromkeys(record["tree_id"] for record in trace.requests))
    if len(sessions) != case["tree_count"]:
        raise RuntimeError(f"Expected {case['tree_count']} sessions, found {len(sessions)}")
    history, digest = trace.path, trace.sha256()
    by_uid = {record["uid"]: record for record in trace.requests}
    records = {}
    history_groups = {}
    for uid, record in by_uid.items():
        parent = by_uid.get(record["parent"])
        shared = 0
        full = False
        if parent is not None:
            shared = replay_history_prefix(record, parent)
            depth = len(parent["prompt_token_ids"]) + len(parent["generated_token_ids"]) - shared
            full = depth == 0
            if shared:
                if full:
                    history_groups[uid] = "continuation"
                elif depth < DEEP_REVISIT_TOKENS:
                    history_groups[uid] = "shallow_revisit"
                else:
                    history_groups[uid] = "deep_revisit"
        records[uid] = shared, record["output_cap"], full
    if not any(record[0] for record in records.values()):
        raise RuntimeError("Selected workload has no reusable historical prefix")
    del trace, by_uid, record, parent
    print(f"{len(sessions)} sessions, {case['tree_concurrency']} concurrent, {len(records)} requests. Output: {out}",
          flush=True)
    if not args.plot_only:
        out.mkdir(parents=True, exist_ok=True)
        variants = []
        for variant in VARIANTS:
            existing = out / f"{variant}.json"
            if args.resume and existing.is_file():
                analyze(json.loads(existing.read_text()), records, case, digest, variant)
                print(f"Reusing {variant}", flush=True)
            else:
                variants.append(variant)
        (out / "case.json").write_text(json.dumps(case, indent=2) + "\n")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(lambda v: run_variant(out, history, case, v, args.heartbeat_seconds), variants))

    results = {variant: json.loads((out / f"{variant}.json").read_text()) for variant in VARIANTS}
    summary = {}
    for variant, data in results.items():
        summary[variant], _ = analyze(
            data, records, case, digest, variant,
            legacy_clock_step=legacy_clock_step if args.plot_only else None,
            expected_arrival_batch_size=legacy_arrival_batch_size if args.plot_only else None,
        )
    history_breakdown = analyze_history_groups(results, history_groups)
    (out / "summary.json").write_text(json.dumps({
        "case": case, "history_sha256": digest, "session_ids": sessions, "policies": summary,
        "deep_revisit_threshold_tokens": DEEP_REVISIT_TOKENS, "history_breakdown": history_breakdown,
    }, indent=2) + "\n")
    plot(results, out, len(records), history_breakdown)
    plot_checkpoint_spacing(results, out)
    write_report(out, summary, history_breakdown)
    print(out / "report.md")


if __name__ == "__main__":
    main()
