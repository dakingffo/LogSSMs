"""Aggregate multi-run Mean +/- Std and session-level Bootstrap 95% CI for multi-turn serving."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, stdev

from experiment.utils.metrics import (
    _SUMMARY_ENGINE_ORDER,
    _SUMMARY_ENGINE_STYLES,
    _quantile,
    _request_tpot_ms,
    _steady_state_window,
    _window_output_counts,
)

# Exact two-sided t_{0.975, df} critical values for small repeat counts n = df + 1.
_T_CRIT_95 = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
}
_RUN_DIR_RE = re.compile(r"^(?P<engine>[a-z0-9_-]+)-c(?P<c>[0-9]+)(?:-r(?P<rep>[0-9]+))?$")


def _engine_key(report: dict, fallback: str) -> str:
    raw = str(report.get("engine") or report.get("api") or fallback).lower()
    if raw in ("logstate", "logssms"):
        return "logssms"
    return raw


def _stream_key(record: dict):
    for field in ("tree_id", "session_id", "uid"):
        if record.get(field) is not None:
            return record[field]
    return record["uid"]


def _load_run_metrics(
    run_dir: Path,
    *,
    cold_start_s: float = 0.5,
    ttft_slo_ms: float = 250.0,
    tpot_slo_ms: float = 50.0,
) -> dict:
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    if report.get("status") != "complete":
        raise ValueError(f"Incomplete run: {run_dir}")
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    records = history["requests"]
    cutoff = report["stats"].get("steady_cutoff_quantile", 0.5)
    t0, window_end = _steady_state_window(records, cutoff)
    window_start = t0 + cold_start_s
    duration = window_end - window_start
    total_tokens, slo_tokens_list = _window_output_counts(
        records, window_start, window_end, (ttft_slo_ms,), tpot_limit_ms=tpot_slo_ms,
    )
    slo_tokens = slo_tokens_list[0]
    raw_tput = total_tokens / duration if duration > 0 else 0.0
    goodput = slo_tokens / duration if duration > 0 else 0.0
    attainment = 100.0 * slo_tokens / total_tokens if total_tokens > 0 else 0.0

    # Match experiment/multiturn/plot.py reusable history hit rate and latency stats.
    reusable_total = 0
    reusable_cached = 0
    ttfts_ms: list[float] = []
    tpots_ms: list[float] = []
    itls_ms: list[float] = []

    # Per-stream aggregates for session/tree-level bootstrap.
    per_stream: dict[object, dict] = defaultdict(lambda: {
        "total_tokens": 0,
        "slo_tokens": 0,
        "reusable_total": 0,
        "reusable_cached": 0,
        "ttfts_ms": [],
        "tpots_ms": [],
        "itls_ms": [],
    })

    for record in records:
        skey = _stream_key(record)
        bucket = per_stream[skey]
        tics = record["tics"]
        count = len(tics) - 3
        if count > 0:
            if tics[0] >= window_start:
                ttft_ms = (tics[1] - tics[0]) * 1000.0
                ttfts_ms.append(ttft_ms)
                bucket["ttfts_ms"].append(ttft_ms)
            if count > 1:
                tpot_ms = _request_tpot_ms(tics)
                tpots_ms.append(tpot_ms)
                bucket["tpots_ms"].append(tpot_ms)
                req_itls = [
                    (later - earlier) * 1000.0
                    for earlier, later in zip(tics[1:-3], tics[2:-2], strict=True)
                ]
                itls_ms.extend(req_itls)
                bucket["itls_ms"].extend(req_itls)

        if record.get("parent") is not None and record.get("expected_reusable_len", 0) > 0:
            reusable = int(record["expected_reusable_len"])
            cached = min(int(record["cached_tokens"]), reusable)
            reusable_total += reusable
            reusable_cached += cached
            bucket["reusable_total"] += reusable
            bucket["reusable_cached"] += cached

        if window_start <= tics[0] <= window_end:
            output_tics = tics[1:-2]
            w_toks = sum(ts <= window_end for ts in output_tics)
            if w_toks > 0:
                bucket["total_tokens"] += w_toks
                ttft_ms = (output_tics[0] - tics[0]) * 1000.0
                tpot_ms = _request_tpot_ms(tics)
                if ttft_ms <= ttft_slo_ms and tpot_ms <= tpot_slo_ms:
                    bucket["slo_tokens"] += w_toks

    ttfts_sorted = sorted(ttfts_ms)
    tpots_sorted = sorted(tpots_ms)
    itls_sorted = sorted(itls_ms)
    hit_rate = 100.0 * reusable_cached / reusable_total if reusable_total > 0 else 0.0

    return {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "engine": _engine_key(report, run_dir.name.split("-c")[0]),
        "concurrency": int(report["stats"]["concurrency"]),
        "manifest_sha256": report.get("manifest_sha256", ""),
        "window_s": duration,
        "metrics": {
            "raw_tput_tok_s": raw_tput,
            "goodput_tok_s": goodput,
            "slo_att_pct": attainment,
            "hit_rate_pct": hit_rate,
            "ttft_p50_ms": _quantile(ttfts_sorted, 0.5) if ttfts_sorted else 0.0,
            "ttft_p90_ms": _quantile(ttfts_sorted, 0.9) if ttfts_sorted else 0.0,
            "ttft_p99_ms": _quantile(ttfts_sorted, 0.99) if ttfts_sorted else 0.0,
            "tpot_p50_ms": _quantile(tpots_sorted, 0.5) if tpots_sorted else 0.0,
            "tpot_p90_ms": _quantile(tpots_sorted, 0.9) if tpots_sorted else 0.0,
            "itl_p99_ms": _quantile(itls_sorted, 0.99) if itls_sorted else 0.0,
        },
        "streams": list(per_stream.values()),
    }


def _bootstrap_stream_ci(
    streams: list[dict],
    window_s: float,
    *,
    num_resamples: int = 10000,
    seed: int = 0,
) -> dict[str, list[float]]:
    n = len(streams)
    if n < 2 or num_resamples <= 0:
        return {}
    rng = random.Random(seed)
    boot_goodput: list[float] = []
    boot_att: list[float] = []
    boot_hit: list[float] = []
    boot_ttft_p90: list[float] = []
    boot_tpot_p90: list[float] = []

    for _ in range(num_resamples):
        tot_tok = 0
        slo_tok = 0
        r_tot = 0
        r_hit = 0
        ttfts: list[float] = []
        tpots: list[float] = []
        for _ in range(n):
            s = streams[rng.randrange(n)]
            tot_tok += s["total_tokens"]
            slo_tok += s["slo_tokens"]
            r_tot += s["reusable_total"]
            r_hit += s["reusable_cached"]
            ttfts.extend(s["ttfts_ms"])
            tpots.extend(s["tpots_ms"])
        boot_goodput.append(slo_tok / window_s if window_s > 0 else 0.0)
        boot_att.append(100.0 * slo_tok / tot_tok if tot_tok > 0 else 0.0)
        boot_hit.append(100.0 * r_hit / r_tot if r_tot > 0 else 0.0)
        if ttfts:
            ttfts.sort()
            boot_ttft_p90.append(_quantile(ttfts, 0.9))
        if tpots:
            tpots.sort()
            boot_tpot_p90.append(_quantile(tpots, 0.9))

    def ci95(vals: list[float]) -> list[float]:
        if not vals:
            return [0.0, 0.0]
        vals.sort()
        lo = vals[int(0.025 * (len(vals) - 1))]
        hi = vals[int(0.975 * (len(vals) - 1))]
        return [lo, hi]

    return {
        "goodput_tok_s": ci95(boot_goodput),
        "slo_att_pct": ci95(boot_att),
        "hit_rate_pct": ci95(boot_hit),
        "ttft_p90_ms": ci95(boot_ttft_p90),
        "tpot_p90_ms": ci95(boot_tpot_p90),
    }


def _aggregate_repeats(runs: list[dict], *, bootstrap_resamples: int, seed: int) -> dict:
    metric_keys = list(runs[0]["metrics"].keys())
    stats: dict[str, dict] = {}
    n = len(runs)
    for key in metric_keys:
        vals = [r["metrics"][key] for r in runs]
        mu = mean(vals)
        sd = stdev(vals) if n > 1 else 0.0
        half_ci = (_T_CRIT_95.get(n - 1, 1.959964) * sd / math.sqrt(n)) if n > 1 else 0.0
        stats[key] = {
            "mean": mu,
            "std": sd,
            "t_ci95_half": half_ci,
            "values": vals,
        }
    # Bootstrap over independent streams from the primary (first sorted) run.
    primary = runs[0]
    boot_ci = _bootstrap_stream_ci(
        primary["streams"],
        primary["window_s"],
        num_resamples=bootstrap_resamples,
        seed=seed,
    )
    return {
        "n_runs": n,
        "run_names": [r["run_name"] for r in runs],
        "n_streams": len(primary["streams"]),
        "metrics": stats,
        "stream_bootstrap_ci95": boot_ci,
    }


def _format_cell(entry: dict, digits: int = 1, show_std: bool = True) -> str:
    mu = entry["mean"]
    sd = entry["std"]
    if show_std and len(entry["values"]) > 1:
        return f"{mu:.{digits}f} ± {sd:.{digits}f}"
    return f"{mu:.{digits}f}"


def _format_ci(bounds: list[float] | None, digits: int = 1) -> str:
    if not bounds:
        return "—"
    return f"[{bounds[0]:.{digits}f}, {bounds[1]:.{digits}f}]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory containing *-c{C}[-r{k}] runs")
    parser.add_argument("--out-dir", type=Path, help="Output directory (default: --results-dir)")
    parser.add_argument("--concurrencies", default="", help="Comma-separated concurrencies to include (default: all)")
    parser.add_argument("--cold-start-s", type=float, default=0.5)
    parser.add_argument("--ttft-slo-ms", type=float, default=250.0)
    parser.add_argument("--tpot-slo-ms", type=float, default=50.0)
    parser.add_argument("--bootstrap", type=int, default=10000, help="Session/tree bootstrap resamples (0 to disable)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    out_dir = args.out_dir or args.results_dir
    allowed_c = {int(x) for x in args.concurrencies.split(",") if x.strip()} if args.concurrencies else None

    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    fingerprints: dict[int, str] = {}
    for child in sorted(args.results_dir.iterdir()):
        if not child.is_dir():
            continue
        m = _RUN_DIR_RE.match(child.name)
        if not m:
            continue
        if not ((child / "report.json").is_file() and (child / "history.json").is_file()):
            continue
        run = _load_run_metrics(
            child,
            cold_start_s=args.cold_start_s,
            ttft_slo_ms=args.ttft_slo_ms,
            tpot_slo_ms=args.tpot_slo_ms,
        )
        c = run["concurrency"]
        if allowed_c is not None and c not in allowed_c:
            continue
        fp = run["manifest_sha256"]
        if fp and fingerprints.setdefault(c, fp) != fp:
            raise ValueError(f"Manifest mismatch at C={c}: {child}")
        grouped[(c, run["engine"])].append(run)

    if not grouped:
        raise SystemExit(f"No completed runs found under {args.results_dir}")

    rank = {eng: idx for idx, eng in enumerate(_SUMMARY_ENGINE_ORDER)}
    summary_rows: list[dict] = []
    md_lines = [
        "| C | Engine | n | Goodput (tok/s) | Stream Boot 95% CI | SLO Att. (%) | Hit Rate (%) | P90 TTFT (ms) | P90 TPOT (ms) | P99 ITL (ms) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex_lines = [
        r"\begin{tabular}{@{}rlrrrrrrrr@{}}",
        r"  \toprule",
        r"  $C$ & Engine & $n$ & Goodput (tok/s) & Boot 95\% CI & SLO Att. & Hit Rate & P90 TTFT & P90 TPOT & P99 ITL \\",
        r"  \midrule",
    ]

    concurrencies = sorted({c for c, _ in grouped})
    for c_idx, c in enumerate(concurrencies):
        if c_idx > 0:
            tex_lines.append(r"  \midrule")
        engines = sorted(
            [eng for cc, eng in grouped if cc == c],
            key=lambda e: (rank.get(e, len(rank)), e),
        )
        for eng in engines:
            agg = _aggregate_repeats(grouped[(c, eng)], bootstrap_resamples=args.bootstrap, seed=args.seed)
            label = _SUMMARY_ENGINE_STYLES.get(eng, (eng, "", ""))[0]
            m = agg["metrics"]
            b = agg["stream_bootstrap_ci95"]
            summary_rows.append({"concurrency": c, "engine": eng, "label": label, **agg})
            md_lines.append(
                f"| {c} | {label} | {agg['n_runs']} | {_format_cell(m['goodput_tok_s'], 1)} | "
                f"{_format_ci(b.get('goodput_tok_s'), 1)} | {_format_cell(m['slo_att_pct'], 1)} | "
                f"{_format_cell(m['hit_rate_pct'], 2)} | {_format_cell(m['ttft_p90_ms'], 1)} | "
                f"{_format_cell(m['tpot_p90_ms'], 1)} | {_format_cell(m['itl_p99_ms'], 1)} |"
            )
            tex_gp = _format_cell(m["goodput_tok_s"], 1).replace("±", r"$\pm$")
            tex_att = _format_cell(m["slo_att_pct"], 1).replace("±", r"$\pm$") + r"\%"
            tex_hit = _format_cell(m["hit_rate_pct"], 2).replace("±", r"$\pm$") + r"\%"
            tex_ttft = _format_cell(m["ttft_p90_ms"], 1).replace("±", r"$\pm$")
            tex_tpot = _format_cell(m["tpot_p90_ms"], 1).replace("±", r"$\pm$")
            tex_itl = _format_cell(m["itl_p99_ms"], 1).replace("±", r"$\pm$")
            tex_lines.append(
                f"  {c} & {label} & {agg['n_runs']} & {tex_gp} & {_format_ci(b.get('goodput_tok_s'), 1)} & "
                f"{tex_att} & {tex_hit} & {tex_ttft} & {tex_tpot} & {tex_itl} \\\\"
            )

    tex_lines.extend([r"  \bottomrule", r"\end{tabular}"])

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ci_summary.json").write_text(
        json.dumps({
            "results_dir": str(args.results_dir),
            "ttft_slo_ms": args.ttft_slo_ms,
            "tpot_slo_ms": args.tpot_slo_ms,
            "bootstrap_resamples": args.bootstrap,
            "seed": args.seed,
            "rows": summary_rows,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "ci_summary.md").write_text(md_text, encoding="utf-8")
    (out_dir / "ci_summary.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(md_text)
    print(f"Saved: {out_dir / 'ci_summary.json'}")
    print(f"Saved: {out_dir / 'ci_summary.md'}")
    print(f"Saved: {out_dir / 'ci_summary.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
