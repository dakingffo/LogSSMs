"""Plot single-layer numerical stability curves for GDN and Mamba-2."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_JSON = RESULTS_DIR / "results.json"

COLORS = {
    "FP32": "#1F5A99",  # deep blue
    "BF16": "#D95F02",  # warm orange
    "FP16": "#1B9E77",  # teal green
}

DTYPE_ORDER = ("FP32", "BF16", "FP16")
LENGTH_TICKS = [64, 512, 2048, 8192]
LENGTH_LABELS = ["64", "512", "2K", "8K"]


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_operator(rows: list[dict], operator: str, title: str, stem: str, ylim: tuple[float, float]) -> None:
    op_rows = [r for r in rows if r["operator"] == operator]

    fig, ax = plt.subplots(figsize=(5.6, 4.0), dpi=300)

    for dtype in DTYPE_ORDER:
        sub = sorted((r for r in op_rows if r["state_dtype"] == dtype), key=lambda r: r["length"])
        xs = [r["length"] for r in sub]
        recon = [r["recon_state_rel_l2"] for r in sub]
        chunk512 = [r["chunked512_state_rel_l2"] for r in sub]
        parity = [r["recon_vs_prefill_rel_l2"] for r in sub]
        c = COLORS[dtype]

        # Give FP32 slightly wider stroke/marker so overlapping FP16 remains distinguishable.
        is_fp32 = dtype == "FP32"
        is_fp16 = dtype == "FP16"
        lw_solid = 2.6 if is_fp32 else (1.5 if is_fp16 else 2.0)
        ms_solid = 6.2 if is_fp32 else (4.2 if is_fp16 else 5.2)
        z_base = 3 if is_fp32 else (5 if is_fp16 else 4)

        # Solid: LogState ParallelConstructionKernel vs FP64 reference
        ax.plot(
            xs, recon, color=c, linestyle="-", marker="o", markersize=ms_solid,
            linewidth=lw_solid, alpha=0.95, zorder=z_base,
        )
        # Dashed: Chunked-512 Prefill vs FP64 reference
        ax.plot(
            xs, chunk512, color=c, linestyle="--", marker="s", markersize=4.8,
            markerfacecolor="white", markeredgewidth=1.4,
            linewidth=1.5, alpha=0.9, zorder=z_base - 1,
        )
        # Dotted: Reconstruct vs Direct Prefill parity (same state dtype)
        ax.plot(
            xs, parity, color=c, linestyle=":", marker="^", markersize=4.8,
            linewidth=1.5, alpha=0.9, zorder=z_base - 2,
        )

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(LENGTH_TICKS)
    ax.set_xticklabels(LENGTH_LABELS)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(48, 11000)
    ax.set_ylim(*ylim)

    ax.grid(True, which="major", linestyle="-", linewidth=0.5, color="#D8DEE4", alpha=0.8)
    ax.grid(True, which="minor", axis="y", linestyle=":", linewidth=0.4, color="#E6EBF0", alpha=0.7)

    ax.set_xlabel("Context Length (tokens)")
    ax.set_ylabel("Relative $L_2$ State Error")
    ax.set_title(title, pad=36, fontweight="bold")

    # Place both compact legends cleanly above the axes so they never occlude curves.
    color_handles = [
        Line2D([0], [0], color=COLORS[d], lw=2.2, label=f"State: {d}")
        for d in DTYPE_ORDER
    ]
    style_handles = [
        Line2D([0], [0], color="#333333", lw=1.8, ls="-", marker="o", ms=4.8, label="Reconstruction"),
        Line2D([0], [0], color="#333333", lw=1.5, ls="--", marker="s", ms=4.4, mfc="white", mew=1.3, label="Prefill"),
        Line2D([0], [0], color="#333333", lw=1.4, ls=":", marker="^", ms=4.4, label="Recon vs. Prefill"),
    ]
    leg1 = ax.legend(
        handles=color_handles, loc="lower center", ncol=3, frameon=False,
        handlelength=1.8, columnspacing=1.4, bbox_to_anchor=(0.5, 1.11),
        borderaxespad=0.0,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=style_handles, loc="lower center", ncol=3, frameon=False,
        handlelength=1.9, columnspacing=1.2, bbox_to_anchor=(0.5, 1.01),
        borderaxespad=0.0, fontsize=8.5,
    )

    fig.tight_layout()
    for ext in ("pdf", "png"):
        out_path = RESULTS_DIR / f"{stem}.{ext}"
        fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)


def main() -> None:
    configure_style()
    rows = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    plot_operator(
        rows,
        operator="GDN",
        title="GDN",
        stem="gdn_numerical_stability",
        ylim=(2.5e-4, 8.0e-3),
    )
    plot_operator(
        rows,
        operator="Mamba2",
        title="Mamba-2",
        stem="mamba2_numerical_stability",
        ylim=(2.2e-4, 3.2e-3),
    )
    print("Generated plots in", RESULTS_DIR)


if __name__ == "__main__":
    main()
