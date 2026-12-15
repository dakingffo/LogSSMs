from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np


def plot_online_decomposition(out, summary, history_breakdown, variants, deep_revisit_tokens):
    from matplotlib import pyplot as plt

    fig, (totals_ax, depth_ax) = plt.subplots(
        1, 2, figsize=(11.8, 4.15), gridspec_kw={"width_ratios": (1, 1.2)},
    )
    fig.subplots_adjust(left=0.125, right=0.98, bottom=0.14, top=0.79, wspace=0.44)
    variants = list(variants.items())
    depth_k, remainder = divmod(deep_revisit_tokens, 1024)
    threshold = f"{deep_revisit_tokens:,}" if remainder else f"{depth_k}k"
    groups = [(f"<{threshold}", history_breakdown["shallow_revisit"]),
              (f"≥{threshold}", history_breakdown["deep_revisit"])]
    totals = [summary[variant]["historical_recompute_tokens"] for variant, _ in variants]
    max_total = max(1, *totals) / 1000
    max_depth_total = max(
        1, *(group["policies"][variant]["historical_recompute"]
             for _, group in groups for variant, _ in variants),
    ) / 1000
    policy_handles = []
    additions = {2: r"Adaptive $A_c, p_{\mathrm{tail}}$", 3: r"Adaptive $k_t$"}

    with plt.rc_context({"hatch.linewidth": 0.45, "pdf.fonttype": 42}):
        for i, (variant, (label, color, _, _, hatch)) in enumerate(variants):
            style = dict(color=color, edgecolor="#222222", linewidth=0.55, hatch=hatch)
            total = totals[i] / 1000
            bar = totals_ax.barh(i, total, height=0.56, label=label, **style)
            policy_handles.append(bar)
            totals_ax.annotate(f"{total:.1f}", (total, i), xytext=(5, 0),
                               textcoords="offset points", va="center", fontsize=11)
            if i in additions:
                delta = (totals[i] - totals[i - 1]) / 1000
                change = f"{delta:+.1f}".replace("-", "−")
                totals_ax.text(max_total * 0.49, i, f"{additions[i]}  {change}k",
                               va="center", fontsize=10, color="#1B4F72", fontweight="bold")

            for center, (_, group) in enumerate(groups):
                y = center + (i - 1.5) * 0.19
                data = group["policies"][variant]
                state, kv = data["historical_state_gap"], data["historical_kv_gap"]
                total = data["historical_recompute"] / 1000
                if state is None:
                    depth_ax.barh(y, total, height=0.16, color="none", edgecolor=color, linestyle="--")
                else:
                    depth_ax.barh(y, state / 1000, height=0.16, **style)
                    depth_ax.barh(y, kv / 1000, left=state / 1000, height=0.16,
                                  facecolor="white", edgecolor=color, linewidth=0.8)
                depth_ax.annotate(f"{total:.1f}", (total, y), xytext=(5, 0),
                                   textcoords="offset points", va="center", fontsize=10)

        totals_ax.set(yticks=range(len(variants)), yticklabels=[style[0] for _, style in variants],
                      ylim=(len(variants) - 0.48, -0.52), xlim=(0, max_total * 1.14))
        depth_ax.set(yticks=range(len(groups)), ylim=(1.45, -0.45), xlim=(0, max_depth_total * 1.13),
                     yticklabels=[f"{label}\n($n={group['requests']}$)" for label, group in groups])
        totals_ax.set_title("(a) Cumulative historical recomputation", loc="left", fontsize=13, pad=10)
        depth_ax.set_title("(b) Recomputation by revisit depth", loc="left", fontsize=13, pad=10)
        for ax in (totals_ax, depth_ax):
            ax.set_xlabel("Historical recomputation (k tokens)", fontsize=12)
            ax.tick_params(labelsize=11)
            ax.tick_params(axis="y", length=0)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=0.25)
            for side in ("left", "right", "top"):
                ax.spines[side].set_visible(False)

        fig.legend(handles=policy_handles, loc="upper center", bbox_to_anchor=(0.34, 0.993),
                   ncols=4, frameon=False, fontsize=11, handlelength=1.4, columnspacing=1.3)
        fig.legend(handles=[
            Patch(facecolor="#555555", edgecolor="#222222", label="State only"),
            Patch(facecolor="white", edgecolor="#555555", label="KV + State"),
        ], loc="upper center", bbox_to_anchor=(0.785, 0.993),
            ncols=2, frameon=False, fontsize=11, handlelength=1.4, columnspacing=1.3)

        for suffix in ("pdf", "png"):
            fig.savefig(out / f"appendix_online_decomposition.{suffix}", dpi=300)
    plt.close(fig)


def plot_revisit_breakdown(fig, cell, history_breakdown, variants, deep_revisit_tokens):
    layout = cell.subgridspec(1, 2, width_ratios=(3.5, 1.55), wspace=0.08)
    ax = fig.add_subplot(layout[0])
    values = fig.add_subplot(layout[1], sharey=ax)
    depth_k, remainder = divmod(deep_revisit_tokens, 1024)
    threshold = f"{deep_revisit_tokens:,}" if remainder else f"{depth_k}k"
    groups = [(f"<{threshold} tokens", history_breakdown["shallow_revisit"]),
              (f"≥{threshold} tokens", history_breakdown["deep_revisit"])]
    max_total = 1.0
    for center, (_, group) in enumerate(groups):
        for i, (variant, (_, color, _, _, hatch)) in enumerate(variants.items()):
            y = center + (i - 1) * 0.25
            data = group["policies"][variant]
            total = data["historical_recompute"] / 1000
            max_total = max(max_total, total)
            state = data["historical_state_gap"]
            kv = data["historical_kv_gap"]
            if state is None:
                ax.barh(y, total, height=0.21, color="none", edgecolor=color, linestyle="--")
            else:
                ax.barh(y, state / 1000, height=0.21, color=color,
                        edgecolor="#222222", linewidth=0.55, hatch=hatch)
                ax.barh(y, kv / 1000, left=state / 1000, height=0.21,
                        facecolor="white", edgecolor=color, linewidth=0.75)
            ax.annotate(f"{total:.1f}", (total, y), xytext=(4, 0), textcoords="offset points",
                        va="center", color=color, fontsize=11)
            for x, count in zip((0.23, 0.78), (state, kv), strict=True):
                values.text(x, y, f"{count / 1000:.2f}" if count is not None else "—",
                            transform=values.get_yaxis_transform(), ha="center", va="center",
                            color=color, fontsize=12.5, fontweight="bold")
    for x, label in ((0.23, "■ State only"), (0.78, "□ KV + State")):
        values.text(x, 1.03, label, transform=values.transAxes, ha="center", va="bottom", fontsize=10.5)
    values.set_axis_off()

    ax.set(xlabel="Historical recomputation (k tokens)", xlim=(0, max_total * 1.15),
           yticks=range(len(groups)), ylim=(len(groups) - 0.53, -0.47),
           yticklabels=[f"{label}\n($n={group['requests']}$)" for label, group in groups])
    ax.set_title("(b) Recomputation by revisit depth", loc="left", fontsize=13, pad=8)
    ax.tick_params(labelsize=11)
    ax.xaxis.label.set_size(12)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(axis="y", length=0)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    legend = [
        Patch(facecolor=color, edgecolor="#222222", linewidth=0.55, hatch=hatch, label=label.removeprefix("LogState "))
        for label, color, _, _, hatch in variants.values()
    ]
    box = cell.get_position(fig)
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=((box.x0 + box.x1) / 2, box.y1 + 0.035),
               ncols=len(legend), fontsize=11, handlelength=1.4, handletextpad=0.5,
               columnspacing=1.1, frameon=False)


def plot_revisit_density(fig, rows, history_groups, variants):
    uids = sorted(history_groups, key=lambda uid: rows["default"][uid]["admission_index"])
    layout = fig.add_gridspec(1, 4, width_ratios=(1, 1, 1, 0.08), wspace=0.15,
                              left=0.068, right=0.935, bottom=0.14, top=0.84)
    axes = [fig.add_subplot(layout[0])]
    axes.extend(fig.add_subplot(layout[i], sharex=axes[0], sharey=axes[0]) for i in (1, 2))

    requests_per_column = 16
    max_recompute = max(rows[variant][uid]["historical_recompute"] for variant in variants for uid in uids)
    buckets = max_recompute // 1000 + 1
    edges = np.r_[np.arange(0, len(uids), requests_per_column), len(uids)] + 0.5
    norm = LogNorm(vmin=1, vmax=requests_per_column)
    colors = [ListedColormap(colormaps[name](np.linspace(0.33, 0.95, 256)))
              for name in ("Blues", "Oranges", "Greys")]
    has_unknown = False
    tick_step = 64 * max(1, (len(uids) + 255) // 256)
    for ax, (variant, (label, color, _, _, _)) in zip(axes, variants.items(), strict=True):
        counts = np.zeros((buckets, len(edges) - 1), dtype=np.int32)
        state = np.zeros_like(counts)
        total = np.zeros_like(counts)
        for index, uid in enumerate(uids):
            row = rows[variant][uid]
            cost = row["historical_recompute"]
            key = (cost // 1000, index // requests_per_column)
            counts[key] += 1
            total[key] += cost
            if row["historical_state_gap"] is not None:
                state[key] += row["historical_state_gap"]
        known = rows[variant][uids[0]]["historical_state_gap"] is not None
        has_unknown |= not known
        for bucket, column in zip(*np.nonzero(counts), strict=True):
            left, right = edges[column:column + 2]
            count = norm(counts[bucket, column])
            cost = total[bucket, column]
            if not known or not cost:
                ax.add_patch(Rectangle((left, bucket), right - left, 1,
                                       facecolor=colors[2](count), linewidth=0))
                continue
            state_share = state[bucket, column] / cost
            split = left + (right - left) * state_share
            for start, end, cmap in ((left, split, colors[0]), (split, right, colors[1])):
                if end > start:
                    ax.add_patch(Rectangle((start, bucket), end - start, 1,
                                           facecolor=cmap(count), linewidth=0))
        ax.set(xlim=(0.5, len(uids) + 0.5), ylim=(0, buckets))
        ax.set_title(label, color=color)
        if buckets > 8:
            ax.set_yscale("function", functions=(
                lambda y: np.where(y <= 8, y, 8 + (y - 8) / 5),
                lambda y: np.where(y <= 8, y, 8 + (y - 8) * 5),
            ))
            ax.set_yticks(sorted({y for y in (0, 2, 4, 6, 8, 16, 32, 48, 64, buckets) if y <= buckets}))
            ax.axhline(8, color="#8492a1", linewidth=0.7, linestyle="--")
        inner_ticks = range(tick_step, len(uids) - tick_step // 2 + 1, tick_step)
        ax.set_xticks(sorted({1, len(uids), *inner_ticks}))
        ax.grid(axis="y", alpha=0.20)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Historical recomputation (k tokens)")
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    color_axes = layout[3].subgridspec(1, 2, wspace=0.16)
    for i, cmap in enumerate(colors[:2]):
        cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap),
                            cax=fig.add_subplot(color_axes[i]), ticks=[1, 2, 4, 8, 16] if i else [])
        cbar.ax.minorticks_off()
        if i:
            cbar.ax.set_yticklabels([1, 2, 4, 8, 16], fontsize=10)
            cbar.set_label("Requests per cell", fontsize=10)
    legend = [Patch(facecolor=colors[0](0.70), label="State miss (KV hit)"),
              Patch(facecolor=colors[1](0.70), label="KV + State miss")]
    if has_unknown:
        legend.append(Patch(facecolor=colors[2](0.70), label="Breakdown unavailable"))
    fig.legend(handles=legend, loc="upper center", ncols=len(legend), fontsize=11, frameon=False)
    fig.supxlabel("Revisit requests", fontsize=11)
