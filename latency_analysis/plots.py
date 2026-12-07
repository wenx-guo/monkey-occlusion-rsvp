"""Three-panel latency figures; replot saved tables without loading spikes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from utils import set_plot_font
from .core import THRESHOLDS

ROOT = Path(__file__).resolve().parents[1]
GROUPS = (("M1", "V4"), ("M1", "TEO"), ("M2", "V4"), ("M2", "TEO"))
COLORS = ("#636f81", "#a71b16", "#929baa", "#f8372e")


def make_plots(
    curves, sessions, deltas, kernel_name, output_dir,
    *, thresholds=(0.5,), file_format="pdf",
):
    thresholds = tuple(dict.fromkeys(thresholds))
    for fraction in thresholds:
        if not np.isclose(sessions.threshold, fraction).any():
            raise ValueError(f"No saved latency results for threshold {fraction:g}")
    output_dir.mkdir(parents=True, exist_ok=True)
    set_plot_font()
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "svg.fonttype": "none",
        }
    )
    for fraction in thresholds:
        fig = plt.figure(figsize=(7.08, 2.45))
        grid = fig.add_gridspec(
            1,
            3,
            width_ratios=[1.3, 1.3, 0.8],
            left=0.075,
            right=0.985,
            bottom=0.24,
            top=0.87,
            wspace=0.55,
        )
        middle = grid[1].subgridspec(1, 2, wspace=0.12)
        population_ax = fig.add_subplot(grid[0])
        m1_ax = fig.add_subplot(middle[0])
        m2_ax = fig.add_subplot(middle[1], sharey=m1_ax)
        delta_ax = fig.add_subplot(grid[2])
        population_ax.set_title("population spike density", pad=7)
        delta_ax.set_title("TEO − V4 latency", pad=7)
        middle_bounds = grid[1].get_position(fig)
        fig.text(
            (middle_bounds.x0 + middle_bounds.x1) / 2,
            0.91,
            "neuron response latency",
            ha="center",
            fontsize=8,
        )
        for ax in (population_ax, m1_ax, m2_ax, delta_ax):
            ax.tick_params(width=0.6, length=3, labelsize=6)

        ax = population_ax
        ax.axvspan(0, 250, color=".7", alpha=0.2, linewidth=0, zorder=0)
        for (monkey, roi), color in zip(GROUPS, COLORS):
            part = curves[(curves.monkey == monkey) & (curves.roi == roi)]
            wide = part.pivot(
                index="session", columns="time_ms", values="normalized_rate"
            )
            if wide.empty or not wide.notna().any().any():
                continue
            label = "{} {}".format(
                monkey, "V4" if roi == "V4" else {"M1": "TEO1", "M2": "TEO2"}[monkey]
            )
            ax.plot(wide.columns, wide.median(), color=color, lw=1, label=label)
        ax.axvline(0, color=".65", lw=0.6, ls=":", zorder=0)
        ax.axhline(0, color=".85", lw=0.5, zorder=0)
        ax.set(
            xlim=(-75, 250),
            xticks=(0, 100, 200),
            xlabel="time from stimulus onset [ms]",
            ylabel="normalized firing rate",
        )
        ax.legend(
            frameon=False,
            fontsize=5.5,
            loc="upper left",
            ncol=2,
            handlelength=1.6,
            columnspacing=0.8,
        )

        part = sessions[sessions.threshold == fraction]
        for ax, monkey, teo_label in ((m1_ax, "M1", "TEO1"), (m2_ax, "M2", "TEO2")):
            paired = part[part.monkey == monkey].pivot(
                index="session", columns="roi", values="latency_ms"
            )
            paired = paired.reindex(columns=["V4", "TEO"])
            jitter = (
                np.linspace(-0.09, 0.09, len(paired))
                if len(paired) > 1
                else np.zeros(len(paired))
            )
            for values, offset in zip(paired.to_numpy(), jitter):
                ax.plot(np.arange(2) + offset, values, color=".8", lw=0.5, zorder=1)
            for i, roi in enumerate(("V4", "TEO")):
                values = paired[roi].dropna()
                color = COLORS[GROUPS.index((monkey, roi))]
                ax.scatter(
                    i + jitter,
                    paired[roi],
                    color=color,
                    s=12,
                    edgecolors="white",
                    linewidths=0.4,
                    zorder=2,
                )
                if len(values):
                    ax.plot(
                        [i - 0.2, i + 0.2],
                        [values.median()] * 2,
                        color="black",
                        lw=1.2,
                        zorder=3,
                    )
            ax.set(
                xticks=(0, 1),
                xticklabels=("V4", teo_label),
                xlim=(-0.5, 1.5),
                xlabel=monkey,
            )
        m1_ax.set_ylabel("session median latency [ms]")
        m1_ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        m2_ax.tick_params(axis="y", left=False, labelleft=False)
        m2_ax.spines["left"].set_visible(False)
        values = part.latency_ms.dropna()
        if len(values):
            lo, hi = values.min(), values.max()
            margin = max(5, 0.1 * (hi - lo))
            m1_ax.set_ylim(lo - margin, hi + margin)

        ax = delta_ax
        part = deltas[deltas.threshold == fraction]
        for x, monkey, color in ((0, "M1", COLORS[1]), (1, "M2", COLORS[3])):
            values = part[part.monkey == monkey].delta_ms.dropna()
            jitter = (
                np.linspace(-0.1, 0.1, len(values))
                if len(values) > 1
                else np.zeros(len(values))
            )
            ax.scatter(
                x + jitter,
                values,
                color=color,
                s=14,
                edgecolors="white",
                linewidths=0.4,
                zorder=2,
            )
            if len(values):
                ax.plot(
                    [x - 0.2, x + 0.2], [values.median()] * 2, color="black", lw=1.2
                )
                ax.plot([x, x], values.quantile([0.25, 0.75]), color="black", lw=1.2)
        ax.axhline(0, color=".65", ls="--", lw=0.6, zorder=0)
        ax.set(
            xticks=(0, 1),
            xticklabels=("M1", "M2"),
            xlim=(-0.5, 1.5),
            ylabel="paired latency difference [ms]",
        )
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        values = part.delta_ms.dropna()
        if len(values):
            lo, hi = values.min(), values.max()
            margin = max(5, 0.1 * (hi - lo))
            ax.set_ylim(lo - margin, hi + margin)
        name = "latency_{}_{}pct".format(kernel_name, int(100 * fraction))
        fig.savefig(output_dir / (name + "." + file_format), dpi=300)
        plt.close(fig)
    print("Saved figures to {}".format(output_dir))

    for fraction in thresholds:
        latency = (
            sessions[sessions.threshold == fraction]
            .groupby(["roi", "monkey"]).latency_ms.median()
            .unstack("monkey")
            .reindex(index=["V4", "TEO"], columns=["M1", "M2"])
        )
        # Take the median of paired session differences, as in the delay panel.
        delay = (
            deltas[deltas.threshold == fraction]
            .groupby("monkey").delta_ms.median()
            .reindex(["M1", "M2"])
        )
        print(f"\n{kernel_name}, {fraction:.0%} threshold")
        for roi in ("V4", "TEO"):
            print(
                f"{roi} median across sessions (M1 vs M2): "
                f"{latency.loc[roi, 'M1']:.1f} vs "
                f"{latency.loc[roi, 'M2']:.1f} ms"
            )
        print(
            "Median paired TEO−V4 delay (M1 vs M2): "
            f"{delay['M1']:.1f} vs {delay['M2']:.1f} ms"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=ROOT / "output/latency_analysis"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "figures/latency_analysis"
    )
    parser.add_argument("--kernel", choices=("causal", "gaussian"), default="causal")
    parser.add_argument(
        "--threshold", dest="thresholds", type=float, nargs="+",
        choices=THRESHOLDS, default=[0.5],
        help="Fractions of baseline-to-peak amplitude (default: 0.5)",
    )
    parser.add_argument("--format", choices=("pdf", "svg", "png"), default="pdf")
    args = parser.parse_args()
    tables = [
        pd.read_csv(
            args.results_dir / args.kernel / (name + ".csv"), dtype={"session": str}
        )
        for name in ("population_curves", "session_latencies", "paired_deltas")
    ]
    make_plots(
        *tables, args.kernel, args.output_dir,
        thresholds=args.thresholds, file_format=args.format,
    )


if __name__ == "__main__":
    main()
