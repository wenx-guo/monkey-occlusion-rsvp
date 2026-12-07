"""Per-session histograms and session-averaged histogram/KDE summaries."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from utils import set_plot_font
from . import selectivity_index

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"V4": "#636f81", "TEO1": "#a71b16", "TEO2": "#f8372e"}
SERIES = {
    "V4": (("M1", "V4", "#636f81"), ("M2", "V4", "#9aa3b1")),
    "TEO": (("M1", "TEO1", "#a71b16"), ("M2", "TEO2", "#f8372e")),
}
XLABELS = {
    "face": "face selectivity index",
    "animacy": "animate/inanimate\nselectivity index",
}


def distributions(values, bins, grid, bandwidth):
    histogram = np.histogram(values, bins=bins, density=True)[0]
    # Reflect the Gaussian kernels at the metric's -1/+1 boundaries.
    density = np.zeros(len(grid))
    for centers in (values, -2 - values, 2 - values):
        density += (
            norm.pdf((grid[:, None] - centers[None, :]) / bandwidth).mean(axis=1)
            / bandwidth
        )
    density /= np.trapezoid(density, grid)
    return histogram, density


def save(fig, output, name, file_format="pdf"):
    fig.savefig(output / (name + "." + file_format), dpi=300)
    plt.close(fig)


def make_plots(neurons, results_dir, output_dir, *, contrasts=("face",), file_format="pdf"):
    contrasts = tuple(dict.fromkeys(contrasts))
    if not contrasts or any(contrast not in XLABELS for contrast in contrasts):
        raise ValueError("Select face and/or animacy contrasts")
    # Require the baseline measurements used to compute signed net responses.
    if not {"baseline_positive_hz", "baseline_negative_hz"}.issubset(neurons.columns):
        raise ValueError(
            "Selectivity tables must contain the Issa-protocol response measurements."
        )
    neurons = neurons.copy()
    index, denominator, tolerance, near_zero = selectivity_index(
        neurons.mu_positive_hz,
        neurons.mu_negative_hz,
        neurons.baseline_positive_hz,
        neurons.baseline_negative_hz,
    )
    neurons["selectivity_index"] = index
    neurons["denominator_hz"] = denominator
    neurons["denominator_tolerance_hz"] = tolerance
    neurons["denominator_near_zero"] = near_zero
    neurons.to_csv(results_dir / "neuron_selectivity.csv", index=False)
    print(
        "Excluded {} numerically zero response denominators across neuron/contrast rows".format(
            near_zero.sum()
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    session_dir = output_dir / "sessions"
    session_dir.mkdir(exist_ok=True)
    set_plot_font()
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "svg.fonttype": "none",
        }
    )
    supports = {}
    for contrast in ("face", "animacy"):
        values = (
            neurons[neurons.contrast == contrast].selectivity_index.dropna().to_numpy()
        )
        # A common Scott bandwidth per index makes session curves comparable;
        # keep a 0.1 floor for small or constant samples.
        bandwidth = (
            max(0.1, values.std(ddof=1) * len(values) ** (-0.2))
            if len(values) > 1
            else 0.1
        )
        supports[contrast] = np.linspace(-1, 1, 21), np.linspace(-1, 1, 501), bandwidth
    keys = ["monkey", "session", "roi", "analysis_roi", "contrast"]
    rows = []
    counts = []
    for key, group in neurons.groupby(keys, sort=True):
        values = group.selectivity_index.dropna().to_numpy()
        meta = dict(zip(keys, key))
        counts.append(
            dict(
                meta,
                neurons=len(group),
                defined_neurons=len(values),
                undefined_denominators=int(group.denominator_near_zero.sum()),
            )
        )
        if not len(values):
            continue
        bins, grid, bandwidth = supports[meta["contrast"]]
        histogram, density = distributions(values, bins, grid, bandwidth)
        for method, x, y in (
            ("histogram", (bins[:-1] + bins[1:]) / 2, histogram),
            ("kde", grid, density),
        ):
            rows.extend(
                dict(meta, method=method, index_value=position, density=value)
                for position, value in zip(x, y)
            )
    pd.DataFrame(counts).to_csv(results_dir / "session_counts.csv", index=False)
    columns = keys + ["method", "index_value", "density"]
    curves = pd.DataFrame(rows, columns=columns).astype(
        {"index_value": float, "density": float}
    )
    curves.to_csv(results_dir / "session_distributions.csv", index=False)
    if curves.empty:
        raise ValueError(
            "No defined selectivity indices; no density figures can be drawn. "
            "See neuron_selectivity.csv and session_counts.csv for exclusion details."
        )
    missing = set(contrasts) - set(curves.contrast)
    if missing:
        raise ValueError(f"No defined selectivity indices for: {', '.join(sorted(missing))}")
    summary = (
        curves.groupby(["monkey", "analysis_roi", "contrast", "method", "index_value"])
        .density.agg(["mean", "std", "count"])
        .reset_index()
    )
    summary = summary.rename(columns={"mean": "mean_density", "count": "sessions"})
    summary["sem_density"] = summary["std"] / np.sqrt(summary.sessions)
    summary = summary.drop(columns="std")
    summary.to_csv(results_dir / "distribution_summary.csv", index=False)

    # One normalized histogram for each recording session, overlaying its regions.
    for monkey, session in neurons.groupby(["monkey", "session"], sort=True).groups:
        fig, axes_grid = plt.subplots(
            1, len(contrasts), figsize=(2.1 * len(contrasts), 2.45), sharey=True,
            squeeze=False,
        )
        axes = axes_grid[0]
        fig.subplots_adjust(left=0.13, right=0.98, bottom=0.28, top=0.82, wspace=0.25)
        fig.suptitle("{} · {}".format(monkey, session), fontsize=9)
        for ax, contrast in zip(axes, contrasts):
            bins = supports[contrast][0]
            part = curves[
                (curves.monkey == monkey)
                & (curves.session == session)
                & (curves.contrast == contrast)
                & (curves.method == "histogram")
            ]
            for roi, curve in part.groupby("analysis_roi", sort=False):
                curve = curve.sort_values("index_value")
                ax.stairs(curve.density, bins, color=COLORS[roi], lw=1, label=roi)
            ax.set(xlim=(-1, 1), xticks=(-1, 0, 1), xlabel=XLABELS[contrast])
            ax.axvline(0, color=".75", ls=":", lw=0.5, zorder=0)
            ax.tick_params(labelsize=6, width=0.6)
        axes[0].set_ylabel("probability density")
        axes[0].set_ylim(bottom=0)
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            axes[0].legend(handles, labels, frameon=False, fontsize=6)
        save(fig, session_dir, "{}_{}_histogram".format(monkey, session), file_format)

    # Equal session weights: summary distributions do not pool neurons across sessions.
    for contrast in contrasts:
        fig = plt.figure(figsize=(7.08, 2.6))
        grid = fig.add_gridspec(
            1,
            5,
            width_ratios=(1, 1, 0.1, 1, 1),
            left=0.07,
            right=0.985,
            bottom=0.26,
            top=0.84,
            wspace=0.22,
        )
        axes = []
        for column, (region, method) in zip(
            (0, 1, 3, 4),
            (("V4", "histogram"), ("V4", "kde"), ("TEO", "histogram"), ("TEO", "kde")),
        ):
            ax = fig.add_subplot(grid[column], sharey=axes[0] if axes else None)
            axes.append(ax)
            bins = supports[contrast][0]
            part = summary[(summary.contrast == contrast) & (summary.method == method)]
            for monkey, roi, color in SERIES[region]:
                curve = part[(part.monkey == monkey) & (part.analysis_roi == roi)]
                if curve.empty:
                    continue
                curve = curve.sort_values("index_value")
                x = curve.index_value.to_numpy()
                mean, sem = curve.mean_density.to_numpy(), curve.sem_density.to_numpy()
                label = "{} ({})".format(roi, monkey)
                if method == "histogram":
                    ax.stairs(mean, bins, color=color, lw=1, label=label)
                    ax.fill_between(
                        bins,
                        np.r_[np.maximum(0, mean - sem), max(0, mean[-1] - sem[-1])],
                        np.r_[mean + sem, mean[-1] + sem[-1]],
                        step="post",
                        color=color,
                        alpha=0.15,
                        linewidth=0,
                    )
                else:
                    ax.plot(x, mean, color=color, lw=1, label=label)
                    ax.fill_between(
                        x,
                        np.maximum(0, mean - sem),
                        mean + sem,
                        color=color,
                        alpha=0.15,
                        linewidth=0,
                    )
            ax.set(xlim=(-1, 1), xticks=(-1, 0, 1), xlabel=XLABELS[contrast])
            ax.set_title("histogram" if method == "histogram" else "Gaussian KDE")
            ax.axvline(0, color=".75", ls=":", lw=0.5, zorder=0)
            ax.tick_params(labelsize=6, width=0.6, labelleft=len(axes) == 1)
        axes[0].set_ylabel("probability density")
        axes[0].set_ylim(bottom=0)
        for region, left, right in (
            ("V4", axes[0], axes[1]),
            ("TEO", axes[2], axes[3]),
        ):
            center = (left.get_position().x0 + right.get_position().x1) / 2
            fig.text(center, 0.94, region, ha="center", fontsize=9)
            handles, labels = left.get_legend_handles_labels()
            if handles:
                left.legend(handles, labels, frameon=False, fontsize=6)
        save(fig, output_dir, "selectivity_" + contrast, file_format)
    print("Saved selectivity figures to {}".format(output_dir))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path, default=ROOT / "output/selectivity_analysis"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "figures/selectivity_analysis"
    )
    parser.add_argument(
        "--contrast", dest="contrasts", nargs="+", choices=("face", "animacy"),
        default=["face"], help="Selectivity figures to plot (default: face)",
    )
    parser.add_argument("--format", choices=("pdf", "svg", "png"), default="pdf")
    args = parser.parse_args()
    neurons = pd.read_csv(
        args.results_dir / "neuron_selectivity.csv", dtype={"session": str}
    )
    make_plots(
        neurons, args.results_dir, args.output_dir,
        contrasts=args.contrasts, file_format=args.format,
    )


if __name__ == "__main__":
    main()
