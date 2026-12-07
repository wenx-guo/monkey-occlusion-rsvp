"""Scatter held-out tensor R²_full against nominal parameters for all ten models.

Each point shows the arithmetic mean of both coordinates across
sessions for one model and ROI. Each ROI's R² limits follow its model means.
Uses primary fits only, without refitting or statistical inference.
Saved counts include neural and temporal factor coefficients.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from . import _shared as shared
from .factorized_encoding import ALL_MODELS
from .factorized_encoding_model_performance import (
    LABELS,
    set_style,
    validate_primary_scores,
)

METRIC = "R2_full_tensor"
ROI_COLORS = {"V4": "#636f81", "TEO1": "#a71b16", "TEO2": "#f8372e"}
MARKERS = dict(zip(ALL_MODELS, ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h")))


def plot_parameters(summary, output, formats, *, legend=True, ylim=None):
    # Three square plotting areas, with margins in inches for labels and legend.
    width = 7.08
    left, right, gap, bottom = 0.60, 0.12, 0.35, 0.60
    top = 0.15 + (0.55 if legend else 0)
    panel = (width - left - right - 2 * gap) / 3
    height = panel + bottom + top
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(width, height),
        sharex=True,
        sharey=ylim is not None,
        dpi=200,
    )
    fig.subplots_adjust(
        left=left / width,
        right=1 - right / width,
        bottom=bottom / height,
        top=1 - top / height,
        wspace=gap / panel,
    )
    for ax, roi in zip(axes, shared.ROI_ORDER):
        color = ROI_COLORS[roi]
        means = summary[summary.ROI == roi].set_index("model")
        for model in ALL_MODELS:
            ax.scatter(
                means.loc[model, "mean_nominal_n_params"],
                means.loc[model, "mean_R2_full_tensor"],
                marker=MARKERS[model],
                s=32,
                color=color,
                edgecolors="white",
                linewidths=0.5,
                zorder=3,
            )
        # ROI identity is part of the axis label; no figure or panel titles.
        ax.set_xlabel(f"{roi}\nModel parameters")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 4), useMathText=True)
        if ylim is None:
            low, high = means.mean_R2_full_tensor.min(), means.mean_R2_full_tensor.max()
            padding = 0.10 * max(high - low, 0.01)
            ax.set_ylim(low - padding, high + padding)
        else:
            ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.margins(x=0.08)
    axes[0].set_ylabel(LABELS[METRIC])
    if legend:
        handles = [
            Line2D(
                [],
                [],
                marker=MARKERS[model],
                linestyle="none",
                color="0.25",
                markersize=4,
                label=model,
            )
            for model in ALL_MODELS
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=5,
            frameon=False,
            bbox_to_anchor=(0.5, 1 - 0.04 / height),
            fontsize=7,
            columnspacing=1.5,
            handletextpad=0.4,
        )
    for file_format in dict.fromkeys(formats):
        # Avoid tight cropping so the exported canvas stays exactly 7.08 in wide.
        tag = (
            "_baseline-subtracted"
            if summary.variant.iloc[0] == "baseline-subtracted"
            else ""
        )
        fig.savefig(
            output / f"factorized_encoding_parameters_{METRIC}{tag}.{file_format}",
            format=file_format,
            bbox_inches=None,
        )
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=shared.ROOT / "output/factorized_encoding/models",
    )
    parser.add_argument(
        "--config", default=shared.DEFAULT_VARIANT,
        help="Response variant or full run directory name (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=shared.ROOT / "figures/fig5",
    )
    parser.add_argument(
        "--format",
        nargs="+",
        choices=("pdf", "svg"),
        default=["pdf"],
        help="One or both figure formats (default: pdf)",
    )
    parser.add_argument(
        "--legend",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show the model marker legend (default: on; --no-legend hides it)",
    )
    parser.add_argument(
        "--ylim",
        nargs=2,
        type=float,
        metavar=("LOW", "HIGH"),
        help="Common R² limits; default: zoom to each ROI's model means with 10%% padding",
    )
    args = parser.parse_args(argv)
    if args.ylim is not None and (
        not np.isfinite(args.ylim).all() or args.ylim[0] >= args.ylim[1]
    ):
        parser.error("--ylim requires two finite values with LOW < HIGH")
    selected = shared.select_configuration(args.input_dir, args.config)
    frame, _ = shared.load_completed_scores(selected)
    validate_primary_scores(frame)
    missing = set(shared.ROI_ORDER) - set(frame.ROI)
    if missing:
        raise ValueError(
            f"Missing ROI results for the three-column plot: {sorted(missing)}"
        )
    counts = frame.nominal_n_params.to_numpy(float)
    if not np.isfinite(counts).all() or np.any(counts <= 0):
        raise ValueError("Nominal parameter counts must be finite and positive")
    frame = frame[frame.ROI.isin(shared.ROI_ORDER)]
    summary = (
        frame.groupby(["ROI", "model"], sort=False)
        .agg(
            mean_nominal_n_params=("nominal_n_params", "mean"),
            mean_R2_full_tensor=(METRIC, "mean"),
            n_sessions=("session_uid", "nunique"),
        )
        .reset_index()
    )
    summary["variant"] = frame.variant.iloc[0]
    output = args.output_dir / selected.name
    output.mkdir(parents=True, exist_ok=True)
    set_style()
    plt.rcParams.update({"svg.fonttype": "none", "savefig.bbox": None})
    plot_parameters(summary, output, args.format, legend=args.legend, ylim=args.ylim)
    frame.drop(columns="_metadata").to_csv(
        output / "parameter_performance_session_scores.csv",
        index=False,
    )
    summary.to_csv(output / "parameter_performance_model_means.csv", index=False)
    print(f"Parameter-performance figures and tables: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
