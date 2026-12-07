"""Session diagnostics and supplementary panels for the Gaussian GAT-matrix model."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from exp_info import ROI_ORDER, get_roi_map
from utils import set_plot_font
from ._shared import ROOT

set_plot_font()


def figure_axes(
    nrows,
    ncols,
    aspect=1,
    legend=True,
    *,
    top=0.35,
    bottom=0.32,
    row_gap=0.22,
    column_gap=0.48,
    left=0.48,
):
    """Derive height from panel height/width; margins and gaps are in inches."""
    width = 7.08
    right = 0.07
    column_gaps = np.broadcast_to(column_gap, ncols - 1)
    panel_width = (width - left - right - column_gaps.sum()) / ncols
    panel_height = panel_width * aspect
    top += 0.2 if legend else 0
    height = top + bottom + nrows * panel_height + (nrows - 1) * row_gap
    fig, axes = plt.subplots(nrows, ncols, squeeze=False, figsize=(width, height))
    fig.subplots_adjust(
        left=left / width,
        right=1 - right / width,
        bottom=bottom / height,
        top=1 - top / height,
        wspace=0,
        hspace=row_gap / panel_height,
    )
    for j in range(ncols):
        x = left + j * panel_width + column_gaps[:j].sum()
        for ax in axes[:, j]:
            position = ax.get_position()
            ax.set_position(
                [x / width, position.y0, panel_width / width, position.height]
            )
    return fig, axes


def plot_matrix(ax, time, matrix, vmin, vmax, cmap="plasma"):
    im = ax.imshow(
        matrix,
        origin="lower",
        aspect="equal",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=[time.min(), time.max(), time.min(), time.max()],
    )
    for t in (0, 250):
        if time.min() <= t <= time.max():
            color = "dimgray" if cmap == "RdBu_r" else "white"
            ax.axvline(t, color=color, linestyle="--", linewidth=0.5)
            ax.axhline(t, color=color, linestyle="--", linewidth=0.5)
    return im


def add_post_stimulus_fit_quality(fits, input_dir):
    fits = fits.copy()
    fits["r2_post"] = np.nan
    fits["rmse_post"] = np.nan
    for row in fits[fits.success].itertuples():
        with xr.open_dataset(input_dir / row.fit_file) as ds:
            post = ds.sel(time_1=slice(0, None), time_2=slice(0, None))
            empirical = post.empirical_symmetric.values
            predicted = post.predicted.values
        if empirical.size:
            sse = np.sum((empirical - predicted) ** 2)
            fits.loc[row.Index, "rmse_post"] = np.sqrt(sse / empirical.size)
            if np.ptp(empirical) > 0:
                sst = np.sum((empirical - empirical.mean()) ** 2)
                fits.loc[row.Index, "r2_post"] = 1 - sse / sst if sst > 0 else np.nan

    return fits


def summarize_restart_agreement(fits, input_dir, output_dir):
    records = []
    for row in fits.itertuples():
        n_starts, n_converged, n_near = row.n_starts, 0, 0
        best_objective = sigma_min = sigma_max = np.nan
        if row.success:
            with xr.open_dataset(input_dir / row.fit_file) as ds:
                objective = ds.restart_objective.values
                sigma = ds.restart_sigma_ms.values
                converged = ds.restart_success.values.astype(bool) & np.isfinite(
                    objective
                )
                n_starts, n_converged = objective.size, int(converged.sum())
                best_objective = objective[converged].min()
                near = converged & (objective <= 1.01 * best_objective)
                n_near = int(near.sum())
                sigma_min, sigma_max = sigma[near].min(), sigma[near].max()
        records.append(
            dict(
                monkey=row.monkey,
                session_date=row.session_date,
                roi=row.roi,
                roi_label=row.roi_label,
                component=row.component,
                fit_file=row.fit_file,
                n_starts=n_starts,
                n_converged=n_converged,
                n_near_optimal_1pct=n_near,
                best_objective=best_objective,
                sigma_near_optimal_min_ms=sigma_min,
                sigma_near_optimal_max_ms=sigma_max,
                sigma_near_optimal_range_ms=sigma_max - sigma_min,
                all_36_converged=n_starts == 36 and n_converged == 36,
                all_36_near_optimal=n_starts == 36 and n_near == 36,
            )
        )
    agreement = pd.DataFrame(records)
    agreement.to_csv(output_dir / "restart_agreement.csv", index=False)
    ranges = agreement.sigma_near_optimal_range_ms.dropna()
    counts = agreement.n_near_optimal_1pct
    q1, median, q3 = ranges.quantile([0.25, 0.5, 0.75])
    count_q1, count_median, count_q3 = counts.quantile([0.25, 0.5, 0.75])
    summary = dict(
        n_fits=len(agreement),
        n_fits_with_sigma_range=len(ranges),
        n_fits_36_starts=int((agreement.n_starts == 36).sum()),
        n_all_36_converged=int(agreement.all_36_converged.sum()),
        n_all_36_near_optimal=int(agreement.all_36_near_optimal.sum()),
        sigma_range_median_ms=median,
        sigma_range_q1_ms=q1,
        sigma_range_q3_ms=q3,
        sigma_range_iqr_ms=q3 - q1,
        sigma_range_max_ms=ranges.max(),
        n_near_optimal_median=count_median,
        n_near_optimal_q1=count_q1,
        n_near_optimal_q3=count_q3,
        n_near_optimal_min=counts.min(),
        n_near_optimal_max=counts.max(),
    )
    pd.DataFrame([summary]).to_csv(
        output_dir / "restart_agreement_summary.csv", index=False
    )
    print(
        f"Restart agreement: near-optimal = converged objective ≤ 1.01 × best; "
        f"{len(ranges)}/{len(agreement)} fits have defined σ ranges.\n"
        f"σ range: median {median:.3g} ms, IQR [{q1:.3g}, {q3:.3g}] ms "
        f"(width {q3 - q1:.3g} ms), maximum {ranges.max():.3g} ms.\n"
        f"Near-optimal restarts per fit: median {count_median:g}, "
        f"IQR [{count_q1:g}, {count_q3:g}], min–max {counts.min()}–{counts.max()}.\n"
        f"Of {summary['n_fits_36_starts']} fits with 36 starts: "
        f"all 36 converged in {summary['n_all_36_converged']}; "
        f"all 36 near-optimal in {summary['n_all_36_near_optimal']}."
    )


def plot_session_fits(fits, input_dir, output_dir, fmt="pdf", legend=True):
    directory = output_dir / "sessions"
    directory.mkdir(parents=True, exist_ok=True)
    for (monkey, date, component), group in fits.groupby(
        ["monkey", "session_date", "component"]
    ):
        rows = [
            group[group.roi == roi].iloc[0]
            for roi in ("V4", "TEO")
            if roi in group.roi.values
        ]
        datasets = [xr.load_dataset(input_dir / row.fit_file) for row in rows]
        vmin = min(
            min(ds.empirical_symmetric.min().item(), ds.predicted.min().item())
            for ds in datasets
        )
        vmax = max(
            max(ds.empirical_symmetric.max().item(), ds.predicted.max().item())
            for ds in datasets
        )
        residuals = [
            ds.empirical_symmetric.values - ds.predicted.values for ds in datasets
        ]
        residual_limit = max(
            1e-12, max(np.abs(residual).max() for residual in residuals)
        )
        fig, axes = figure_axes(
            len(rows),
            5,
            legend=legend,
            top=0.23,
            bottom=0.65,
            column_gap=0.4,
            left=0.92,
        )
        height = fig.get_figheight()
        if legend:
            fig.legend(
                handles=[
                    Line2D(
                        [], [], color="0.75", linewidth=0.5, label="converged restarts"
                    ),
                    Line2D(
                        [], [], color="black", linewidth=1, label="selected best fit"
                    ),
                ],
                loc="upper center",
                ncol=2,
                fontsize=6,
                frameon=False,
                bbox_to_anchor=(0.5, 1 - 0.01 / height),
                borderaxespad=0,
            )
        for i, (row, ds, residual) in enumerate(zip(rows, datasets, residuals)):
            time = ds.time_1.values
            accuracy_im = plot_matrix(
                axes[i, 0], time, ds.empirical_symmetric.values, vmin, vmax
            )
            plot_matrix(axes[i, 1], time, ds.predicted.values, vmin, vmax)
            residual_im = plot_matrix(
                axes[i, 2], time, residual, -residual_limit, residual_limit, "RdBu_r"
            )
            row_y = (axes[i, 0].get_position().y0 + axes[i, 0].get_position().y1) / 2
            fig.text(
                0.015,
                row_y,
                f"{row.roi_label}\n(R²={row.r2:.2f})",
                fontsize=7,
                ha="left",
                va="center",
            )
            axes[i, 0].set_ylabel("train time (ms)", fontsize=7, labelpad=2)
            for ax in axes[i, 1:3]:
                ax.tick_params(labelleft=False)
            if i == 0:
                for ax, title in zip(
                    axes[i],
                    (
                        "empirical",
                        "predicted",
                        "residual",
                        "temporal envelope",
                        "Gaussian kernel",
                    ),
                ):
                    ax.set_title(title, fontsize=7, pad=4)
            envelope_ax, kernel_ax = axes[i, 3], axes[i, 4]
            converged = ds.restart_success.values.astype(bool)
            envelope_ax.plot(
                time,
                ds.restart_envelope.values[converged].T,
                color="0.75",
                linewidth=0.4,
                alpha=0.7,
            )
            envelope_ax.plot(time, ds.envelope.values, color="black", linewidth=1)
            envelope_ax.axvspan(0, 250, color="lightgray", alpha=0.35)
            envelope_ax.set_xlim(time.min(), time.max())
            envelope_ax.set_ylabel(r"$a(t)$", fontsize=7, labelpad=2)
            lag = time - time[0]
            sigma = ds.restart_sigma_ms.values[converged]
            kernel_ax.plot(
                lag,
                np.exp(-(lag[:, None] ** 2) / (2 * sigma[None, :] ** 2)),
                color="0.75",
                linewidth=0.4,
                alpha=0.7,
            )
            kernel_ax.plot(lag, ds.kernel.values[0], color="black", linewidth=1)
            kernel_ax.text(
                0.96,
                0.95,
                f"σ={row.sigma_ms:.1f} ms",
                transform=kernel_ax.transAxes,
                ha="right",
                va="top",
                fontsize=6,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1),
            )
            kernel_ax.set_xlim(0, lag.max())
            kernel_ax.set_ylabel("similarity", fontsize=7, labelpad=2)
            kernel_ax.set_ylim(-0.02, 1.05)
            for ax in axes[i]:
                ax.set_box_aspect(1)
                ax.locator_params(axis="both", nbins=3)
                ax.tick_params(labelsize=6, length=2, width=0.5, pad=1)
            if i == len(rows) - 1:
                for ax in axes[i, :3]:
                    ax.set_xlabel("test time (ms)", fontsize=7, labelpad=2)
                envelope_ax.set_xlabel("time (ms)", fontsize=7, labelpad=2)
                kernel_ax.set_xlabel("|Δt| (ms)", fontsize=7, labelpad=2)

        # Dedicated horizontal colorbars leave all five plotting boxes equal.
        for im, first, last, label in (
            (accuracy_im, 0, 1, "accuracy"),
            (residual_im, 2, 2, "difference"),
        ):
            left = axes[-1, first].get_position().x0
            right = axes[-1, last].get_position().x1
            cax = fig.add_axes([left, 0.28 / height, right - left, 0.05 / height])
            cbar = fig.colorbar(
                im, cax=cax, orientation="horizontal", ticks=plt.MaxNLocator(3)
            )
            cbar.set_label(label, fontsize=7, labelpad=1)
            cbar.ax.tick_params(labelsize=6, length=2, width=0.5, pad=1)
        fig.savefig(directory / f"{monkey}_{date}_{component}.{fmt}")
        plt.close(fig)


def plot_paired_sigma(
    ax,
    data,
    column,
    left,
    right,
    labels,
    title,
    p_holm=None,
    colors=("C0", "C1"),
    show_n=True,
):
    paired = data.pivot(
        index=["monkey", "session_date"], columns=column, values="sigma_ms"
    )
    paired = paired.reindex(columns=[left, right]).dropna()
    offsets = (
        np.linspace(-0.06, 0.06, len(paired))
        if len(paired) > 1
        else np.zeros(len(paired))
    )
    for (_, values), offset in zip(paired.iterrows(), offsets):
        x = np.array([0, 1]) + offset
        ax.plot(x, values.to_numpy(), color="0.7", linewidth=0.6, zorder=1)
        ax.scatter(
            x,
            values.to_numpy(),
            c=colors,
            s=12,
            edgecolors="white",
            linewidths=0.4,
            zorder=2,
        )
    ax.set_xticks([0, 1], labels)
    ax.set_xlim(-0.3, 1.3)
    ax.margins(y=0.12)
    ax.set_ylabel("σ [ms]", fontsize=7)
    text = f"{title} (n={len(paired)})" if show_n else title
    if p_holm is not None and np.isfinite(p_holm):
        text += "\n" + rf"$p_{{\mathrm{{Holm}}}}={p_holm:.3g}$"
    ax.set_title(text, fontsize=7, pad=4)
    ax.tick_params(labelsize=7, length=2, width=0.5)


def plot_sigma_summaries(fits, input_dir, output_dir, fmt="pdf"):
    front_path, region_path = (
        input_dir / "front_back_stats.csv",
        input_dir / "region_stats.csv",
    )
    front_stats = pd.read_csv(front_path) if front_path.exists() else None
    region_stats = pd.read_csv(region_path) if region_path.exists() else None
    fig, axes = figure_axes(1, 3, aspect=0.8, legend=False)
    axes = axes[0]
    for ax, roi in zip(axes, ROI_ORDER):
        p = (
            front_stats.loc[front_stats.roi_label == roi, "p_holm"].iloc[0]
            if front_stats is not None
            else None
        )
        plot_paired_sigma(
            ax,
            fits[fits.roi_label == roi],
            "component",
            "front_dif_only",
            "back_dif_only",
            ["front", "back"],
            roi,
            p,
        )
    for ax in axes[1:]:
        ax.set_ylabel("")
    fig.savefig(output_dir / f"sigma_front_back.{fmt}")
    plt.close(fig)

    roi_colors = dict(zip(ROI_ORDER, ("#636f81", "#a71b16", "#f8372e")))
    fig, axes = figure_axes(
        1, 4, aspect=0.95, legend=False, top=0.38, column_gap=(0.4, 0.85, 0.4)
    )
    axes = axes[0]
    for i, monkey in enumerate(("M1", "M2")):
        center = (axes[2 * i].get_position().x0 + axes[2 * i + 1].get_position().x1) / 2
        fig.text(
            center,
            axes[2 * i].get_position().y1 + 0.25 / fig.get_figheight(),
            monkey,
            ha="center",
            va="bottom",
            fontsize=8,
        )
        for j, component in enumerate(("front_dif_only", "back_dif_only")):
            posterior = get_roi_map(monkey, "TEO")
            frame = fits[(fits.monkey == monkey) & (fits.component == component)]
            p = (
                region_stats.loc[
                    (region_stats.component == component)
                    & (region_stats.left == posterior),
                    "p_holm",
                ].iloc[0]
                if region_stats is not None
                else None
            )
            plot_paired_sigma(
                axes[2 * i + j],
                frame,
                "roi_label",
                "V4",
                posterior,
                ["V4", posterior],
                f"{component.split('_')[0]} object",
                p,
                colors=[roi_colors["V4"], roi_colors[posterior]],
                show_n=False,
            )
    fig.savefig(output_dir / f"sigma_regions.{fmt}")
    plt.close(fig)


def plot_fit_quality(fits, output_dir, legend=True, fmt="pdf"):
    fig, axes = figure_axes(1, 4, aspect=1.15, legend=legend, top=0.07, column_gap=0.64)
    axes = axes[0]
    metrics = ("r2", "r2_post", "rmse", "rmse_post")
    for ax, metric, label in zip(
        axes,
        metrics,
        (
            "R² (full window)",
            "R² (post-stimulus)",
            "RMSE (full window)",
            "RMSE (post-stimulus)",
        ),
    ):
        for i, roi in enumerate(ROI_ORDER):
            for j, component in enumerate(("front_dif_only", "back_dif_only")):
                values = fits[(fits.roi_label == roi) & (fits.component == component)][
                    metric
                ].dropna()
                offsets = (
                    np.linspace(-0.05, 0.05, len(values))
                    if len(values) > 1
                    else np.zeros(len(values))
                )
                ax.scatter(
                    i + (j - 0.5) * 0.2 + offsets,
                    values,
                    s=12,
                    edgecolors="white",
                    linewidths=0.4,
                    color=f"C{j}",
                    label=component.split("_")[0] if i == 0 else None,
                )
        ax.set_xticks(range(len(ROI_ORDER)), ROI_ORDER)
        ax.set_xlim(-0.5, len(ROI_ORDER) - 0.5)
        ax.set_ylabel(label, fontsize=7)
        ax.tick_params(labelsize=7, length=2, width=0.5)
    for ax in axes[:2]:
        ax.set_ylim(0.5, 1.0)
    if legend:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=2,
            fontsize=7,
            frameon=False,
            bbox_to_anchor=(0.5, 1 - 0.01 / fig.get_figheight()),
            borderaxespad=0,
        )
    fig.savefig(output_dir / f"fit_quality.{fmt}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--format",
        choices=("pdf", "svg"),
        default="pdf",
        help="Figure output format (default: pdf)",
    )
    parser.add_argument(
        "--legend",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show session and fit-quality legends",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT
        / "output/semi_parametric_gat_model/linear_discriminant/neuron_matched",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT
        / "figures/semi_parametric_gat_model/linear_discriminant/neuron_matched",
    )
    args = parser.parse_args()
    fits = pd.read_csv(
        args.input_dir / "session_fits.csv",
        dtype={"session_date": str},
        float_precision="round_trip",
    )
    fits = add_post_stimulus_fit_quality(fits, args.input_dir)
    converged = fits[fits.success].copy()
    if converged.empty:
        raise ValueError("No converged session fits to plot")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summarize_restart_agreement(fits, args.input_dir, args.output_dir)
    plot_session_fits(
        converged, args.input_dir, args.output_dir, fmt=args.format, legend=args.legend
    )
    plot_sigma_summaries(converged, args.input_dir, args.output_dir, fmt=args.format)
    plot_fit_quality(fits, args.output_dir, legend=args.legend, fmt=args.format)
    print(
        f"Saved session diagnostics, paired σ panels and fit quality to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
