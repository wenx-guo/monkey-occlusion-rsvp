"""Plot tensor R² summaries, paired sessions, and within-session deltas.

Requires all ten models for every included session/ROI. Exact two-sided
Wilcoxon signed-rank tests use session scores; Holm correction is separate for
each ROI and metric. Noise-ceiling bands show mean empirical lower/upper scores.
Delta plots subtract a common reference across models within each session/ROI;
All views use tests on the uncentered session scores.
Select --config full or baseline-subtracted (or a full run name).
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import rankdata

from utils import set_plot_font
from exp_info import ROI_VIEWS, get_roi_label

from . import _shared as shared
from .factorized_encoding import ALL_MODELS

set_plot_font()

COLORS = {
    "nO_t": "#ffa600",
    "nO_tP": "#ffa600",
    "nO_tPO": "#ffa600",
    "nO_tPS": "#ffa600",
    "nPO_tP": "#E76F93",
    "nS_t": "#4981f8",
    "nS_tS": "#4981f8",
    "nP_tO": "#1f5c00",
    "nPO_tO": "#1f5c00",
    "nPS_tO": "#1f5c00",
}
LABELS = {
    "R2_full_tensor": r"held-out tensor $R^2_{full}$",
    "R2_stim_tensor": r"held-out tensor $R^2_{stim}$",
}


def set_style():
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )


def wilcoxon_signed_rank(a, b):
    """Exact conditional signed-rank distribution, including ties and zeros.

    Zero differences are removed (Wilcox convention); tied magnitudes receive
    average ranks. Integer doubled ranks give an exact sign-assignment null
    without asymptotic fallback. For untied nonzero differences this is the
    same two-sided exact test as scipy.stats.wilcoxon(method='exact').
    """
    differences = np.asarray(a, float) - np.asarray(b, float)
    if not np.isfinite(differences).all():
        raise ValueError("Signed-rank input must be finite")
    differences = differences[differences != 0]
    if not len(differences):
        return {
            "R_plus": 0.0,
            "R_minus": 0.0,
            "rank_biserial": 0.0,
            "p": 1.0,
            "n_nonzero": 0,
        }
    ranks = np.rint(2 * rankdata(np.abs(differences))).astype(int)
    total = int(ranks.sum())
    positive = int(ranks[differences > 0].sum())
    counts = [1] + [0] * total
    reachable = 0
    for weight in ranks:
        weight = int(weight)
        for index in range(reachable, -1, -1):
            counts[index + weight] += counts[index]
        reachable += weight
    tail = sum(counts[: min(positive, total - positive) + 1])
    return {
        "R_plus": positive / 2,
        "R_minus": (total - positive) / 2,
        "rank_biserial": (2 * positive - total) / total,
        "p": min(1.0, 2 * tail / (2 ** len(differences))),
        "n_nonzero": len(differences),
    }


def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues, float)
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.minimum(
        1.0,
        np.maximum.accumulate(
            (len(pvalues) - np.arange(len(pvalues))) * pvalues[order]
        ),
    )
    result = np.empty(len(pvalues))
    result[order] = adjusted
    return result


def validate_primary_scores(frame):
    if frame.duplicated(["session_uid", "ROI", "model"]).any():
        raise ValueError("Duplicate session/ROI/model scores")
    for key, group in frame.groupby(["session_uid", "ROI"]):
        if set(group.model) != set(ALL_MODELS):
            raise ValueError(
                f"{key}: require all ten models for the 45-pair family; "
                f"missing {sorted(set(ALL_MODELS) - set(group.model))}"
            )
        if not np.isfinite(group[list(shared.METRICS)].to_numpy(float)).all():
            raise ValueError(f"{key}: undefined tensor R2; cannot run paired inference")
        inputs = [meta["data"] for meta in group["_metadata"]]
        if any(data != inputs[0] for data in inputs):
            raise ValueError(f"{key}: models were fitted to different recording inputs")


def load_noise(frame, configuration, root):
    reference = shared.noise_configuration(configuration)
    directory = root / shared.get_output_name(reference)
    noise, noise_config = shared.load_completed_scores(directory)
    if noise_config != reference:
        raise ValueError("Incompatible noise-ceiling configuration")
    keys = ["session_uid", "ROI"]
    if noise.duplicated(keys).any():
        raise ValueError("Duplicate noise-ceiling sessions")
    selected = frame.drop_duplicates(keys).set_index(keys)
    noise = noise.set_index(keys).reindex(selected.index)
    columns = [f"{m}_{b}" for m in shared.METRICS for b in ("lower", "upper")]
    if not np.isfinite(noise[columns].to_numpy(float)).all():
        raise ValueError(
            "Missing or undefined noise-ceiling scores for plotted sessions"
        )
    for key in selected.index:
        if (
            noise.loc[key, "_metadata"]["data"]
            != selected.loc[key, "_metadata"]["data"]
        ):
            raise ValueError(
                f"{key}: noise ceilings and models used different recording inputs"
            )
    return noise.reset_index()


def point_metric_stats(frame, metric):
    rows = []
    for roi in frame.ROI.unique():
        group = frame[frame.ROI == roi]
        if group.empty:
            continue
        wide = group.pivot(index="session_uid", columns="model", values=metric)
        if len(wide) < 2:
            raise ValueError(f"{roi}: need at least two paired sessions for inference")
        roi_rows = []
        for a, b in combinations(ALL_MODELS, 2):
            differences = wide[a].to_numpy(float) - wide[b].to_numpy(float)
            test = wilcoxon_signed_rank(wide[a], wide[b])
            r = test["rank_biserial"]
            roi_rows.append(
                {
                    "ROI": roi,
                    "metric": metric,
                    "model_A": a,
                    "model_B": b,
                    "comparison": f"{a} − {b}",
                    "n_sessions": len(wide),
                    "mean_A": float(wide[a].mean()),
                    "mean_B": float(wide[b].mean()),
                    "delta_R2": float(differences.mean()),
                    "median_diff": float(np.median(differences)),
                    "R_plus": test["R_plus"],
                    "R_minus": test["R_minus"],
                    "rank_biserial": r,
                    "n_nonzero": test["n_nonzero"],
                    "p": test["p"],
                    "winner": a if r > 0 else b if r < 0 else "tie",
                    "loser": b if r > 0 else a if r < 0 else "tie",
                }
            )
        for row, adjusted in zip(roi_rows, holm_adjust([r["p"] for r in roi_rows])):
            row.update(
                p_Holm=float(adjusted),
                significant=bool(adjusted < 0.05),
                family_size=45,
                test="exact two-sided Wilcoxon signed-rank",
                correction="Holm",
            )
        rows.extend(roi_rows)
    return pd.DataFrame(rows)


def mean_sem(values):
    values = np.asarray(values, float)
    return float(values.mean()), (
        float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan
    )


def session_delta_scores(frame, reference="mean"):
    """Subtract one ten-model reference per session/ROI, separately per metric.

    Pairwise differences are preserved. SEMs of these deltas describe variation
    about the session reference; they are not confidence intervals for a pair.
    The caller validates complete, finite model families before centering.
    """
    aggregations = {"mean": "mean", "best": "max", "worst": "min"}
    if reference not in aggregations:
        raise ValueError(f"Unknown session reference: {reference}")
    result = frame.copy()
    for metric in shared.METRICS:
        baseline = frame.groupby(["session_uid", "ROI"])[metric].transform(
            aggregations[reference]
        )
        result[f"reference_{metric}"] = baseline
        result[metric] = frame[metric] - baseline
    result["delta_reference"] = reference
    return result


def plot_point_metric(
    frame,
    noise,
    metric,
    statistics,
    output,
    legend=True,
    file_format="pdf",
    *,
    view="mean",
    delta_reference="mean",
    rois=shared.ROI_ORDER,
    prefix="",
):
    """Draw a main summary, supplementary paired sessions, or delta summary."""
    if view not in ("mean", "sessions", "delta"):
        raise ValueError(f"Unknown performance view: {view}")
    rois = [r for r in rois if r in set(frame.ROI)]
    # Each ROI has equal weight in the common performance-derived model order.
    scores = frame.groupby(["ROI", "model"])[metric].mean().groupby("model").mean()
    models = sorted(ALL_MODELS, key=lambda m: (-scores[m], ALL_MODELS.index(m)))
    if view == "delta":
        frame = session_delta_scores(frame, delta_reference)
        bands = None
        # Include individual session deltas so the paired trajectories stay visible.
        values = np.r_[frame[metric].to_numpy(float), 0]
    else:
        bands = noise.groupby("ROI")[[f"{metric}_lower", f"{metric}_upper"]].mean()
        values = np.r_[frame[metric].to_numpy(float), bands.to_numpy().ravel()]
    minimum, maximum = float(values.min()), float(values.max())
    if bands is not None:
        # Cap the shared score axis at the highest displayed noise-reference bound.
        maximum = float(bands.loc[rois].to_numpy().max())
    span = max(maximum - minimum, 0.005 if view == "delta" else 0.05)
    annotations = {}
    for roi in rois:
        significant = statistics[(statistics.ROI == roi) & statistics.significant]
        annotations[roi] = [
            (winner, sorted(group.loser, key=models.index))
            for winner, group in significant.groupby("winner")
        ]
        annotations[roi].sort(
            key=lambda row: (
                max(models.index(m) for m in (row[0], *row[1]))
                - min(models.index(m) for m in (row[0], *row[1])),
                models.index(row[0]),
            )
        )
    levels = max(len(rows) for rows in annotations.values())
    legend_height = 0.6 if view == "sessions" else 0.3
    height = 2.2
    v4_only = tuple(rois) == ROI_VIEWS[2][1]
    separate_annotations = levels > 0
    subplot_options = {}
    if separate_annotations:
        # Significance has its own dimensionless band, not tensor-R2 units.
        # Keep the data panel's height and range independent of test outcomes.
        annotation_height = 0.065 * levels
        height = 2.2 + annotation_height
        subplot_options = dict(
            height_ratios=(annotation_height, 1.5),
            sharex="col",
        )
    fig, axes = plt.subplots(
        2 if separate_annotations else 1,
        len(rois),
        figsize=(
            6.0 if v4_only else 7.08 * max(3, len(rois)) / 3,
            height + legend_height if legend else height,
        ),
        sharey="row",
        squeeze=False,
        dpi=200,
        **subplot_options,
    )
    annotation_axes = axes[0] if separate_annotations else None
    if separate_annotations:
        axes = axes[1:]
        for ax, roi in zip(annotation_axes, rois):
            ax.set(ylim=(-0.6, levels - 0.4), title=get_roi_label(roi))
            ax.set_axis_off()
    summary = []
    for roi_index, (ax, roi) in enumerate(zip(axes[0], rois)):
        if bands is not None:
            ax.axhspan(*bands.loc[roi].to_numpy(), color="gray", alpha=0.3, zorder=0)
        wide = (
            frame[frame.ROI == roi]
            .pivot(index="session_uid", columns="model", values=metric)
            .reindex(columns=models)
        )
        if view in ("sessions", "delta"):
            # Pivoting aligns model scores by identity, even if CSV rows shuffle.
            # No independent x jitter: each line follows exactly one session.
            ax.plot(
                np.arange(len(models)),
                wide.to_numpy(float).T,
                color="0.55",
                alpha=0.35,
                lw=0.45,
                zorder=2 if view == "delta" else 1,
            )
        for index, model in enumerate(models):
            vals = wide[model].to_numpy(float)
            mean, sem = mean_sem(vals)
            if view in ("mean", "delta"):
                ax.bar(index, mean, width=0.8, color=COLORS[model], alpha=0.92)
            if view == "delta":
                ax.scatter(
                    np.full(len(vals), index),
                    vals,
                    s=10,
                    facecolors="white",
                    edgecolors=COLORS[model],
                    linewidths=0.5,
                    alpha=0.9,
                    zorder=3,
                )
            elif view == "sessions":
                ax.scatter(
                    np.full(len(vals), index),
                    vals,
                    s=8,
                    color=COLORS[model],
                    alpha=0.75,
                    linewidths=0,
                    zorder=2,
                )
            if view != "delta":
                ax.errorbar(
                    index,
                    mean,
                    yerr=sem,
                    fmt="D" if view == "sessions" else "none",
                    mfc=COLORS[model],
                    mec="0.15",
                    mew=0.6,
                    ms=4,
                    color="0.25",
                    lw=0.8,
                    capsize=2.5,
                    zorder=4,
                )
            summary.append(
                {
                    "ROI": roi,
                    "model": model,
                    "metric": metric,
                    "mean": mean,
                    "sem": sem,
                    "n_sessions": len(vals),
                }
            )
            if view == "delta":
                summary[-1]["delta_reference"] = delta_reference
        annotation_ax = annotation_axes[roi_index] if separate_annotations else ax
        for level, (winner, losers) in enumerate(annotations[roi]):
            y = level
            positions = [models.index(m) for m in (winner, *losers)]
            annotation_ax.plot(
                [min(positions), max(positions)], [y, y], color="0.35", lw=0.8
            )
            annotation_ax.plot(models.index(winner), y, "o", ms=3, color="0.35")
            annotation_ax.plot(
                [models.index(m) for m in losers],
                [y] * len(losers),
                "o",
                ms=3,
                mec="0.35",
                mfc="white",
                mew=0.6,
            )
        ax.set(
            title="" if separate_annotations else get_roi_label(roi),
            ylim=(
                min(0, minimum - 0.06 * span),
                maximum + 0.08 * span if view == "delta" else maximum,
            ),
        )
        ax.set_xticks(np.arange(len(models)), models, rotation=52, ha="right")
        ax.axhline(0, color="0.6", lw=0.5)
    ylabel = LABELS[metric]
    if view == "delta":
        ylabel = rf"$\Delta$ {ylabel}" + f"\n(relative to session {delta_reference})"
    axes[0, 0].set_ylabel(ylabel)
    if legend:
        handles = []
        if bands is not None:
            handles.append(
                Patch(
                    facecolor="gray",
                    alpha=0.3,
                    label="Empirical repetition-mean references",
                )
            )
        if view == "delta":
            handles.append(
                Patch(
                    facecolor="0.6",
                    label="Bars: mean ΔR²",
                )
            )
        elif view == "sessions":
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="D",
                    color="0.25",
                    lw=0,
                    label="Mean ± SEM across sessions",
                )
            )
        if view == "delta":
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="o",
                    mfc="white",
                    mec="0.55",
                    color="0.55",
                    lw=0.45,
                    ms=3,
                    label="Points/lines: same session",
                )
            )
        elif view == "sessions":
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="o",
                    color="0.55",
                    lw=0.45,
                    ms=3,
                    label="Connected points: same session (model colors)",
                )
            )
        fig.legend(
            handles=handles,
            loc="upper center",
            frameon=False,
            ncol=1 if view == "sessions" else len(handles),
        )
        fig.tight_layout(
            rect=(0, 0.075, 1, height / (height + legend_height)),
            **({"h_pad": 0.2} if separate_annotations else {}),
        )
    else:
        fig.tight_layout(**({"h_pad": 0.2} if separate_annotations else {}))
    if v4_only:
        fig.subplots_adjust(wspace=0.35)
    suffix = "" if view == "mean" else f"_{view}"
    if frame.variant.iloc[0] == "baseline-subtracted":
        suffix += "_baseline-subtracted"
    fig.savefig(output / f"{prefix}factorized_encoding_{metric}{suffix}.{file_format}")
    plt.close(fig)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legend", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--v4-only",
        action="store_true",
        help="Save only the two-panel V4 R2_full mean summary and its statistics",
    )
    parser.add_argument(
        "--delta-reference",
        choices=("mean", "best", "worst"),
        default="mean",
        help="Reference across all ten models in each session/ROI for delta plots",
    )
    parser.add_argument(
        "--format",
        choices=("pdf", "svg"),
        default="pdf",
        help="Figure file type (default: pdf)",
    )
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
        "--noise-input-dir",
        type=Path,
        help="Default: noise_ceiling beside --input-dir",
    )
    args = parser.parse_args(argv)
    selected = shared.select_configuration(args.input_dir, args.config)
    frame, configuration = shared.load_completed_scores(selected)
    validate_primary_scores(frame)
    noise = load_noise(
        frame,
        configuration,
        args.noise_input_dir or args.input_dir.parent / "noise_ceiling",
    )
    output = args.output_dir / selected.name
    output.mkdir(parents=True, exist_ok=True)
    regional = (
        frame.melt(
            id_vars=["variant", "ROI", "model", "session_uid"],
            value_vars=list(shared.METRICS),
            var_name="metric",
            value_name="R2",
        )
        .groupby(["variant", "ROI", "model", "metric"], sort=False)
        .agg(
            mean_R2=("R2", "mean"),
            sem_R2=("R2", "sem"),
            n_sessions=("session_uid", "nunique"),
        )
        .reset_index()
    )
    regional.to_csv(output / "regional_model_performance.csv", index=False)
    source_frame, source_noise = frame, noise
    region_views = ROI_VIEWS[2:] if args.v4_only else ROI_VIEWS
    metrics = ("R2_full_tensor",) if args.v4_only else shared.METRICS
    for region_view, rois in region_views:
        prefix = f"supp_fig5_{region_view}_" if region_view else ""
        frame, noise = source_frame.copy(), source_noise.copy()
        if region_view:
            for data in (frame, noise):
                mask = data.ROI.eq("V4")
                data.loc[mask, "ROI"] = data.loc[mask, "monkey"].map(
                    {"M1": "V4_1", "M2": "V4_2"}
                )
        frame = frame[frame.ROI.isin(rois)]
        noise = noise[noise.ROI.isin(rois)]
        if args.v4_only and set(frame.ROI) != set(rois):
            raise ValueError("V4-only plotting requires V4 sessions from both monkeys")
        if frame.empty:
            continue
        # Finish all inference before writing figures or tables.
        statistics = {metric: point_metric_stats(frame, metric) for metric in metrics}
        set_style()
        summaries, delta_summaries = [], []
        for metric in metrics:
            statistics[metric].assign(
                variant=shared.variant_name(configuration)
            ).to_csv(output / f"{prefix}{metric}_model_comparisons.csv", index=False)
            summaries.extend(
                plot_point_metric(
                    frame,
                    noise,
                    metric,
                    statistics[metric],
                    output,
                    legend=args.legend and region_view != "v4_only",
                    file_format=args.format,
                    rois=rois,
                    prefix=prefix,
                )
            )
            if args.v4_only:
                continue
            plot_point_metric(
                frame,
                noise,
                metric,
                statistics[metric],
                output,
                legend=args.legend,
                file_format=args.format,
                rois=rois,
                prefix=prefix,
                view="sessions",
            )
            delta_summaries.extend(
                plot_point_metric(
                    frame,
                    noise,
                    metric,
                    statistics[metric],
                    output,
                    legend=args.legend,
                    file_format=args.format,
                    rois=rois,
                    prefix=prefix,
                    view="delta",
                    delta_reference=args.delta_reference,
                )
            )
        pd.DataFrame(summaries).assign(
            variant=shared.variant_name(configuration)
        ).to_csv(output / f"{prefix}model_performance_mean_sem.csv", index=False)
        if not args.v4_only:
            pd.DataFrame(delta_summaries).assign(
                variant=shared.variant_name(configuration)
            ).to_csv(
                output / f"{prefix}model_performance_delta_mean_sem.csv", index=False
            )
            session_delta_scores(frame, args.delta_reference).drop(
                columns="_metadata"
            ).rename(
                columns={metric: f"delta_{metric}" for metric in shared.METRICS}
            ).to_csv(
                output / f"{prefix}session_model_delta_scores.csv", index=False
            )
        frame.drop(columns="_metadata").to_csv(
            output / f"{prefix}session_model_scores.csv", index=False
        )
        noise.drop(columns="_metadata").to_csv(
            output / f"{prefix}noise_ceiling_session_scores.csv", index=False
        )
        (output / f"{prefix}configuration.json").write_text(
            json.dumps(configuration, indent=2) + "\n"
        )
    print(f"Figures and statistics: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
