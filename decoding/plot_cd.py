"""Figure 3 cross-decoding accuracy and object-presence AUROC panels."""

import argparse
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import get_significant_mask, pd2xr, set_plot_font
from exp_info import ROI_VIEWS, get_roi_label, get_roi_map
from ._shared import ROOT

set_plot_font()

CHANCE = 0.5


def plot_isolated_vs_fragment_decoding(
    acc_df, p_threshold=0.05, legend=True, *, axes=None
):
    """full object vs. deleted object fragment classifier"""
    n_unique_rois = acc_df.roi.nunique()
    width = 7.08 * max(3, n_unique_rois) / 3
    height = width / n_unique_rois * 0.96
    standalone = axes is None
    if standalone:
        fig, ax = plt.subplots(
            1,
            n_unique_rois,
            figsize=(width, height + 0.3 if legend else height),
            sharey=True,
        )
    else:
        ax = np.asarray(axes)
        fig = ax.flat[0].figure
    roi_order = [r for r in acc_df["roi"].cat.categories if r in acc_df["roi"].unique()]
    color_map = {"acc_by_deleted": "C0", "acc_by_full": "#faa316"}
    ax = np.atleast_1d(ax)
    cluster_rows = []
    for i_roi, roi in enumerate(roi_order):
        acc_xr = []
        for i_col, col in enumerate(["acc_by_deleted", "acc_by_full"]):
            label = (
                r"isolated $\rightarrow$ occluded back object"
                if "full" in col
                else r"fragment $\rightarrow$ occluded back object"
            )
            roi_df = acc_df[acc_df.roi == roi].groupby(["t", "session"])[col].mean()
            roi_xr = pd2xr(roi_df, "t", "session")
            acc_xr.append(roi_xr)
            roi_baseline_xr = CHANCE
            mean = roi_df.groupby("t").mean()
            # Use this ROI's recording sessions, not all sessions pooled across ROIs.
            std = roi_df.groupby("t").std() / np.sqrt(roi_df.groupby("t").size())
            ax[i_roi].plot(
                mean.index,
                mean.values,
                linewidth=0.8,
                label=label,
                color=color_map[col],
            )
            ax[i_roi].fill_between(
                mean.index,
                mean.values - std.values,
                mean.values + std.values,
                alpha=0.4,
                color=color_map[col],
            )
            times = roi_xr.t.values
            mask, clusters, cluster_p_values = get_significant_mask(
                roi_xr.T,
                roi_baseline_xr,
                p_threshold=p_threshold,
                one_sided=True,
                return_clusters=True,
            )
            for cluster, p in zip(clusters, cluster_p_values):
                if p < 0.05:
                    window = times[cluster]
                    cluster_rows.append(
                        dict(
                            roi=str(roi),
                            contrast=f"{col}_vs_chance",
                            n_sessions=roi_xr.sizes["session"],
                            onset_ms=float(window[0]),
                            offset_ms=float(window[-1]),
                            p_corrected=float(p),
                            higher="decoder",
                        )
                    )
            sig_y = np.full(times.shape, np.nan)
            bar_height = 0.485 - 0.004 * i_col
            sig_y[mask] = bar_height
            ax[i_roi].plot(
                times, sig_y, color=color_map[col], linewidth=0.6, linestyle="-"
            )
        ax[i_roi].axhline(0.5, color="dimgrey", linestyle="dashed", linewidth=0.6)
        ax[i_roi].annotate(
            "chance level",
            xy=(0.65, 0.105),
            xycoords="axes fraction",
            color="dimgrey",
            fontsize=6,
        )
        ax[i_roi].axvspan(0, 250, color="gray", alpha=0.3)
        ax[i_roi].set_xlabel("time from stimulus onset [ms]", fontsize=10)
        ax[i_roi].set_ylabel("cross-decoding accuracy", fontsize=10)
        ax[i_roi].set_title(get_roi_label(roi), fontsize=10)
        ax[i_roi].tick_params(axis="both", labelsize=7)
        acc_xr = xr.concat(acc_xr, dim="acc_type").assign_coords(
            acc_type=["acc_by_deleted", "acc_by_full"]
        )
        acc_diff = acc_xr.sel(acc_type="acc_by_full") - acc_xr.sel(
            acc_type="acc_by_deleted"
        )
        assert acc_diff.dims == ("t", "session")
        baseline_diff = 0
        mask, clusters, cluster_p_values = get_significant_mask(
            acc_diff.T,
            baseline_diff,
            p_threshold=p_threshold,
            one_sided=False,
            return_clusters=True,
        )
        for cluster, p in zip(clusters, cluster_p_values):
            if p < 0.05:
                window = times[cluster]
                higher = (
                    "isolated-trained"
                    if acc_diff.values[cluster].mean() > 0
                    else "fragment-trained"
                )
                cluster_rows.append(
                    dict(
                        roi=str(roi),
                        contrast="isolated_minus_fragment",
                        n_sessions=acc_diff.sizes["session"],
                        onset_ms=float(window[0]),
                        offset_ms=float(window[-1]),
                        p_corrected=float(p),
                        higher=higher,
                    )
                )
        sig_y = np.full(times.shape, np.nan)
        bar_height = 0.68
        sig_y[mask] = bar_height
        ax[i_roi].plot(times, sig_y, color="black", linewidth=1.2, linestyle="-")
    if legend and standalone:
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(
            [handles[1], handles[0]],
            [labels[1], labels[0]],
            loc="upper center",
            ncol=2,
            fontsize=8,
            frameon=False,
        )
        fig.tight_layout(rect=(0, 0, 1, height / (height + 0.3)))
    elif standalone:
        fig.tight_layout()
    columns = [
        "roi",
        "contrast",
        "n_sessions",
        "onset_ms",
        "offset_ms",
        "p_corrected",
        "higher",
    ]
    return fig, pd.DataFrame(cluster_rows, columns=columns)


def plot_object_presence_auroc(auc, p_threshold=0.05, legend=True, *, axes=None):
    """Plot session-averaged isolated-trained object-presence AUROC."""
    condition_labels = {
        "front_occluded": r"isolated $\rightarrow$ occluded front object",
        "back_occluded": r"isolated $\rightarrow$ occluded back object",
        "deleted": r"isolated $\rightarrow$ object fragments",
    }
    color_map = {"front_occluded": "C4", "back_occluded": "#faa316", "deleted": "C2"}
    height = 2.8 if legend else 2.5
    rois = [r for r in auc.roi.cat.categories if r in auc.roi.unique()]
    standalone = axes is None
    if standalone:
        fig, ax = plt.subplots(
            1,
            len(rois),
            figsize=(7.08 * max(3, len(rois)) / 3, height),
            sharey=True,
            dpi=200,
        )
    else:
        ax = np.asarray(axes)
        fig = ax.flat[0].figure
    ax = np.atleast_1d(ax)
    for i_roi, roi in enumerate(rois):
        roi_df = auc[auc.roi == roi]
        for i_cond, condition in enumerate(
            ["front_occluded", "back_occluded", "deleted"]
        ):
            cond_df = roi_df[roi_df.condition == condition]
            mean = cond_df.groupby("t").auc.mean()
            assert cond_df.groupby("t").auc.size().nunique() == 1
            ste = cond_df.groupby("t").auc.std() / np.sqrt(
                cond_df.groupby("t").auc.size().unique()
            )
            ax[i_roi].plot(
                mean,
                linewidth=0.8,
                label=condition_labels[condition],
                color=color_map[condition],
            )
            ax[i_roi].fill_between(
                mean.index,
                mean - ste,
                mean + ste,
                alpha=0.4,
                color=color_map[condition],
            )
            roi_xr = pd2xr(cond_df.groupby(["t", "session"]).auc.mean(), "t", "session")
            # Exclude pre-onset samples from cluster formation and correction.
            roi_xr = roi_xr.sel(t=slice(0, None))
            times = roi_xr.t.values
            mask = get_significant_mask(
                roi_xr.T, CHANCE, p_threshold=p_threshold, one_sided=True
            )
            sig_y = np.full(times.shape, np.nan)
            bar_height = 0.48 - 0.006 * i_cond
            sig_y[mask] = bar_height
            ax[i_roi].plot(
                times, sig_y, color=color_map[condition], linewidth=0.6, linestyle="-"
            )
        ax[i_roi].axhline(0.5, color="dimgrey", linestyle="dashed", linewidth=0.6)
        ax[i_roi].annotate(
            "chance level",
            xy=(0.7, 0.1),
            xycoords="axes fraction",
            color="dimgrey",
            fontsize=6,
        )
        ax[i_roi].axvspan(0, 250, color="gray", alpha=0.3)
        ax[i_roi].set_xlabel("time from stimulus onset [ms]", fontsize=10)
        ax[i_roi].set_ylabel("cross-decoding AUROC", fontsize=10)
        ax[i_roi].set_title(get_roi_label(roi), fontsize=10)
        ax[i_roi].tick_params(axis="both", labelsize=8)
    if legend and standalone:
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", ncol=3, fontsize=8, frameon=False
        )
    if standalone:
        fig.subplots_adjust(
            left=0.08,
            right=0.99,
            bottom=0.18 * 2.5 / height,
            top=0.82 * 2.5 / height,
            wspace=0.2,
        )
    return fig


def plot_v4_cross_decoding(accuracy, auc, p_threshold=0.05, legend=True):
    """Separate two-panel V4 supplements for accuracy and object-presence AUROC."""
    figures = []
    for data, plotter in (
        (accuracy, plot_isolated_vs_fragment_decoding),
        (auc, plot_object_presence_auroc),
    ):
        fig, axes = plt.subplots(
            2, 1, figsize=(3.0, 4.4 if legend else 4.0), sharex=True, sharey=True
        )
        fig.subplots_adjust(
            left=0.20,
            right=0.97,
            bottom=0.12,
            top=0.83 if legend else 0.94,
            hspace=0.20,
        )
        result = plotter(data, p_threshold=p_threshold, legend=False, axes=axes)
        if plotter is plot_isolated_vs_fragment_decoding:
            _, cluster_stats = result
        for ax in axes:
            ax.set_xlabel("time from stimulus onset [ms]", fontsize=7)
            ax.yaxis.label.set_fontsize(8)
        axes[0].set_xlabel("")
        if legend:
            handles, labels = axes[0].get_legend_handles_labels()
            if plotter is plot_isolated_vs_fragment_decoding:
                handles, labels = handles[::-1], labels[::-1]
            fig.legend(
                handles,
                labels,
                loc="lower center",
                fontsize=9,
                frameon=False,
                bbox_to_anchor=(0.58, 0.90),
                borderaxespad=0,
                labelspacing=0.25,
            )
        figures.append(fig)
    return figures, cluster_stats


def load_plot_data(input_dir, analysis, matched=False, *, view=""):
    """Load one saved analysis, keeping session identity through ROI relabeling."""
    tag = analysis + ("_neuron_matched" if matched else "")
    paths = sorted((input_dir / tag).glob("M*_????????_*.csv"))
    if not paths:
        raise FileNotFoundError(f"No saved results in {input_dir / tag}")
    frames = []
    for path in paths:
        frame = pd.read_csv(path, dtype={"session_date": str})
        frame["session"] = frame.monkey + "_" + frame.session_date
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    rois = dict(ROI_VIEWS)[view]
    data["roi"] = [
        get_roi_map(monkey, roi, separate_v4=bool(view))
        for monkey, roi in zip(data.monkey, data.roi)
    ]
    data = data[data.roi.isin(rois)].copy()
    data["roi"] = pd.Categorical(data.roi, categories=rois, ordered=True)
    if set(data.roi.unique()) != set(rois):
        raise ValueError(f"{tag}: missing regions for {view or 'main'} view")
    if analysis == "object_presence_auroc":
        data = data.groupby(
            ["roi", "session", "condition", "t"], observed=True, as_index=False
        ).auc.mean()
    return data


def save_object_presence_comparisons(data, output_path, p_threshold, matched):
    """Save paired condition and fragment-ROI cluster comparisons."""
    data = data[data.t >= 0]
    comparisons = []
    cluster_rows = []
    conditions = ("front_occluded", "back_occluded", "deleted")
    for roi in data.roi.cat.categories:
        if roi not in data.roi.unique():
            continue
        frame = data[data.roi == roi]
        for left, right in itertools.combinations(conditions, 2):
            arrays = [
                pd2xr(
                    frame[frame.condition == condition].set_index(["t", "session"]).auc,
                    "t",
                    "session",
                )
                for condition in (left, right)
            ]
            arrays = xr.align(*arrays, join="exact")
            diff = arrays[0] - arrays[1]
            mask, clusters, p_values = get_significant_mask(
                diff.T,
                0,
                p_threshold=p_threshold,
                one_sided=False,
                return_clusters=True,
            )
            for cluster, p in zip(clusters, p_values):
                if p < 0.05:
                    window = diff.t.values[cluster]
                    cluster_rows.append(
                        dict(
                            roi=roi,
                            comparison=left + "_minus_" + right,
                            n_sessions=diff.sizes["session"],
                            onset_ms=float(window[0]),
                            offset_ms=float(window[-1]),
                            p_corrected=float(p),
                            higher=left if diff.values[cluster].mean() > 0 else right,
                        )
                    )
            comparisons.append(
                pd.DataFrame(
                    dict(
                        t=diff.t.values,
                        significant=mask,
                        roi=roi,
                        comparison=left + "_minus_" + right,
                    )
                )
            )
    if matched:
        deleted = data[data.condition == "deleted"]
        for monkey in ("M1", "M2"):
            frame = deleted[deleted.session.str.startswith(monkey + "_")]
            posterior = get_roi_map(monkey, "TEO")
            if posterior not in frame.roi.unique():
                continue
            v4 = get_roi_map(
                monkey, "V4", separate_v4="V4" not in data.roi.cat.categories
            )
            arrays = [
                pd2xr(
                    frame[frame.roi == roi].set_index(["t", "session"]).auc,
                    "t",
                    "session",
                )
                for roi in (posterior, v4)
            ]
            arrays = xr.align(*arrays, join="exact")
            diff = arrays[0] - arrays[1]
            mask, clusters, cluster_p_values = get_significant_mask(
                diff.T,
                0,
                p_threshold=p_threshold,
                one_sided=False,
                return_clusters=True,
            )
            print(
                f"{monkey}: neuron-matched isolated-to-fragment AUROC, "
                f"{posterior} vs {v4} (n={diff.sizes['session']} paired sessions; "
                f"two-sided, cluster-forming p={p_threshold:g}, "
                "1000 permutations, seed=42)"
            )
            if not mask.any():
                print("  No significant clusters (cluster-corrected p < 0.05).")
            for cluster, p in zip(clusters, cluster_p_values):
                if p >= 0.05:
                    continue
                times = diff.t.values[cluster]
                direction = ">" if diff.values[cluster].mean() > 0 else "<"
                print(
                    f"  {posterior} {direction} {v4}: {times[0]:g}-{times[-1]:g} ms; "
                    f"cluster-corrected p={p:.4g}"
                )
            comparisons.append(
                pd.DataFrame(
                    dict(
                        t=diff.t.values,
                        significant=mask,
                        roi=posterior + "_minus_" + v4,
                        comparison="deleted",
                    )
                )
            )
            for cluster, p in zip(clusters, cluster_p_values):
                if p < 0.05:
                    window = diff.t.values[cluster]
                    cluster_rows.append(
                        dict(
                            roi=posterior + "_minus_" + v4,
                            comparison="deleted",
                            n_sessions=diff.sizes["session"],
                            onset_ms=float(window[0]),
                            offset_ms=float(window[-1]),
                            p_corrected=float(p),
                            higher=posterior if diff.values[cluster].mean() > 0 else v4,
                        )
                    )
    pd.concat(comparisons, ignore_index=True).to_csv(output_path, index=False)
    # Reporting only: cluster p-values corresponding to the saved significance masks.
    columns = [
        "roi",
        "comparison",
        "n_sessions",
        "onset_ms",
        "offset_ms",
        "p_corrected",
        "higher",
    ]
    cluster_stats = pd.DataFrame(cluster_rows, columns=columns)
    cluster_stats["cluster_forming_p"] = p_threshold
    cluster_stats.to_csv(
        output_path.with_name(output_path.stem + "_clusters.csv"),
        index=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=ROOT / "output/cross_decoding"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/fig3")
    parser.add_argument(
        "--analysis",
        choices=("isolated_vs_fragment_decoding", "object_presence_auroc", "v4_only"),
        default="isolated_vs_fragment_decoding",
        help="v4_only saves separate two-panel supplements for both saved analyses",
    )
    parser.add_argument("--match-neurons", action="store_true")
    parser.add_argument("--legend", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--format", choices=("pdf", "svg"), default="pdf")
    parser.add_argument("--p-threshold", type=float, default=0.05)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.analysis == "v4_only":
        accuracy, auc = [
            load_plot_data(args.input_dir, analysis, args.match_neurons, view="v4_only")
            for analysis in ("isolated_vs_fragment_decoding", "object_presence_auroc")
        ]
        figures, cluster_stats = plot_v4_cross_decoding(
            accuracy,
            auc,
            p_threshold=args.p_threshold,
            legend=args.legend,
        )
        tag = "supp_fig3_v4_only_cross_decoding" + (
            "_neuron_matched" if args.match_neurons else ""
        )
        cluster_stats["cluster_forming_p"] = args.p_threshold
        cluster_stats.to_csv(args.output_dir / f"{tag}_cluster_stats.csv", index=False)
        save_object_presence_comparisons(
            auc,
            args.output_dir / f"{tag}_auroc_paired_comparisons.csv",
            args.p_threshold,
            args.match_neurons,
        )
        suffix = "_neuron_matched" if args.match_neurons else ""
        for fig, analysis in zip(
            figures, ("isolated_vs_fragment_decoding", "object_presence_auroc")
        ):
            path = (
                args.output_dir / f"supp_fig3_v4_only_{analysis}{suffix}.{args.format}"
            )
            fig.savefig(path, dpi=72, bbox_inches="tight")
            plt.close(fig)
            print(path)
        return
    tag = args.analysis + ("_neuron_matched" if args.match_neurons else "")
    for view, rois in ROI_VIEWS:
        prefix = f"supp_fig3_{view}_" if view else ""
        data = load_plot_data(
            args.input_dir, args.analysis, args.match_neurons, view=view
        )
        if args.analysis == "isolated_vs_fragment_decoding":
            fig, cluster_stats = plot_isolated_vs_fragment_decoding(
                data, p_threshold=args.p_threshold, legend=args.legend
            )
            cluster_stats["cluster_forming_p"] = args.p_threshold
            cluster_stats.to_csv(
                args.output_dir
                / f"{prefix}isolated_vs_fragment_decoding_cluster_stats.csv",
                index=False,
            )
        else:
            fig = plot_object_presence_auroc(
                data, p_threshold=args.p_threshold, legend=args.legend
            )
            save_object_presence_comparisons(
                data,
                args.output_dir / f"{prefix}{tag}_paired_comparisons.csv",
                args.p_threshold,
                args.match_neurons,
            )
        path = args.output_dir / f"{prefix}{tag}.{args.format}"
        fig.savefig(path, dpi=72)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
