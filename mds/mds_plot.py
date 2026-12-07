"""Plot peak-time and time-course MDS, RDMs, and Shepard plots for Figure 4.

Load raw crossnobis summaries from mds.py. For visualization ONLY, apply
sign(d) * sqrt(abs(d)) to the averaged raw RDMs by default, putting them on a
Euclidean-distance scale. Statistical inference remains on raw distances in
mds.py; plotting also selects peak times from raw distances by default.
Before metric MDS fitting, negative display dissimilarities are explicitly set
to zero in a copy. Shepard plots use these same nonnegative fitting targets;
RDM heatmaps retain signed values, and raw distances used for inference stay intact.
"""

import argparse
from inspect import signature
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image
from sklearn.manifold import MDS
from sklearn.metrics import pairwise_distances
from scipy.linalg import orthogonal_procrustes
from scipy.stats import pearsonr
from scipy.spatial.distance import squareform, cosine
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import LinearLocator
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from mpl_toolkits.mplot3d import proj3d

from decoding._shared import ROOT
from exp_info import ROI_ORDER, ROI_VIEWS, get_roi_label, get_roi_map
from mds import RDM_METHOD
from utils import set_plot_font

set_plot_font()

EDGE_SPECS = [
    ("AB", "A", "C4"),
    ("BA", "B", "C4"),
    ("AB", "deleted_AB", "C0"),
    ("BA", "deleted_BA", "C0"),
    ("AB", "B", "#faa316"),
    ("BA", "A", "#faa316"),
    ("B", "deleted_AB", "C2"),
    ("A", "deleted_BA", "C2"),
    ("AB", "BA", "#e83a1c"),
]


class AnnotationBbox3D(AnnotationBbox):
    def __init__(self, offsetbox, xyz):
        super().__init__(
            offsetbox,
            (0.5, 0.5),
            xycoords="axes fraction",
            frameon=False,
            pad=0.0,
            box_alignment=(0.5, 0.5),
            annotation_clip=False,
        )
        self._xyz = xyz

    def _update_position(self):
        x2, y2, z2 = proj3d.proj_transform(*self._xyz, self.axes.get_proj())
        x_disp, y_disp = self.axes.transData.transform((x2, y2))
        self.xy = self.axes.transAxes.inverted().transform((x_disp, y_disp))
        return z2

    def draw(self, renderer):
        self._update_position()
        super().draw(renderer)

    def do_3d_projection(self, renderer=None):
        return self._update_position()


def fit_mds(dist_sym, n_components, random_state=42, n_init=20):
    """Fit metric MDS to nonnegative targets without changing the signed input."""
    # The display input is already signed-root transformed by default, so this
    # equals sqrt(max(averaged_raw_crossnobis, 0)) while keeping heatmaps signed.
    mds_input = np.maximum(dist_sym, 0)
    if not np.any(mds_input):
        # With all targets zero, coincident points give an exact zero-stress fit.
        return np.zeros((len(mds_input), n_components)), np.zeros_like(mds_input)
    options = dict(
        n_components=n_components,
        random_state=random_state,
        n_init=n_init,
        eps=1e-6,
    )
    parameters = signature(MDS).parameters
    if "metric_mds" in parameters:
        # scikit-learn >=1.8 separates metric MDS from the distance metric.
        options.update(metric="precomputed", metric_mds=True, init="random")
    else:
        # The boolean-metric API uses random initialization by default.
        options.update(metric=True, dissimilarity="precomputed")
    if "normalized_stress" in parameters:
        options["normalized_stress"] = "auto"
    mds = MDS(**options)
    embeddings = mds.fit_transform(mds_input)
    fitted_dist = pairwise_distances(embeddings)
    return embeddings, fitted_dist


def align_embedding(embeddings, reference):
    # Rotate/reflect only; do not apply Procrustes scaling or change fitted distances.
    rotation, _ = orthogonal_procrustes(embeddings, reference)
    return embeddings @ rotation


def plot_embedding_panel(
    ax, embeddings, image_list, categories, lim, title, zoom, show_y
):
    n_components = embeddings.shape[1]
    cat2idx = {cat: i for i, cat in enumerate(categories)}
    for c1, c2, color in EDGE_SPECS:
        i, j = cat2idx[c1], cat2idx[c2]
        ax.plot(
            *[embeddings[[i, j], d] for d in range(n_components)],
            color=color,
            lw=1.5,
            alpha=1.0,
            zorder=1,
            solid_capstyle="round",
        )

    if n_components == 3:
        ax.scatter(*embeddings.T, s=20, depthshade=False, alpha=0.25)
    for xyz, img in zip(embeddings, image_list):
        im = OffsetImage(img, zoom=zoom)
        if n_components == 2:
            ab = AnnotationBbox(im, xyz, xycoords="data", frameon=False)
        else:
            ab = AnnotationBbox3D(im, xyz)
            ab.set_clip_on(False)
        ax.add_artist(ab)
    if n_components == 2:
        ax.scatter(*embeddings.T, s=20)

    ax.set_title(get_roi_label(title), fontsize=9)
    ax.tick_params(axis="both", which="major", labelsize=7)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.xaxis.set_major_locator(LinearLocator(numticks=3))
    ax.yaxis.set_major_locator(LinearLocator(numticks=3))
    if n_components == 2:
        ax.set_box_aspect(1)
        ax.set_aspect("equal", adjustable="datalim")
        if not show_y:
            ax.tick_params(axis="y", labelleft=False)
    else:
        ax.set_box_aspect((1, 1, 1))
        ax.set_zlim(-lim, lim)
        ax.zaxis.set_major_locator(LinearLocator(numticks=3))
        ax.grid(False)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False


def plot_shepard_panel(
    ax, shepard_data, n_components, distance_label, show_legend=False
):
    shepard_max = 0.0
    colors = dict(zip(ROI_ORDER, ("lightgrey", "grey", "black")))
    colors.update({"V4_1": "#636f81", "V4_2": "#80a5c4"})
    for roi, orig_vec, fitted_vec in shepard_data:
        ax.scatter(
            orig_vec,
            fitted_vec,
            s=20,
            label=get_roi_label(roi),
            edgecolor="none",
            alpha=0.7,
            color=colors[roi],
        )
        shepard_max = max(shepard_max, orig_vec.max(), fitted_vec.max())
    ax.plot(
        [0, shepard_max], [0, shepard_max], linestyle="--", linewidth=1, color="gray"
    )
    ax.set_xlim(0, shepard_max)
    ax.set_ylim(0, shepard_max)
    ax.set_title("Shepard", fontsize=9, pad=4)
    ax.set_box_aspect(1)
    ax.tick_params(axis="both", which="major", labelsize=7)
    ax.xaxis.set_major_locator(LinearLocator(numticks=5))
    ax.yaxis.set_major_locator(LinearLocator(numticks=5))
    ax.set_xlabel(
        f"neural-population representational\ndistance [{distance_label}]",
        fontsize=8,
        labelpad=4,
    )
    ax.set_ylabel(f"{n_components}d distance in MDS plot", fontsize=8, labelpad=4)
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    if show_legend:
        ax.legend(fontsize=7, frameon=False, loc="upper left")


def load_summary(path):
    summary = xr.load_dataarray(path)
    # Derive separate V4 summaries from the labeled pooled-V4 sessions when needed.
    if "V4_1" not in summary.roi.values or "V4_2" not in summary.roi.values:
        suffix = path.name.removeprefix("summary_rdm_timecourse_")
        pooled = xr.load_dataarray(path.with_name(f"roi_rdm_timecourse_V4_{suffix}"))
        additions = []
        for monkey, roi in (("M1", "V4_1"), ("M2", "V4_2")):
            if roi in summary.roi.values:
                continue
            sessions = [s for s in pooled.session.values if s.startswith(monkey + "_")]
            if not sessions:
                raise ValueError(f"{path}: missing {monkey} V4 sessions")
            additions.append(
                pooled.sel(session=sessions).mean("session").expand_dims(roi=[roi])
            )
        summary = xr.concat([summary, *additions], dim="roi", join="exact")
    return summary


def display_summary(raw_summary, signed_sqrt=True):
    """Return display distances without modifying the raw summary used for peaks."""
    if raw_summary.attrs.get("distance_transform", "none") != "none":
        raise ValueError(
            "Plotting requires raw crossnobis summaries; run python -m mds.mds"
        )
    if not signed_sqrt:
        return raw_summary.copy(deep=True)
    # Transform after category/session averaging, only for the plotted geometry.
    summary = np.sign(raw_summary) * np.sqrt(np.abs(raw_summary))
    summary.attrs = {**raw_summary.attrs, "distance_transform": "signed_sqrt"}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mds-dir", type=Path, default=ROOT / "output/mds")
    parser.add_argument(
        "--category-path", type=Path, default=ROOT / "neural_data/metadata/category.nc"
    )
    parser.add_argument("--stimulus-dir", type=Path, default=ROOT / "neural_data/stimuli")
    parser.add_argument(
        "--format",
        choices=("pdf", "svg"),
        default="pdf",
        help="Figure file type (default: pdf)",
    )
    parser.add_argument(
        "--signed-sqrt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply signed square root to raw summaries for visualization (default: enabled)",
    )
    parser.add_argument("--n-components", type=int, choices=(2, 3), default=2)
    parser.add_argument(
        "--n-init",
        type=int,
        default=20,
        help="MDS starts with seed 42; retain the lowest-stress fit (default: 20)",
    )
    parser.add_argument(
        "--peak-time-reference",
        choices=("display", "raw"),
        default="raw",
        help="Select displayed peaks from raw crossnobis summaries (default) or "
        "display summaries; does not affect statistical tests",
    )
    parser.add_argument(
        "--align-rois",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=f"Rotate/reflect all panels to peak {get_roi_map('M1', 'TEO')} "
        "for display (default: enabled); no scaling or refitting",
    )
    parser.add_argument("--timecourse-parts", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/fig4")
    args = parser.parse_args()
    if args.timecourse_parts < 1:
        parser.error("--timecourse-parts must be positive")
    if args.n_init < 1:
        parser.error("--n-init must be positive")
    figure_fn = "crossnobis" + ("_sqrt" if args.signed_sqrt else "")
    if args.align_rois:
        figure_fn += "_aligned"
    if args.signed_sqrt and args.peak_time_reference == "raw":
        figure_fn += "_rawpeak"
    path = args.mds_dir / f"summary_rdm_timecourse_{RDM_METHOD}.nc"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run python -m mds.mds first")
    raw_summary = load_summary(path)
    summary_mds = display_summary(raw_summary, signed_sqrt=args.signed_sqrt)
    category_cond_idx = xr.load_dataarray(args.category_path)
    categories = summary_mds.cond1.values
    n_components = args.n_components
    # Raw-distance inference and signed-root visualization can use the same peak times.
    peak_source = summary_mds
    if args.peak_time_reference == "raw":
        peak_source = raw_summary
    peak_time = (
        peak_source.mean(dim=("cond1", "cond2"))
        .idxmax(dim="time")
        .to_series()
        .to_dict()
    )
    if any(t not in summary_mds.time.values for t in peak_time.values()):
        raise ValueError("Raw peak time is unavailable in the displayed RDM time grid")
    print(f"Peak times ({args.peak_time_reference} crossnobis reference): {peak_time}")
    distance_label = (
        "signed square root crossnobis" if args.signed_sqrt else "crossnobis"
    )
    if args.signed_sqrt:
        roi_lim = {roi: 1.2 for roi in summary_mds.roi.values}
    else:
        # Scale raw-distance axes to the displayed values.
        roi_lim = {
            roi: max(1e-8, 1.1 * np.max(np.abs(summary_mds.sel(roi=roi).values)))
            for roi in summary_mds.roi.values
        }
    figure_dir = args.output_dir
    figure_dir.mkdir(parents=True, exist_ok=True)

    cat2image = {
        "A": category_cond_idx.loc["banana", "banana"].item(),
        "B": category_cond_idx.loc["human_face", "human_face"].item(),
        "AB": category_cond_idx.loc["banana", "human_face"].item(),
        "BA": category_cond_idx.loc["human_face", "banana"].item(),
        "deleted_AB": f"{category_cond_idx.loc['banana', 'human_face'].item()}_partial",
        "deleted_BA": f"{category_cond_idx.loc['human_face', 'banana'].item()}_partial",
    }
    image_list = []
    for cat in categories:
        with Image.open(args.stimulus_dir / f"stimulus{cat2image[cat]}.bmp") as image:
            image_list.append(np.asarray(image).copy())

    for view, rois in ROI_VIEWS:
        prefix = f"supp_fig4_{view}_" if view else ""
        # Peak MDS, six-condition RDMs, and a shared Shepard column.
        fig_width = 7.08 * (len(rois) + 1) / 4
        fig_height_peak = 3.9  # Height in inches, including the Shepard plots.
        fig = plt.figure(figsize=(fig_width, fig_height_peak), constrained_layout=False)
        gs = fig.add_gridspec(
            2,
            len(rois) + 1,
            width_ratios=np.ones(len(rois) + 1),
            height_ratios=[1.0, 0.6],
            wspace=0.15,
            hspace=0.18,
        )
        peak_dists = []
        for roi in rois:
            dist = summary_mds.sel(roi=roi, time=peak_time[roi]).values
            dist_sym = 0.5 * (dist + dist.T)
            np.fill_diagonal(dist_sym, 0)
            peak_dists.append(dist_sym)
        rdm_vmin = min(np.min(d) for d in peak_dists)
        rdm_vmax = max(np.max(d) for d in peak_dists)
        if args.align_rois:
            reference_roi = get_roi_map("M1", "TEO")
            reference_dist = summary_mds.sel(
                roi=reference_roi, time=peak_time[reference_roi]
            ).values.copy()
            np.fill_diagonal(reference_dist, 0)
            reference, _ = fit_mds(
                0.5 * (reference_dist + reference_dist.T),
                n_components,
                random_state=42,
                n_init=args.n_init,
            )
        shepard_data = []
        for i_roi, roi in enumerate(rois):
            dist_sym = peak_dists[i_roi]
            embeddings, fitted_dist = fit_mds(
                dist_sym, n_components, random_state=42, n_init=args.n_init
            )
            if args.align_rois:
                embeddings = align_embedding(embeddings, reference)
            ax = fig.add_subplot(
                gs[0, i_roi], projection="3d" if n_components == 3 else None
            )
            plot_embedding_panel(
                ax,
                embeddings,
                image_list,
                categories,
                roi_lim[roi],
                f"{roi} ({peak_time[roi]} ms)",
                zoom=0.015,
                show_y=i_roi == 0,
            )
            ax_rdm = fig.add_subplot(gs[1, i_roi])
            im = ax_rdm.imshow(
                dist_sym, cmap="Greys", vmin=rdm_vmin, vmax=rdm_vmax, origin="upper"
            )
            ax_rdm.set_box_aspect(1)
            ax_rdm.set_xticks(
                range(len(categories)), categories, rotation=45, ha="right", fontsize=6
            )
            ax_rdm.set_yticks(range(len(categories)))
            ax_rdm.set_yticklabels(categories if i_roi == 0 else [], fontsize=3)
            ax_rdm.tick_params(length=2, pad=1)
            cat2idx = {cat: i for i, cat in enumerate(categories)}
            for c1, c2, color in EDGE_SPECS:
                i, j = cat2idx[c1], cat2idx[c2]
                for row, col in [(i, j), (j, i)]:
                    ax_rdm.add_patch(
                        Rectangle(
                            (col - 0.5, row - 0.5),
                            1,
                            1,
                            fill=False,
                            edgecolor=color,
                            linewidth=0.8,
                            alpha=1.0,
                            clip_on=False,
                            zorder=3,
                        )
                    )
            shepard_data.append(
                (
                    roi,
                    squareform(np.maximum(dist_sym, 0), checks=False),
                    squareform(fitted_dist, checks=False),
                )
            )
        plot_shepard_panel(
            fig.add_subplot(gs[0, -1]),
            shepard_data,
            n_components,
            distance_label,
            show_legend=True,
        )
        parent_ax = fig.add_subplot(gs[1, -1])
        parent_ax.set_axis_off()
        cax = parent_ax.inset_axes([-0.1, 0.0, 0.05, 0.82])
        cbar = fig.colorbar(im, cax=cax)
        cbar.ax.tick_params(labelsize=8)
        cbar.set_label(
            (
                "signed square\nroot crossnobis\ndistance"
                if args.signed_sqrt
                else "crossnobis\ndistance"
            ),
            fontsize=8,
        )
        orig_all = np.concatenate([orig for _, orig, _ in shepard_data])
        fitted_all = np.concatenate([fitted for _, _, fitted in shepard_data])
        # Descriptive embedding-fit diagnostics only; inference stays in mds.py.
        r = pearsonr(orig_all, fitted_all).statistic
        cosine_similarity = 1 - cosine(orig_all, fitted_all)
        print(f"Shepard pearson correlation: r = {r:.6f}")
        print(f"Shepard cosine similarity: {cosine_similarity:.6f}")

        # Reporting only: save the plotted dissimilarity-vs-embedding agreement.
        shepard_rows = []
        for roi, original, fitted in shepard_data:
            roi_r, _ = pearsonr(original, fitted)
            shepard_rows.append(
                dict(
                    roi=roi,
                    peak_time_reference=args.peak_time_reference,
                    peak_time_ms=int(peak_time[roi]),
                    n_distances=len(original),
                    pearson_r=float(roi_r),
                    cosine_similarity=float(1 - cosine(original, fitted)),
                )
            )
        shepard_rows.append(
            dict(
                roi="pooled",
                peak_time_reference=args.peak_time_reference,
                peak_time_ms="",
                n_distances=len(orig_all),
                pearson_r=float(r),
                cosine_similarity=float(cosine_similarity),
            )
        )
        pd.DataFrame(shepard_rows).to_csv(
            figure_dir
            / f"{prefix}shepard_stats_{n_components}d_{figure_fn}_ninit{args.n_init}.csv",
            index=False,
        )
        fig.subplots_adjust(
            left=0.06, right=0.995, bottom=0.12, top=0.88, wspace=0.12, hspace=0.32
        )
        fig.savefig(
            figure_dir
            / f"{prefix}peak_decoding_{n_components}d_{figure_fn}.{args.format}",
            bbox_inches="tight",
            dpi=200,
            transparent=False,
        )
        plt.close(fig)

        # Plot -100..450 ms every 50 ms at the default input spacing.
        times = summary_mds.time.values[10::5]
        time_groups = [
            group
            for group in np.array_split(times, args.timecourse_parts)
            if len(group)
        ]
        for i_part, times_part in enumerate(time_groups):
            fig_height_row = 2.4 if n_components == 2 else 2.2
            fig_height_timecourse = fig_height_row * len(times_part)
            fig = plt.figure(
                figsize=(fig_width, fig_height_timecourse), constrained_layout=False
            )
            gs = fig.add_gridspec(
                len(times_part),
                len(rois) + 1,
                width_ratios=np.ones(len(rois) + 1),
                wspace=0.15,
                hspace=0.10,
            )
            for i_time, time in enumerate(times_part):
                shepard_data = []
                for i_roi, roi in enumerate(rois):
                    dist = summary_mds.sel(roi=roi, time=time).values
                    dist_sym = 0.5 * (dist + dist.T)
                    np.fill_diagonal(dist_sym, 0)
                    embeddings, fitted_dist = fit_mds(
                        dist_sym, n_components, random_state=42, n_init=args.n_init
                    )
                    if args.align_rois:
                        embeddings = align_embedding(embeddings, reference)
                    ax = fig.add_subplot(
                        gs[i_time, i_roi],
                        projection="3d" if n_components == 3 else None,
                    )
                    plot_embedding_panel(
                        ax,
                        embeddings,
                        image_list,
                        categories,
                        roi_lim[roi],
                        roi,
                        zoom=0.02,
                        show_y=i_roi == 0,
                    )
                    if i_roi == 1:
                        if n_components == 2:
                            ax.text(
                                0.5,
                                1.18,
                                f"t = {time} ms",
                                transform=ax.transAxes,
                                ha="center",
                                va="bottom",
                                fontsize=11,
                                fontweight="bold",
                            )
                        else:
                            ax.text2D(
                                0.5,
                                1.12,
                                f"t = {time} ms",
                                transform=ax.transAxes,
                                ha="center",
                                va="bottom",
                                fontsize=11,
                                fontweight="bold",
                            )
                    shepard_data.append(
                        (
                            roi,
                            squareform(np.maximum(dist_sym, 0), checks=False),
                            squareform(fitted_dist, checks=False),
                        )
                    )
                plot_shepard_panel(
                    fig.add_subplot(gs[i_time, -1]),
                    shepard_data,
                    n_components,
                    distance_label,
                    show_legend=i_time == 0,
                )
            fig.subplots_adjust(
                left=0.04, right=0.995, bottom=0.03, top=0.985, wspace=0.06, hspace=0.18
            )
            suffix = f"_part{i_part + 1}" if args.timecourse_parts > 1 else ""
            fig.savefig(
                figure_dir
                / f"{prefix}timecourse_{n_components}d_{figure_fn}{suffix}.{args.format}",
                bbox_inches="tight",
                dpi=200,
                transparent=False,
            )
            plt.close(fig)
