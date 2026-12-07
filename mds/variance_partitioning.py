"""Fit variance models on raw crossnobis RDMs and plot their weights and fractions.

All model fitting uses raw crossnobis estimates of squared Mahalanobis distance.
Also save the combined V4 MDS/variance figure, using signed-square-root distances
ONLY for its MDS panels and raw distances for peak selection and variance fits.
"""

import argparse
import itertools
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.lines import Line2D
from scipy.optimize import nnls
from scipy.spatial.distance import cdist
from scipy import stats
from mne.stats import permutation_cluster_1samp_test
from tqdm import tqdm

from decoding._shared import ROOT
from exp_info import ROI_ORDER, ROI_VIEWS, get_roi_label, get_roi_map
from mds import RDM_METHOD
from utils import set_plot_font

set_plot_font()


def vectorize_rdm(rdm_da, conds):
    rdm_da = rdm_da.sel(cond1=conds, cond2=conds)

    if set(rdm_da.dims) != {"cond1", "cond2"}:
        raise ValueError(
            f"Expected a single cond1 x cond2 RDM, got dims={rdm_da.dims}, "
            f"shape={rdm_da.shape}"
        )

    rdm_da = rdm_da.transpose("cond1", "cond2")
    n_cond = len(conds)
    iu = np.triu_indices(n_cond, k=1)
    return rdm_da.values[iu]


def fit_model_weights_nnls(neural_rdm, model_rdms):
    """
    neural_rdm: session x time x cond1 x cond2 (raw dissimilarities)
    model_rdms: dict of {model_name: cond1 x cond2 model RDM}

    returns: session x time x model non-negative weights.
    """
    time_dim = [d for d in neural_rdm.dims if d not in ["session", "cond1", "cond2"]][0]
    neural_rdm = neural_rdm.transpose("session", time_dim, "cond1", "cond2")

    conds = neural_rdm.coords["cond1"].values
    n_cond = len(conds)
    iu = np.triu_indices(n_cond, k=1)

    model_names = list(model_rdms.keys())
    X = np.column_stack(
        [vectorize_rdm(model_rdms[name], conds) for name in model_names]
    )
    X = X / np.linalg.norm(X, axis=0, keepdims=True)
    Y = neural_rdm.values[..., iu[0], iu[1]]  # session x time x pair (raw scale)

    n_session, n_time, n_pair = Y.shape
    weights = np.full((n_session, n_time, len(model_names)), np.nan)

    for i_session in range(n_session):
        for i_time in range(n_time):
            y = Y[i_session, i_time, :]
            valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
            assert np.all(valid)

            beta, _ = nnls(X, y)
            weights[i_session, i_time, :] = beta

    return xr.DataArray(
        weights,
        dims=("session", time_dim, "model"),
        coords={
            "session": neural_rdm.coords["session"],
            time_dim: neural_rdm.coords[time_dim],
            "model": model_names,
        },
        name="model_weights_nnls",
    )


def _residual_maker(X, n):
    """I - P_X: projector onto the subspace orthogonal to the columns of X."""
    return np.eye(n) - X @ np.linalg.pinv(X)  # Moore–Penrose pseudoinverse


def commonality_partition(
    neural_rdm,
    model_rdms,
    model_names=("retinotopic", "object_presence"),
):
    """Four nested OLS designs with an intercept; fractions use total explained SS."""
    m_a, m_b = model_names
    tdim = [d for d in neural_rdm.dims if d not in ("session", "cond1", "cond2")][0]
    neural_rdm = neural_rdm.transpose("session", tdim, "cond1", "cond2")
    conds = neural_rdm.coords["cond1"].values
    iu = np.triu_indices(len(conds), 1)

    x_a = vectorize_rdm(model_rdms[m_a], conds)
    x_b = vectorize_rdm(model_rdms[m_b], conds)
    n = x_a.size
    one = np.ones((n, 1))

    X_0 = one
    X_a = np.column_stack([one, x_a])
    X_b = np.column_stack([one, x_b])
    X_f = np.column_stack([one, x_a, x_b])

    R_0, R_a, R_b, R_f = (_residual_maker(X, n) for X in (X_0, X_a, X_b, X_f))

    Y = neural_rdm.values[..., iu[0], iu[1]]  # (session, time, pair)
    n_bad = int((~np.isfinite(Y)).any(-1).sum())
    if n_bad:
        print(
            f"warning: {n_bad} session x time points contain non-finite "
            f"dissimilarities and will be NaN"
        )

    # SS_res(M) = ||(I - P_M) y||^2 = y' (I - P_M) y   (residual maker is idempotent & symmetric)
    def ss_res(R):
        # Y: session x times x pair; R:
        return np.einsum("stp,pq,stq->st", Y, R, Y, optimize=True)

    ss_tot = ss_res(R_0)  # SS_res of the intercept-only design
    ss_a = ss_res(R_a)  # SS_res with model a only
    ss_b = ss_res(R_b)  # SS_res with model b only
    ss_f = ss_res(R_f)  # SS_res of the full design
    ss_reg = ss_tot - ss_f  # SS explained by the full design

    with np.errstate(invalid="ignore", divide="ignore"):
        r2_full = ss_reg / ss_tot
        uniq_a = (ss_b - ss_f) / ss_tot  # adding a on top of b
        uniq_b = (ss_a - ss_f) / ss_tot  # adding b on top of a
        shared = (ss_tot + ss_f - ss_a - ss_b) / ss_tot
        frac_a = (ss_b - ss_f) / ss_reg
        frac_b = (ss_a - ss_f) / ss_reg
        frac_sh = (ss_tot + ss_f - ss_a - ss_b) / ss_reg

    dims = ("session", tdim)
    return xr.Dataset(
        {
            "ss_a": (dims, ss_a),
            "ss_b": (dims, ss_b),
            "ss_full": (dims, ss_f),
            "ss_explained": (dims, ss_reg),
            "ss_tot": (dims, ss_tot),
            "r2_full": (dims, r2_full),
            f"unique_{m_a}": (dims, uniq_a),
            f"unique_{m_b}": (dims, uniq_b),
            "shared": (dims, shared),
            f"frac_{m_a}": (dims, frac_a),
            f"frac_{m_b}": (dims, frac_b),
            "frac_shared": (dims, frac_sh),
        },
        coords={"session": neural_rdm.session, tdim: neural_rdm[tdim]},
    )


def add_image_ticks_tight(ax, thumbs, zoom=0.25, pad=2):
    """add_image_ticks with AnnotationBbox pad=0, so thumbnails fill the cell width."""
    for i, img in enumerate(thumbs):
        for xy, xybox, xyc, al in [
            ((0, i), (-pad, 0), ("axes fraction", "data"), (1, 0.5)),
            ((i, 0), (0, -pad), ("data", "axes fraction"), (0.5, 1)),
        ]:
            ax.add_artist(
                AnnotationBbox(
                    OffsetImage(img, zoom=zoom),
                    xy,
                    xybox=xybox,
                    pad=0,
                    xycoords=xyc,
                    boxcoords="offset points",
                    box_alignment=al,
                    frameon=False,
                    annotation_clip=False,
                )
            )


def plot_model_components(ax, weights, partition, *, fraction=False, legend=False):
    """Overlay both components for one region using the existing session SEM."""
    for model, label, linestyle in (
        ("retinotopic", "retinotopic", "-"),
        ("object_presence", "object presence", ":"),
    ):
        data = partition[f"frac_{model}"] if fraction else weights.sel(model=model)
        (time_dim,) = [d for d in data.dims if d != "session"]
        times = data[time_dim].values
        mean = data.mean("session")
        sem = data.std("session") / np.sqrt(data.sizes["session"])
        ax.plot(times, mean, color="black", linestyle=linestyle, lw=0.9, label=label)
        ax.fill_between(times, mean - sem, mean + sem, color="black", alpha=0.2, lw=0)
    ax.axvspan(0, 250, color="gray", alpha=0.22, lw=0)
    ax.set_xlim(times[0], times[-1])
    ax.set_xlabel("time from stimulus onset [ms]", fontsize=7)
    ax.set_ylabel(r"$U/R^2_\mathrm{full}$" if fraction else "model weight", fontsize=7)
    ax.tick_params(axis="both", labelsize=6, length=2, pad=1.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    if legend:
        ax.legend(fontsize=6, frameon=False, loc="upper left")


def plot_v4_mds_variance(
    summary,
    peak_time,
    image_list,
    weights,
    partitions,
    *,
    roi_lim,
    n_components=2,
    n_init=20,
    align_rois=True,
):
    """Rows are monkeys; columns are peak MDS, two weights, two unique fractions."""
    from mds.mds_plot import align_embedding, fit_mds, plot_embedding_panel

    rois = ROI_VIEWS[2][1]
    title_fontsize = 8
    fig = plt.figure(figsize=(5.4, 3.7), layout="constrained")
    fig.get_layout_engine().set(wspace=0.01, w_pad=0.015)
    gs = fig.add_gridspec(3, 3, width_ratios=(0.95, 1, 1), height_ratios=(0.12, 1, 1))
    legend_ax = fig.add_subplot(gs[0, 1:])
    legend_ax.set_axis_off()
    legend_ax.legend(
        handles=[
            Line2D([], [], color="black", lw=0.9, label="retinotopic"),
            Line2D(
                [], [], color="black", lw=0.9, linestyle=":", label="object presence"
            ),
        ],
        loc="center",
        ncol=2,
        frameon=False,
        fontsize=8,
        handlelength=1.5,
        columnspacing=1,
    )
    curve_axes = {}
    reference = None
    if align_rois:
        roi = get_roi_map("M1", "TEO")
        dist = summary.sel(roi=roi, time=peak_time[roi]).values.copy()
        np.fill_diagonal(dist, 0)
        reference, _ = fit_mds(0.5 * (dist + dist.T), n_components, n_init=n_init)
    for row, roi in enumerate(rois):
        if not weights[roi].time.equals(summary.time):
            raise ValueError(f"{roi}: MDS and variance fits have different time grids")
        dist = summary.sel(roi=roi, time=peak_time[roi]).values.copy()
        dist = 0.5 * (dist + dist.T)
        np.fill_diagonal(dist, 0)
        embeddings, _ = fit_mds(dist, n_components, n_init=n_init)
        if reference is not None:
            embeddings = align_embedding(embeddings, reference)
        ax = fig.add_subplot(
            gs[row + 1, 0], projection="3d" if n_components == 3 else None
        )
        plot_embedding_panel(
            ax,
            embeddings,
            image_list,
            summary.cond1.values,
            roi_lim[roi],
            f"{peak_time[roi]:g}ms",
            zoom=0.015,
            show_y=True,
        )
        ax.set_title(
            ("Peak time\n" if row == 0 else "") + ax.get_title(),
            fontsize=title_fontsize,
        )
        ax.annotate(
            get_roi_label(roi),
            xy=(0, 0.5),
            xycoords="axes fraction",
            xytext=(-32, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            rotation=0,
            fontsize=title_fontsize,
            annotation_clip=False,
        )
        for col in (1, 2):
            panel = fig.add_subplot(gs[row + 1, col], sharey=curve_axes.get(col))
            curve_axes[col] = panel
            plot_model_components(
                panel, weights[roi], partitions[roi], fraction=col == 2
            )
            if row == 0:
                panel.set_title(
                    (
                        "model component weight"
                        if col == 1
                        else "unique / total\nexplained variance"
                    ),
                    fontsize=title_fontsize,
                )
    return fig


def plot_mean_sem(ax, curves, ylabel, labelpad=0):
    for roi in roi_list:
        x = curves[roi]
        t = x[TIME_DIM].values
        m = x.mean("session")
        s = x.std("session") / np.sqrt(x.sizes["session"])
        ax.plot(t, m, color=roi_colors[roi], lw=0.9, label=get_roi_label(roi))
        ax.fill_between(t, m - s, m + s, color=roi_colors[roi], alpha=0.2, lw=0)
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.axvspan(0, 250, color="gray", alpha=0.22, lw=0)
    ax.set_xlim(times[0], times[-1])  # no 5% padding beyond the timecourse
    ax.set_ylabel(ylabel, fontsize=FS_LABEL, labelpad=labelpad)
    ax.tick_params(axis="both", labelsize=FS_TICK, length=2, pad=1.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def add_sig_bars(ax, var, label):
    post = times >= 0
    y0, y1 = ax.get_ylim()
    span = y1 - y0
    posteriors = [r for r in ROI_ORDER[1:] if r in roi_list]
    for k, te in enumerate(posteriors):
        v4 = "V4" if "V4" in roi_list else dict(zip(ROI_ORDER[1:], ROI_VIEWS[2][1]))[te]
        shared = np.intersect1d(
            roi_common[te].session.values, roi_common[v4].session.values
        )
        if shared.size < 2:
            raise ValueError(
                f"{te}: need at least two paired V4 sessions for the cluster test"
            )
        diff = (
            (
                roi_common[te][var].sel(session=shared)
                - roi_common[v4][var].sel(session=shared)
            )
            .isel(time=post)
            .values
        )
        if not np.isfinite(diff).all():
            raise ValueError(
                f"{te} {var}: nonfinite paired fractions; check zero explained SS. "
                "No time points or sessions are dropped from the cluster test."
            )
        threshold = stats.t.ppf(1 - 0.05 / 2, shared.size - 1)
        t_obs, clusters, pvalues, _ = permutation_cluster_1samp_test(
            diff,
            threshold=threshold,
            n_permutations=1000,
            tail=0,
            out_type="mask",
            verbose=False,
            seed=args.seed,
        )
        mask = np.zeros(times.shape, dtype=bool)
        post_mask = np.zeros(diff.shape[1:], dtype=bool)
        for cluster, pvalue in zip(clusters, pvalues):
            cluster_mask = np.zeros(diff.shape[1:], dtype=bool)
            cluster_mask[cluster] = True
            cluster_times = times[post][cluster_mask]
            direction = (
                f"{te} > {v4}" if t_obs[cluster_mask].sum() > 0 else f"{te} < {v4}"
            )
            cluster_results.append(
                dict(
                    model=var.removeprefix("frac_"),
                    comparison=f"{te}-{v4}",
                    n=len(shared),
                    direction=direction,
                    seed=args.seed,
                    onset_ms=cluster_times[0],
                    offset_ms=cluster_times[-1],
                    p=pvalue,
                    significant=pvalue < 0.05,
                )
            )
            if pvalue < 0.05:
                post_mask[cluster] = True
                print(
                    f"  {label}: {direction}  onset {cluster_times[0]:.0f} ms, "
                    f"offset {cluster_times[-1]:.0f} ms, "
                    f"cluster p = {np.round([pvalue], 4).tolist()}"
                )
        mask[post] = post_mask
        y = np.full(times.shape, np.nan)
        y[mask] = y1 + span * (0.06 + 0.07 * k)
        ax.plot(times, y, color=roi_colors[te], lw=1.3, solid_capstyle="butt")
        if not mask.any():
            print(
                f"  {label}: {te} - {v4}  no significant cluster "
                f"(min attainable p = {2.0 ** (1 - shared.size):.4f})"
            )
    if posteriors:
        ax.set_ylim(y0, y1 + span * (0.06 + 0.07 * len(posteriors)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mds-dir", type=Path, default=ROOT / "output/mds")
    parser.add_argument(
        "--category-path", type=Path, default=ROOT / "neural_data/metadata/category.nc"
    )
    parser.add_argument("--stimulus-dir", type=Path, default=ROOT / "neural_data/stimuli")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "output/mds/variance_partitioning"
    )
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "figures/fig4")
    parser.add_argument(
        "--v4-only",
        action="store_true",
        help="Run raw-distance fits/statistics and save only the combined V4 MDS/variance figure",
    )
    parser.add_argument(
        "--n-components",
        type=int,
        choices=(2, 3),
        default=2,
        help="Dimensions of the combined figure's MDS panels (default: 2)",
    )
    parser.add_argument(
        "--n-init",
        type=int,
        default=20,
        help="MDS starts for the combined figure (default: 20); no effect on variance fitting",
    )
    parser.add_argument(
        "--align-rois",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rotate/reflect the combined figure's MDS panels to M1 TEO (default: enabled)",
    )
    parser.add_argument(
        "--format",
        choices=("pdf", "svg"),
        default="pdf",
        help="Figure file type (default: pdf)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Permutation seed; default: 42"
    )
    args = parser.parse_args()
    if args.n_init < 1:
        parser.error("--n-init must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = args.figure_dir
    figure_dir.mkdir(parents=True, exist_ok=True)
    # Least-squares modeling uses raw crossnobis squared distances; MDS can use signed roots.
    fn = RDM_METHOD
    roi_list = list(ROI_ORDER)
    roi_colors = dict(zip(ROI_ORDER, ("#636f81", "#a71b16", "#f8372e")))
    roi_colors.update({"V4_1": "#636f81", "V4_2": "#80a5c4"})
    roi_rdms = {}
    for roi in roi_list:
        path = args.mds_dir / f"roi_rdm_timecourse_{roi}_{fn}.nc"
        if not path.exists():
            raise FileNotFoundError(f"{path}: run python -m mds.mds first")
        roi_rdms[roi] = xr.load_dataarray(path)
        if roi_rdms[roi].attrs.get("distance_transform", "none") != "none":
            raise ValueError(
                f"{path}: variance partitioning requires untransformed crossnobis RDMs"
            )
    xr.align(*roi_rdms.values(), join="exact", exclude="session")
    for monkey, roi in (("M1", "V4_1"), ("M2", "V4_2")):
        sessions = [
            s for s in roi_rdms["V4"].session.values if s.startswith(monkey + "_")
        ]
        if not sessions:
            raise ValueError(f"Missing {monkey} V4 sessions")
        roi_rdms[roi] = roi_rdms["V4"].sel(session=sessions)
    roi_list += ["V4_1", "V4_2"]
    category_cond_idx = xr.load_dataarray(args.category_path)
    categories = category_cond_idx.front.values
    category_combos = list(itertools.permutations(categories, 2))
    coords = ["A", "B", "AB", "BA", "deleted_AB", "deleted_BA"]
    coords_combos = list(itertools.combinations(coords, 2))
    stimulus_dir = args.stimulus_dir
    background_color = 128

    retinotopic_model = xr.DataArray(
        np.zeros(
            (
                len(category_combos),
                len(coords),
                len(coords),
            )
        ),
        dims=("category_combo", "cond1", "cond2"),
        coords={
            "category_combo": [f"{a}-{b}" for a, b in category_combos],
            "cond1": coords,
            "cond2": coords,
        },
    )

    for cat1, cat2 in tqdm(category_combos):
        category_combo = f"{cat1}-{cat2}"
        stim_idx = {}
        stim_idx["A"] = category_cond_idx.loc[cat1, cat1].item()
        stim_idx["B"] = category_cond_idx.loc[cat2, cat2].item()
        stim_idx["AB"] = category_cond_idx.loc[cat1, cat2].item()
        stim_idx["BA"] = category_cond_idx.loc[cat2, cat1].item()
        stim_idx["deleted_AB"] = f"{stim_idx['AB']}_partial"
        stim_idx["deleted_BA"] = f"{stim_idx['BA']}_partial"

        # load each condition once; precompute its foreground (non-background) mask
        imgs, fg = {}, {}
        for cond, sid in stim_idx.items():
            with Image.open(stimulus_dir / f"stimulus{sid}.bmp") as image:
                img = np.array(image.convert("RGB"))
            imgs[cond] = img
            fg[cond] = np.any(img != background_color, axis=-1)  # per-pixel foreground

        for cond1, cond2 in coords_combos:
            mask = fg[cond1] | fg[cond2]  # union of the two foregrounds
            changed = np.any(
                imgs[cond1] != imgs[cond2], axis=-1
            )  # pixel differs in any channel
            portion = (
                changed & mask
            ).sum() / mask.sum()  # foreground-only, foreground-normalized
            retinotopic_model.loc[category_combo, cond1, cond2] = portion
            retinotopic_model.loc[category_combo, cond2, cond1] = portion

    # object-evidence vectors, in the SAME order as `coords`
    #            [evidence_A, evidence_B]
    evidence = np.array(
        [
            [1.0, 0.0],  # A
            [0.0, 1.0],  # B
            [1.0, 1.0],  # AB
            [1.0, 1.0],  # BA
            [0.0, 0.5],  # deleted_AB = F_B  (visible fragment of B)
            [0.5, 0.0],  # deleted_BA = F_A  (visible fragment of A)
        ]
    )

    object_model = xr.DataArray(
        cdist(evidence, evidence, metric="cityblock"),
        dims=("cond1", "cond2"),
        coords={"cond1": coords, "cond2": coords},
    )

    object_model = object_model / 2.0

    model_rdms = {
        "retinotopic": retinotopic_model.mean("category_combo"),
        "object_presence": object_model,
    }
    # Report the correlation between the two model RDMs.
    model_corr = np.corrcoef(
        vectorize_rdm(model_rdms["retinotopic"], coords),
        vectorize_rdm(model_rdms["object_presence"], coords),
    )[0, 1]
    print(f"Retinotopic vs object-presence model RDM Pearson r = {model_corr:.6f}")
    xr.Dataset(model_rdms).to_netcdf(args.output_dir / f"model_rdms_{fn}.nc")
    roi_weights, roi_common = {}, {}
    summary = {}
    for roi in roi_list:
        roi_weights[roi] = fit_model_weights_nnls(roi_rdms[roi], model_rdms)
        roi_common[roi] = commonality_partition(roi_rdms[roi], model_rdms)
        roi_weights[roi].to_netcdf(args.output_dir / f"nnls_weights_{roi}_{fn}.nc")
        roi_common[roi].to_netcdf(args.output_dir / f"variance_partition_{roi}_{fn}.nc")
        for name, data in [("weight", roi_weights[roi])] + list(
            roi_common[roi].data_vars.items()
        ):
            summary[f"{roi}_{name}_mean"] = data.mean("session")
            summary[f"{roi}_{name}_sem"] = data.std("session") / np.sqrt(
                data.sizes["session"]
            )
    xr.Dataset(summary).to_netcdf(args.output_dir / f"session_summary_{fn}.nc")

    # Resize banana/human-face stimulus thumbnails for the model-RDM tick labels.
    cat1, cat2 = "banana", "human_face"
    A = category_cond_idx.loc[cat1, cat1].item()
    B = category_cond_idx.loc[cat2, cat2].item()
    AB = category_cond_idx.loc[cat1, cat2].item()
    BA = category_cond_idx.loc[cat2, cat1].item()
    sid_by_cond = {
        "A": A,
        "B": B,
        "AB": AB,
        "BA": BA,
        "deleted_AB": f"{AB}_partial",
        "deleted_BA": f"{BA}_partial",
    }
    cond_order = list(object_model.cond1.values)
    thumbs = []
    image_list = []
    for cond in cond_order:
        with Image.open(stimulus_dir / f"stimulus{sid_by_cond[cond]}.bmp") as image:
            image_list.append(np.asarray(image).copy())
            thumbs.append(np.array(image.convert("RGB").resize((64, 64))))

    # Only the combined figure's MDS geometry uses a display transform. Its
    # variance panels consume the raw-distance fits computed above, without refitting.
    from mds.mds_plot import display_summary, load_summary

    raw_summary = load_summary(args.mds_dir / f"summary_rdm_timecourse_{fn}.nc")
    display = display_summary(raw_summary)
    peak_time = (
        raw_summary.mean(("cond1", "cond2")).idxmax("time").to_series().to_dict()
    )
    fig = plot_v4_mds_variance(
        display,
        peak_time,
        image_list,
        roi_weights,
        roi_common,
        roi_lim={roi: 1.2 for roi in display.roi.values},
        n_components=args.n_components,
        n_init=args.n_init,
        align_rois=args.align_rois,
    )
    figure_fn = fn + "_sqrt" + ("_aligned" if args.align_rois else "") + "_rawpeak"
    combined_path = figure_dir / (
        f"supp_fig4_v4_only_mds_variance_{args.n_components}d_{figure_fn}.{args.format}"
    )
    fig.savefig(combined_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(combined_path)
    if args.v4_only:
        sys.exit(0)

    TIME_DIM = [d for d in roi_common["V4"].dims if d != "session"][0]
    times = roi_common["V4"][TIME_DIM].values

    STIM_ONSET_MS = 0.0
    FS_TITLE, FS_LABEL, FS_TICK, FS_CELL, FS_LEG = 8.5, 7, 6, 5, 6.5

    COL_TITLES = [
        "model RDM components",
        "model component weight",
        "unique / total explained variance",
    ]
    ROWS = [
        (
            "retinotopic",
            r"$w_\mathrm{ret}$",
            r"$U_\mathrm{ret}/R^2_\mathrm{full}$",
            "retinotopic\ncomponent",
        ),
        (
            "object_presence",
            r"$w_\mathrm{obj}$",
            r"$U_\mathrm{obj}/R^2_\mathrm{full}$",
            "object presence\ncomponent",
        ),
    ]

    for view, roi_list in ROI_VIEWS:
        prefix = f"supp_fig4_{view}_" if view else ""
        cluster_results = []
        if view == "v4_only":
            print("V4-only view: descriptive curves; no between-monkey cluster tests")
        # Use a 7.08 x 3.3-inch canvas for the two model-component rows.
        fig = plt.figure(figsize=(7.08, 3.3), dpi=200)
        gs = fig.add_gridspec(
            2,
            3,
            width_ratios=[1.1, 1, 1],
            wspace=0.3,
            hspace=0.35,
            left=0.03,
            right=0.95,
            top=0.95,
            bottom=0.05,
        )

        for i, (mkey, wlab, flab, pretty) in enumerate(ROWS):
            # ---- column 0: model RDM, with the row name as a rotated label on the left ----
            ax_rdm = fig.add_subplot(gs[i, 0])
            R = model_rdms[mkey].sel(cond1=cond_order, cond2=cond_order).values
            im = ax_rdm.imshow(R, cmap="Greys", vmin=R.min(), vmax=R.max())
            thr = (R.min() + R.max()) / 2
            for a in range(len(cond_order)):
                for b in range(len(cond_order)):
                    ax_rdm.text(
                        b,
                        a,
                        f"{R[a, b]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=FS_CELL,
                        color="white" if R[a, b] > thr else "black",
                    )
            ax_rdm.set_xticks(range(len(cond_order)))
            ax_rdm.set_yticks(range(len(cond_order)))
            ax_rdm.set_xticklabels([])
            ax_rdm.set_yticklabels([])
            ax_rdm.tick_params(length=0)
            add_image_ticks_tight(ax_rdm, thumbs, zoom=0.24, pad=0.6)
            ax_rdm.set_ylabel(
                pretty, fontsize=FS_TITLE, labelpad=26
            )  # row name, rotated 90 deg
            cb = fig.colorbar(im, ax=ax_rdm, fraction=0.046, pad=0.02)
            cb.ax.tick_params(labelsize=FS_TICK, length=1.5, pad=1)
            cb.outline.set_linewidth(0.4)

            # ---- column 1: NNLS weights (within-region units) ----
            ax_w = fig.add_subplot(gs[i, 1])
            plot_mean_sem(
                ax_w,
                {r: roi_weights[r].sel(model=mkey) for r in roi_list},
                wlab,
                labelpad=0,
            )
            if i == 0:
                ax_w.legend(
                    fontsize=FS_LEG,
                    loc="upper left",
                    frameon=False,
                    handlelength=1.0,
                    borderpad=0.2,
                    labelspacing=0.25,
                )

            # ---- column 2: unique / total explained variance, with paired ROI tests ----
            ax_f = fig.add_subplot(gs[i, 2])
            var = f"frac_{mkey}"
            plot_mean_sem(
                ax_f, {r: roi_common[r][var] for r in roi_list}, flab, labelpad=2.5
            )
            print(f"{pretty}:")
            add_sig_bars(ax_f, var, pretty)

            # column titles on the top row only
            if i == 0:
                for a, ct in zip((ax_rdm, ax_w, ax_f), COL_TITLES):
                    a.set_title(ct, fontsize=FS_TITLE)
            if i == len(ROWS) - 1:
                for a in (ax_w, ax_f):
                    a.set_xlabel("time from stimulus onset [ms]", fontsize=FS_LABEL)
        fig.savefig(
            figure_dir / f"{prefix}variance_fraction_{fn}.{args.format}",
            dpi=400,
            bbox_inches="tight",
        )
        plt.close(fig)
        pd.DataFrame(
            cluster_results,
            columns=[
                "model",
                "comparison",
                "direction",
                "n",
                "seed",
                "onset_ms",
                "offset_ms",
                "p",
                "significant",
            ],
        ).to_csv(
            args.output_dir / f"{prefix}paired_cluster_stats_{fn}.csv", index=False
        )
