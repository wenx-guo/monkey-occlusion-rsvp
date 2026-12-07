"""Figure 2 cross-temporal decoding matrices and same-time curves."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.transforms import Bbox
from exp_info import ROI_VIEWS, get_roi_label, get_roi_map
from utils import get_significant_mask, set_plot_font
from ._shared import ROOT

set_plot_font()


def _record_temporal_clusters(
    rows, roi, contrast, times, values, clusters, p_values, baseline=0
):
    """Summarize significant one-dimensional cluster windows."""
    for cluster, p in zip(clusters, p_values):
        if p < 0.05:
            # MNE returns a one-dimensional cluster as a tuple of one time index.
            time_index = cluster[0]
            window = times[time_index]
            rows.append(
                dict(
                    roi=roi,
                    contrast=contrast,
                    n_sessions=values.shape[0],
                    onset_ms=float(window[0]),
                    offset_ms=float(window[-1]),
                    p_corrected=float(p),
                    direction=(
                        "positive"
                        if (values[:, time_index] - baseline).mean() > 0
                        else "negative"
                    ),
                )
            )


def plot_cross_temporal_accuracy(
    component_ctds,
    p_threshold=0.05,
    supplement=False,
    rois=ROI_VIEWS[0][1],
    component_same_time=None,
):
    if component_same_time is None:
        # Use the CTD diagonal when separate same-time results are not supplied.
        component_same_time = {}
        for monkey, components in component_ctds.items():
            component_same_time[monkey] = {}
            for component, data in components.items():
                index = xr.DataArray(np.arange(data.sizes["time_1"]), dims="time")
                component_same_time[monkey][component] = data.isel(
                    time_1=index,
                    time_2=index,
                ).assign_coords(time=data.time_1.values)
    fs_title = 9
    fs_row_label = 8
    fs_axis_label = 7
    fs_axis_label_small = 6
    fs_tick = 5
    fs_cbar = 5
    fs_legend = 6
    linewidth = 0.6
    monkeys = ["M1", "M2"]
    components = sorted(list(component_ctds[monkeys[0]].keys()), reverse=True)
    same_time_acc_store = {component: {} for component in components}
    same_time_clusters = []
    # Export each monkey's V4 statistics alongside the pooled-V4 figure.
    extra_v4_rois = (
        [get_roi_map(monkey, "V4", separate_v4=True) for monkey in monkeys]
        if "V4" in rois
        else []
    )
    v4_only = tuple(rois) == ROI_VIEWS[2][1]
    if v4_only:
        fs_title, fs_row_label = 12, 11
        fs_axis_label, fs_axis_label_small = 10, 10
        fs_tick, fs_cbar, fs_legend = 7, 7, 8
    columns = list(rois)
    column_titles = {roi: get_roi_label(roi) for roi in rois}
    for monkey in monkeys:
        posterior = get_roi_map(monkey, "TEO")
        if posterior in rois:
            v4 = get_roi_map(monkey, "V4", separate_v4="V4" not in rois)
            difference = f"{v4} - {posterior}"
            columns.insert(columns.index(posterior) + 1, difference)
            column_titles[difference] = f"V4 - {posterior}\n(within {monkey})"
    if v4_only:
        fig, panels = plt.subplots(2, 3, figsize=(7.7, 4.5), layout="constrained")
        fig.get_layout_engine().set(wspace=0.06, w_pad=0.02)
        # Retain the logical [analysis, ROI] indexing used by the plotting code.
        ax = panels.T
        for panel, title in zip(
            panels[0],
            (
                "same-time decoding",
                "cross-temporal\n(front object)",
                "cross-temporal\n(back object)",
            ),
        ):
            panel.set_title(title, fontsize=fs_title)
        for panel, roi in zip(panels[:, 0], rois):
            panel.text(
                -0.30,
                0.5,
                get_roi_label(roi),
                transform=panel.transAxes,
                rotation=0,
                ha="right",
                va="center",
                fontsize=fs_row_label,
            )
    else:
        fig, ax = plt.subplots(
            len(components) + 1,
            len(columns),
            figsize=(7.08 * len(columns) / 5, 4.3),
            gridspec_kw={
                "height_ratios": [1, 1, 0.7] if supplement else [0.8, 1, 1],
                "width_ratios": np.ones(len(columns)),
            },
            layout="constrained",
        )
    if supplement and not v4_only:
        ax = ax[[2, 0, 1], :]
    for i_comp, component in enumerate(components, start=1):
        available_ctd = {}
        available_same_time = {}
        v4_component_ctd = xr.concat(
            [component_ctds[monkey][component].sel(roi="V4") for monkey in monkeys],
            dim="session",
        ).mean(dim="stim_pair")
        available_ctd["V4"] = v4_component_ctd
        available_same_time["V4"] = xr.concat(
            [
                component_same_time[monkey][component].sel(roi="V4")
                for monkey in monkeys
            ],
            dim="session",
            join="exact",
        ).mean(dim="stim_pair")
        roi = "TEO"
        for monkey in monkeys:
            roi_name = get_roi_map(monkey, roi)
            available_ctd[roi_name] = (
                component_ctds[monkey][component].sel(roi=roi).mean(dim="stim_pair")
            )
            v4_name = get_roi_map(monkey, "V4", separate_v4=True)
            available_ctd[v4_name] = (
                component_ctds[monkey][component].sel(roi="V4").mean(dim="stim_pair")
            )
            for name, region in ((roi_name, "TEO"), (v4_name, "V4")):
                available_same_time[name] = (
                    component_same_time[monkey][component]
                    .sel(roi=region)
                    .mean(dim="stim_pair")
                )
            difference_name = f"{'V4' if 'V4' in rois else v4_name} - {roi_name}"
            same_time_acc_store[component][difference_name] = (
                available_same_time[v4_name].values
                - available_same_time[roi_name].values
            )
        combined_ctd = {roi: available_ctd[roi] for roi in rois}
        for roi in (*rois, *extra_v4_rois):
            same_time_acc_store[component][roi] = available_same_time[roi].values
        vmin = min(data.mean("session").min().item() for data in combined_ctd.values())
        vmax = max(data.mean("session").max().item() for data in combined_ctd.values())
        times = available_same_time["V4"].time.values
        obj_type = component.split("_")[0]
        row_label = f"cross-temporal\n({obj_type} objects)"
        # All single-region GAT contours use the TEO session count for threshold df;
        # temporal traces use their own session count.
        pooled_v4_dof = available_ctd[get_roi_map("M1", "TEO")].sizes["session"] - 1
        if "V4" in rois:
            print(
                f"All single-region GAT contour threshold degrees of freedom: {pooled_v4_dof} "
                "(for visualization purpose only)"
            )
        for i_roi, roi in enumerate(combined_ctd.keys()):
            col = columns.index(roi)
            roi_ctd = combined_ctd[roi].mean(dim="session")
            roi_ctd_sessions = combined_ctd[roi]
            baseline_ctd = 0.5
            mask = get_significant_mask(
                roi_ctd_sessions,
                baseline_ctd,
                p_threshold=p_threshold,
                df=pooled_v4_dof,
                one_sided=True,
            )
            im = ax[i_comp, col].imshow(
                roi_ctd,
                origin="lower",
                extent=[
                    roi_ctd.time_2.min(),
                    roi_ctd.time_2.max(),
                    roi_ctd.time_1.min(),
                    roi_ctd.time_1.max(),
                ],
                aspect="equal",
                cmap="plasma",
                vmin=vmin,
                vmax=vmax,
            )
            ax[i_comp, col].set_xlabel(
                "test time [ms]", fontsize=fs_axis_label, labelpad=0
            )
            if (v4_only and i_comp == 1) or (not v4_only and col == 0):
                ax[i_comp, col].set_ylabel(
                    "train time [ms]", labelpad=2, fontsize=fs_axis_label
                )
            else:
                ax[i_comp, col].set_yticklabels([])
                ax[i_comp, col].tick_params(axis="y", length=0)
            for t in [0, 250]:
                ax[i_comp, col].axvline(
                    x=t, color="white", linestyle="--", linewidth=linewidth
                )
                ax[i_comp, col].axhline(
                    y=t, color="white", linestyle="--", linewidth=linewidth
                )
            if supplement and not v4_only and i_comp == 1:
                ax[i_comp, col].set_title(column_titles[roi], fontsize=fs_title)
            if i_roi == 0 and not v4_only:
                ax[i_comp, col].text(
                    -0.7,
                    0.5,
                    row_label,
                    transform=ax[i_comp, col].transAxes,
                    ha="center",
                    va="center",
                    rotation=90,
                    fontsize=fs_row_label,
                )
            divider = make_axes_locatable(ax[i_comp, col])
            cax = divider.append_axes("right", size="7%", pad=0.07)
            cbar = fig.colorbar(im, cax=cax)
            cbar.ax.set_title("accuracy", fontsize=fs_cbar, pad=2)
            cbar.ax.tick_params(
                labelsize=fs_tick - 0.5 if v4_only else fs_tick,
                length=2,
                width=0.5,
                pad=1,
            )
            if mask.any():
                ax[i_comp, col].contour(
                    roi_ctd.time_2.values,
                    roi_ctd.time_1.values,
                    mask.astype(int),
                    levels=[0.5],
                    colors="white",
                    linewidths=0.6,
                    linestyles="-",
                )
        for monkey in monkeys:
            posterior = get_roi_map(monkey, "TEO")
            if posterior not in rois:
                continue
            v4 = get_roi_map(monkey, "V4", separate_v4="V4" not in rois)
            col = columns.index(f"{v4} - {posterior}")
            roi_ctd_diff_sessions = (
                component_ctds[monkey][component].sel(roi="V4")
                - component_ctds[monkey][component].sel(roi="TEO")
            ).mean(dim="stim_pair")
            roi_ctd_diff = roi_ctd_diff_sessions.mean(dim="session")
            bound = max(abs(roi_ctd_diff.min().item()), abs(roi_ctd_diff.max().item()))
            im = ax[i_comp, col].imshow(
                roi_ctd_diff,
                origin="lower",
                extent=[
                    roi_ctd_diff.time_2.min(),
                    roi_ctd_diff.time_2.max(),
                    roi_ctd_diff.time_1.min(),
                    roi_ctd_diff.time_1.max(),
                ],
                aspect="equal",
                cmap="bwr",
                vmin=-bound,
                vmax=bound,
            )
            ax[i_comp, col].set_xlabel(
                "test time [ms]", fontsize=fs_axis_label, labelpad=0
            )
            ax[i_comp, col].set_yticklabels([])
            ax[i_comp, col].tick_params(axis="y", length=0)
            for t in [0, 250]:
                ax[i_comp, col].axvline(
                    x=t, color="black", linestyle="--", linewidth=0.6
                )
                ax[i_comp, col].axhline(
                    y=t, color="black", linestyle="--", linewidth=0.6
                )
            if supplement and i_comp == 1:
                title = column_titles[f"{v4} - {posterior}"]
                ax[i_comp, col].set_title(title, fontsize=fs_title)
            divider = make_axes_locatable(ax[i_comp, col])
            cax = divider.append_axes("right", size="7%", pad=0.07)
            cbar = fig.colorbar(im, cax=cax)
            cbar.ax.text(
                0.5,
                1.02,
                f"{get_roi_label(v4)} higher",
                ha="left",
                va="bottom",
                transform=cbar.ax.transAxes,
                fontsize=fs_cbar,
            )
            cbar.ax.text(
                0.7,
                -0.02,
                f"{get_roi_map(monkey, 'TEO')}\nhigher",
                ha="left",
                va="top",
                transform=cbar.ax.transAxes,
                fontsize=fs_cbar,
            )
            cbar.ax.tick_params(labelsize=fs_tick, length=2, width=0.5, pad=1)
            baseline_diff = 0
            mask = get_significant_mask(
                roi_ctd_diff_sessions,
                baseline_diff,
                p_threshold=p_threshold,
                df=roi_ctd_diff_sessions.sizes["session"] - 1,
                one_sided=False,
            )
            if mask.any():
                ax[i_comp, col].contour(
                    roi_ctd_diff.time_2.values,
                    roi_ctd_diff.time_1.values,
                    mask.astype(int),
                    levels=[0.5],
                    colors="black",
                    linewidths=linewidth,
                    linestyles="-",
                )
    colors = {"front": "tab:blue", "back": "tab:orange"}
    for pos in ["front", "back"]:
        for i_roi, roi in enumerate(columns):
            diag_acc = same_time_acc_store[f"{pos}_dif_only"][roi]
            diag_base = 0 if "-" in roi else 0.5
            mask, clusters, p_values = get_significant_mask(
                diag_acc,
                diag_base,
                times=times,
                p_threshold=p_threshold,
                df=diag_acc.shape[0] - 1,
                one_sided=False if "-" in roi else True,
                return_clusters=True,
            )
            contrast = f"{pos}_vs_zero" if "-" in roi else f"{pos}_vs_chance"
            _record_temporal_clusters(
                same_time_clusters,
                roi,
                contrast,
                times,
                diag_acc,
                clusters,
                p_values,
                baseline=diag_base,
            )
            mean = diag_acc.mean(axis=0)
            ste = diag_acc.std(axis=0, ddof=1) / np.sqrt(diag_acc.shape[0])
            ax_curr = ax[0, i_roi]
            ax_curr.plot(
                times,
                mean,
                label=f"{pos} objects",
                color=colors[pos],
                linewidth=linewidth + 0.2,
            )
            ax_curr.fill_between(
                times, mean - ste, mean + ste, alpha=0.3, color=colors[pos]
            )
            sig_y = np.full(times.shape, np.nan)
            if "-" not in roi:
                ax_curr.set_ylim(0.45, 0.9)
                bar_height = 0.49 if pos == "front" else 0.48
                chance, ylabel = (0.5, "decoding accuracy")
            else:
                ax_curr.set_ylim(-0.2, 0.2)
                bar_height = -0.01 if pos == "front" else -0.02
                chance, ylabel = (0.0, "accuracy difference")
            ax_curr.axhline(
                chance, color="dimgray", linestyle="--", linewidth=linewidth
            )
            ax_curr.set_ylabel(ylabel, fontsize=fs_axis_label_small)
            sig_y[mask] = bar_height
            ax_curr.plot(
                times, sig_y, color=colors[pos], linewidth=linewidth, linestyle="-"
            )
            ax_curr.set_xlabel(
                (
                    "time from stimulus onset [ms]"
                    if v4_only
                    else "time from\nstimulus onset [ms]"
                ),
                fontsize=fs_axis_label,
                labelpad=2,
            )
            ax_curr.axvspan(0, 250, color="lightgray", alpha=0.5)
            if not supplement and not v4_only:
                ax_curr.set_title(column_titles[roi], fontsize=fs_title, pad=15)
    label = "same-time decoding\n(train = test time)"
    if not v4_only:
        ax[0, 0].text(
            -0.6,
            0.5,
            label,
            transform=ax[0, 0].transAxes,
            ha="center",
            va="center",
            fontsize=fs_row_label,
            rotation=90,
        )
    handles, labels = ax[0, 0].get_legend_handles_labels()
    if v4_only:
        ax[0, 0].set_title("same-time decoding", fontsize=fs_title, pad=22)
        ax[0, 0].legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            borderaxespad=0,
            frameon=False,
            fontsize=fs_legend,
        )
    else:
        fig.legend(
            handles,
            labels,
            loc="upper left" if supplement else "lower left",
            bbox_to_anchor=(0, 1.55) if supplement else (0, 0.98),
            bbox_transform=ax[0, 0].transAxes,
            ncol=2,
            frameon=False,
            fontsize=fs_legend,
            handlelength=2,
            columnspacing=1.2,
        )
    for i_roi, roi in enumerate(columns):
        if "-" in roi:
            continue
        diff = (
            same_time_acc_store["front_dif_only"][roi]
            - same_time_acc_store["back_dif_only"][roi]
        )
        baseline_diff = 0
        mask, clusters, p_values = get_significant_mask(
            diff,
            baseline_diff,
            times=times,
            p_threshold=p_threshold,
            df=diff.shape[0] - 1,
            one_sided=False,
            return_clusters=True,
        )
        _record_temporal_clusters(
            same_time_clusters,
            roi,
            "front_minus_back",
            times,
            diff,
            clusters,
            p_values,
        )
        sig_y = np.full(times.shape, np.nan)
        sig_y[mask] = 0.87
        ax[0, i_roi].plot(
            times, sig_y, color="black", linewidth=linewidth, linestyle="-"
        )
    for ax1 in ax.flatten():
        ax1.tick_params(
            axis="both", which="major", labelsize=fs_tick, length=2, width=0.5, pad=1
        )
    if v4_only:
        for row in range(len(rois)):
            heatmap = ax[1, row]

            def match_heatmap_height(panel, renderer, reference=heatmap):
                # The divider reserves colorbar space before sizing the square image.
                bounds = reference.get_axes_locator()(reference, renderer)
                slot = panel.get_position(original=True)
                # Move only the same-time panel toward the first heatmap.
                right = bounds.x0 - 0.45 / panel.figure.get_figwidth()
                return Bbox.from_extents(
                    right - slot.width, bounds.y0, right, bounds.y1
                )

            ax[0, row].set_axes_locator(match_heatmap_height)
    for roi in extra_v4_rois:
        front = same_time_acc_store["front_dif_only"][roi]
        back = same_time_acc_store["back_dif_only"][roi]
        for contrast, values, baseline, one_sided in (
            ("front_vs_chance", front, 0.5, True),
            ("back_vs_chance", back, 0.5, True),
            ("front_minus_back", front - back, 0, False),
        ):
            _, clusters, p_values = get_significant_mask(
                values,
                baseline,
                times=times,
                p_threshold=p_threshold,
                df=values.shape[0] - 1,
                one_sided=one_sided,
                return_clusters=True,
            )
            _record_temporal_clusters(
                same_time_clusters,
                roi,
                contrast,
                times,
                values,
                clusters,
                p_values,
                baseline=baseline,
            )
    columns = [
        "roi",
        "contrast",
        "n_sessions",
        "onset_ms",
        "offset_ms",
        "p_corrected",
        "direction",
    ]
    return fig, pd.DataFrame(same_time_clusters, columns=columns)


def load_component_results(
    input_dir, session_ids_by_monkey=None, *, reference_dir=None
):
    """Load paired sessions on one exact grid; optionally validate against CTD files."""
    same_time = reference_dir is not None
    component_ctds = {monkey: {} for monkey in ("M1", "M2")}
    for monkey in component_ctds:
        session_ids = (
            session_ids_by_monkey[monkey]
            if session_ids_by_monkey
            else sorted(
                path.name.split("_")[1]
                for path in input_dir.glob(f"{monkey}_????????_V4_front_dif_only.xr")
            )
        )
        if len(session_ids) < 2:
            raise ValueError(
                f"{monkey}: Figure 2 group statistics require at least two paired sessions"
            )
        for component in ("front_dif_only", "back_dif_only"):
            sessions = []
            for date in session_ids:
                arrays = [
                    xr.load_dataarray(
                        input_dir / f"{monkey}_{date}_{roi}_{component}.xr",
                        decode_timedelta=False,
                    )
                    for roi in ("V4", "TEO")
                ]
                for roi, data in zip(("V4", "TEO"), arrays):
                    expected_dims = (
                        ("stim_pair", "time")
                        if same_time
                        else ("stim_pair", "time_1", "time_2")
                    )
                    if data.dims != expected_dims:
                        raise ValueError(
                            f"{monkey} {date} {roi} {component}: expected {expected_dims}"
                        )
                    for dim in expected_dims[1:]:
                        steps = np.diff(data[dim].values)
                        if (
                            not len(steps)
                            or not np.isfinite(steps).all()
                            or steps[0] <= 0
                            or not np.allclose(steps, steps[0], rtol=1e-5, atol=1e-6)
                        ):
                            raise ValueError(
                                f"{monkey} {date} {roi}: need a regular increasing {dim} grid"
                            )
                    if same_time:
                        with xr.open_dataarray(
                            reference_dir / f"{monkey}_{date}_{roi}_{component}.xr",
                            decode_timedelta=False,
                        ) as reference:
                            if not data.stim_pair.equals(reference.stim_pair):
                                raise ValueError(
                                    "Same-time and CTD stimulus pairs disagree"
                                )
                            for key in (
                                "classifier",
                                "population",
                                "n_neurons",
                                "num_subsamples",
                                "subsample_seed",
                            ):
                                if data.attrs.get(key) != reference.attrs.get(key):
                                    raise ValueError(
                                        f"Same-time and CTD metadata disagree: {key}"
                                    )
                            if not np.array_equal(
                                data.time.values[[0, -1]],
                                reference.time_1.values[[0, -1]],
                            ):
                                raise ValueError(
                                    "Same-time and CTD time bounds disagree"
                                )
                sessions.append(
                    xr.concat(
                        arrays,
                        dim=xr.IndexVariable("roi", ["V4", "TEO"]),
                        join="exact",
                        coords="minimal",
                        compat="override",
                    )
                )
            component_ctds[monkey][component] = xr.concat(
                sessions,
                dim=xr.IndexVariable(
                    "session", [f"{monkey}_{date}" for date in session_ids]
                ),
                join="exact",
                coords="minimal",
                compat="override",
            )
    # All sessions/components must use one grid; never interpolate results.
    reference = component_ctds["M1"]["front_dif_only"]
    time_dims = ("time",) if same_time else ("time_1", "time_2")
    for components in component_ctds.values():
        for data in components.values():
            if any(not data[dim].equals(reference[dim]) for dim in time_dims):
                raise ValueError(
                    "Decoding files must use a common time grid and sampling interval"
                )
    return component_ctds


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=ROOT / "output/cross_temporal_decoding"
    )
    parser.add_argument(
        "--same-time-dir",
        type=Path,
        help="Same-time .xr directory; default: output/same_time_decoding/"
        "<classifier>/<population>/1ms",
    )
    parser.add_argument(
        "--same-time-source",
        choices=("same-time", "ctd-diagonal"),
        default="same-time",
        help="Use separate 1-ms same-time results by default; ctd-diagonal uses "
        "the sampling interval of the saved CTD matrix",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/fig2")
    parser.add_argument(
        "--cross-temporal-interval-ms",
        type=float,
        default=10,
        help="Sampling interval of saved CTD matrices in ms (default: 10); selects the input directory",
    )
    parser.add_argument(
        "--classifier",
        choices=("linear_discriminant", "svm"),
        default="linear_discriminant",
    )
    parser.add_argument(
        "--population", choices=("full", "neuron_matched"), default="neuron_matched"
    )
    parser.add_argument("--p-threshold", type=float, default=0.05)
    parser.add_argument(
        "--v4-only",
        action="store_true",
        help="Save only the 2 x 3 V4 supplement and its cluster statistics",
    )
    parser.add_argument("--format", choices=("pdf", "svg"), default="pdf")
    return parser


def load_same_time_results(args, component_ctds, input_dir):
    if args.same_time_source == "ctd-diagonal":
        if args.same_time_dir is not None:
            raise ValueError("--same-time-dir cannot be combined with --same-time-source ctd-diagonal")
        return None
    same_time_dir = args.same_time_dir or (
        ROOT / "output/same_time_decoding" / args.classifier / args.population / "1ms"
    )
    session_ids = {
        monkey: [
            s.split("_")[1] for s in components["front_dif_only"].session.values
        ]
        for monkey, components in component_ctds.items()
    }
    try:
        return load_component_results(same_time_dir, session_ids, reference_dir=input_dir)
    except FileNotFoundError as exc:
        population_option = (
            "--no-match-neurons" if args.population == "full" else "--match-neurons"
        )
        raise FileNotFoundError(
            f"Required same-time results are incomplete in {same_time_dir}. "
            "Compute them with python -m decoding.cross_temporal_decoding "
            f"--analysis same-time --classifier {args.classifier} {population_option}, "
            "or select --same-time-source ctd-diagonal "
            "to plot the CTD sampling grid."
        ) from exc


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    input_dir = args.input_dir / args.classifier / args.population
    if (
        not np.isfinite(args.cross_temporal_interval_ms)
        or args.cross_temporal_interval_ms <= 0
    ):
        parser.error("--cross-temporal-interval-ms must be positive and finite")
    if args.cross_temporal_interval_ms != 10:
        input_dir = input_dir / f"{args.cross_temporal_interval_ms:g}ms"
    component_ctds = load_component_results(input_dir)
    component_same_time = load_same_time_results(args, component_ctds, input_dir)
    source = "same_time_decoding" if component_same_time is not None else "ctd_diagonal"
    times = (
        component_same_time["M1"]["front_dif_only"].time.values
        if component_same_time is not None
        else component_ctds["M1"]["front_dif_only"].time_1.values
    )
    print(
        f"Same-time curves and cluster tests: {source}, {np.diff(times)[0]:g} ms sampling"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for view, rois in ROI_VIEWS[2:] if args.v4_only else ROI_VIEWS:
        prefix = f"supp_fig2_{view}_" if view else ""
        fig, cluster_stats = plot_cross_temporal_accuracy(
            component_ctds,
            p_threshold=args.p_threshold,
            supplement=args.classifier == "svm",
            rois=rois,
            component_same_time=component_same_time,
        )
        cluster_stats["cluster_forming_p"] = args.p_threshold
        cluster_stats["decoding_source"] = source
        cluster_stats["sampling_interval_ms"] = float(np.diff(times)[0])
        cluster_stats.to_csv(
            args.output_dir
            / f"{prefix}same_time_clusters_{args.classifier}_{args.population}.csv",
            index=False,
        )
        path = (
            args.output_dir
            / f"{prefix}cross_temporal_accuracy_{args.classifier}_{args.population}.{args.format}"
        )
        fig.savefig(path, dpi=72, bbox_inches="tight")
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
