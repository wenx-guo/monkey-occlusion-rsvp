"""Save raw crossnobis summaries and run distance statistics.

Raw crossnobis distances are unbiased estimates of squared Mahalanobis distance.
All summaries, statistical tests, and peak-time selection in this script use
untransformed distances, retaining negative estimates. Signed-square-root
conversion is performed ONLY in mds_plot.py for visualization on a
Euclidean-distance scale; it does not preserve the raw estimator's unbiasedness.
"""

import argparse
import os
import sys
from pathlib import Path
import itertools

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm
import numpy as np
import xarray as xr
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from rsatoolbox.rdm.rdms import load_rdm

from decoding._shared import ROOT
from mds import RDM_METHOD
from exp_info import ROI_ORDER, get_roi_map


def upper_tri_index(i, j, n):

    if i == j:
        raise ValueError("Diagonal elements are not included.")
    if i > j:
        i, j = j, i
    return i * (2 * n - i - 1) // 2 + (j - i - 1)


def held_out_peak_rdms(rdm):
    """Sample each session's RDM at the ROI peak time estimated from the other sessions."""
    if rdm.sizes["session"] < 2:
        raise ValueError(
            "Leave-one-session-out peak selection requires at least two sessions"
        )

    peak_indices = []
    for session in rdm.session.values:
        # Cross-validate peak selection: the held-out session contributes neither
        # to the training mean nor to the choice of its evaluation time.
        training = rdm.drop_sel(session=session)
        mean_distance = training.mean("session").mean(("cond1", "cond2"))
        peak_indices.append(mean_distance.argmax("time").item())

    indices = xr.DataArray(
        peak_indices, dims="session", coords={"session": rdm.session}
    )
    return rdm.isel(time=indices)


def get_neural_rdms(roi, neural_rdm_dir, monkey, time_range, interval, unit=10):
    """Load session RDM movies with the specified sampling unit in milliseconds."""
    paths = sorted(
        neural_rdm_dir.glob(f"*_rdm_movie_{roi}_{RDM_METHOD}_unit_{unit}ms.hdf5")
    )
    if not paths:
        raise FileNotFoundError(
            f"No {RDM_METHOD} RDM files for {monkey} {roi} in {neural_rdm_dir.resolve()}.\n"
            f"Expected DDMMYYYY_rdm_movie_{roi}_{RDM_METHOD}_unit_{unit}ms.hdf5.\n"
            f"The default RDM root is {ROOT / 'output/rdms'}, containing M1/ and M2/. "
            "Use --rdm-dir output/rdms, or omit --rdm-dir to use that default.\n"
            "If the movies have not been generated, run python -m mds.generate_rdms "
            "with the processed firing rates."
        )
    times = np.arange(time_range[0], time_range[1] + 1, interval)
    session_rdms, sessions = [], []
    stim_order = None
    for path in paths:
        rdm = load_rdm(str(path), file_type="hdf5")
        if rdm.dissimilarity_measure != RDM_METHOD:
            raise ValueError(f"{path}: expected {RDM_METHOD} dissimilarities")
        available = np.asarray(rdm.rdm_descriptors["time"])
        if not np.isin(times, available).all():
            raise ValueError(
                f"{path}: requested time samples unavailable; adjust --t-min/--t-max"
            )
        # Select explicitly in time order; no interpolation or rebinning.
        indices = [np.flatnonzero(available == time)[0] for time in times]
        order = np.asarray(rdm.pattern_descriptors["stims"])
        if stim_order is None:
            stim_order = order
        elif not np.array_equal(stim_order, order):
            raise ValueError(f"{path}: stimulus order differs between sessions")
        session_rdms.append(rdm.dissimilarities[indices])
        sessions.append(f"{monkey}_{path.name.split('_')[0]}")
    rdms = xr.DataArray(
        np.stack(session_rdms),
        dims=("session", "time", "stims"),
        coords={
            "session": sessions,
            "time": times,
            "stims": np.arange(session_rdms[0].shape[-1]),
        },
    )
    print(f"{monkey} {roi}: loaded {len(sessions)} sessions")
    return rdms, stim_order


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rdm-dir",
        type=Path,
        default=ROOT / "output/rdms",
        help="RDM root containing M1/ and M2/; default: output/rdms",
    )
    parser.add_argument(
        "--category-path", type=Path, default=ROOT / "neural_data/metadata/category.nc"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/mds")
    parser.add_argument("--t-min", type=int, default=-200)
    parser.add_argument("--t-max", type=int, default=450)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument(
        "--unit",
        type=int,
        default=10,
        help="Sampling unit in ms of input RDM movies; load only this unit (default: 10)",
    )
    args = parser.parse_args()
    if args.interval < 1 or args.unit < 1 or args.t_min > args.t_max:
        parser.error(
            "Require positive integer --interval and --unit and ordered time bounds"
        )

    print("\nRaw crossnobis summaries and primary distance statistics")
    fn = RDM_METHOD
    save_dir = args.output_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    stats_dir = save_dir / "statistics"
    stats_dir.mkdir(parents=True, exist_ok=True)
    rois = list(ROI_ORDER)
    neural_rdms = {roi: [] for roi in rois}
    stim_order = None
    for monkey in ["M1", "M2"]:
        for anatomical_roi in ["V4", "TEO"]:
            data, order = get_neural_rdms(
                anatomical_roi,
                args.rdm_dir / monkey,
                monkey,
                (args.t_min, args.t_max),
                args.interval,
                unit=args.unit,
            )
            if stim_order is None:
                stim_order = order
            elif not np.array_equal(stim_order, order):
                raise ValueError("Stimulus order differs between monkeys/ROIs")
            neural_rdms[get_roi_map(monkey, anatomical_roi)].append(data)
    for roi in rois:
        neural_rdms[roi] = xr.concat(neural_rdms[roi], dim="session", join="exact")

    category_path = args.category_path
    category_cond_idx = xr.load_dataarray(category_path)
    categories = category_cond_idx.front.values
    category_combos = list(itertools.permutations(categories, 2))  # ordered

    coords = ["A", "B", "AB", "BA", "deleted_AB", "deleted_BA"]
    coords_combos = list(itertools.combinations(coords, 2))  # unordered
    times = neural_rdms["V4"].time.values.tolist()
    summary_rdm_coords = {
        "roi": rois,
        "time": times,
        "cond1": coords,
        "cond2": coords,
    }
    summary_rdm = xr.DataArray(
        np.zeros((len(rois), len(times), len(coords), len(coords))),
        dims=list(summary_rdm_coords.keys()),
        coords=summary_rdm_coords,
    )

    roi_rdm = {}
    for roi in rois:
        roi_rdm[roi] = xr.DataArray(
            np.zeros(
                (
                    neural_rdms[roi].sizes["session"],
                    len(times),
                    len(coords),
                    len(coords),
                )
            ),
            dims=("session", "time", "cond1", "cond2"),
            coords={
                "session": neural_rdms[roi].session.values,
                "time": times,
                "cond1": coords,
                "cond2": coords,
            },
        )

    for roi in rois:
        for cat1, cat2 in tqdm(category_combos):
            stim_idx = {}
            stim_idx["A"] = category_cond_idx.loc[cat1, cat1].item()
            stim_idx["B"] = category_cond_idx.loc[cat2, cat2].item()
            stim_idx["AB"] = category_cond_idx.loc[cat1, cat2].item()
            stim_idx["BA"] = category_cond_idx.loc[cat2, cat1].item()
            stim_idx["deleted_AB"] = f"{stim_idx['AB']}_partial"
            stim_idx["deleted_BA"] = f"{stim_idx['BA']}_partial"

            for cond1, cond2 in coords_combos:
                stim1, stim2 = stim_idx[cond1], stim_idx[cond2]
                stim1idx, stim2idx = (
                    np.where(stim_order == stim1)[0][0],
                    np.where(stim_order == stim2)[0][0],
                )
                pair_idx = upper_tri_index(stim1idx, stim2idx, len(stim_order))
                pair_dist = (
                    neural_rdms[roi].sel(stims=pair_idx).transpose("session", "time")
                )
                summary_rdm.loc[roi, :, cond1, cond2] += pair_dist.mean("session")
                summary_rdm.loc[roi, :, cond2, cond1] += pair_dist.mean("session")
                roi_rdm[roi].loc[dict(cond1=cond1, cond2=cond2)] = (
                    roi_rdm[roi].loc[dict(cond1=cond1, cond2=cond2)] + pair_dist
                )
                roi_rdm[roi].loc[dict(cond1=cond2, cond2=cond1)] = (
                    roi_rdm[roi].loc[dict(cond1=cond2, cond2=cond1)] + pair_dist
                )
        roi_rdm[roi] = roi_rdm[roi] / len(category_combos)
        roi_rdm[roi].attrs["distance_transform"] = "none"
        roi_rdm[roi].to_netcdf(
            os.path.join(save_dir, f"roi_rdm_timecourse_{roi}_{fn}.nc")
        )

    # Keep the pooled V4 summary and save each monkey's reduced RDMs as well.
    for monkey in ("M1", "M2"):
        roi = get_roi_map(monkey, "V4", separate_v4=True)
        sessions = [
            s for s in roi_rdm["V4"].session.values if s.startswith(monkey + "_")
        ]
        roi_rdm[roi] = roi_rdm["V4"].sel(session=sessions)
        roi_rdm[roi].to_netcdf(save_dir / f"roi_rdm_timecourse_{roi}_{fn}.nc")

    summary_rdm /= len(category_combos)
    summary_rdm = xr.concat(
        [summary_rdm]
        + [
            roi_rdm[roi].mean("session").expand_dims(roi=[roi])
            for roi in ("V4_1", "V4_2")
        ],
        dim="roi",
        join="exact",
    )
    rois += ["V4_1", "V4_2"]
    summary_rdm.attrs["distance_transform"] = "none"
    summary_rdm.to_netcdf(os.path.join(save_dir, f"summary_rdm_timecourse_{fn}.nc"))

    # Peak selection and inference use raw crossnobis distances, including negatives.
    max_timepoints = summary_rdm.mean(dim=("cond1", "cond2")).idxmax(dim="time")
    peak_time = max_timepoints.to_series().to_dict()
    print(f"Peak times (raw crossnobis reference): {peak_time}")

    # Are all pairwise representational distances > 0?
    # Use leave-one-session-out cross-validation, not the pooled peak_time
    # computed above. Select each fold's ROI peak from the other sessions,
    # then test distances sampled from the held-out session at that time.
    # This avoids selecting and testing a peak on the same session's data.
    unique_distance_pairs = [
        ("A", "B"),  # isolated A - isolated B
        ("A", "AB"),  # isolated front - occlusion (purple)
        ("B", "AB"),  # isolated back - occlusion (orange)
        ("A", "deleted_AB"),  # isolated front - back-object fragment
        ("B", "deleted_AB"),  # isolated back - matched fragment (green)
        ("AB", "BA"),  # opposite depth orders (red)
        ("AB", "deleted_AB"),  # occlusion - matched fragment (blue)
        ("AB", "deleted_BA"),  # occlusion - other fragment
        ("deleted_AB", "deleted_BA"),  # two fragments
    ]

    zero_results = []
    zero_peak_times = []

    for roi in rois:
        if roi_rdm[roi].sizes["session"] < 2:
            print(
                f"{roi}: skipping distances vs zero; peak selection needs two sessions"
            )
            continue
        rdm_peak = held_out_peak_rdms(roi_rdm[roi])
        zero_peak_times.extend(
            {"roi": roi, "held_out_session": session, "training_peak_time_ms": time}
            for session, time in zip(rdm_peak.session.values, rdm_peak.time.values)
        )
        results = []

        for cond1, cond2 in unique_distance_pairs:
            # One held-out distance per session, evaluated at its training fold's peak.
            x = rdm_peak.sel(cond1=cond1, cond2=cond2).values

            stat, p = wilcoxon(
                x,
                zero_method="wilcox",
                alternative="greater",
            )

            results.append(
                {
                    "roi": roi,
                    "peak_time_reference": "raw",
                    "peak_time_selection": "leave_one_session_out",
                    "pair": f"{cond1}-{cond2}",
                    "n": len(x),
                    "stat": stat,
                    "p": p,
                    "median_distance": np.median(x),
                }
            )

        # Holm correction across the 9 unique distance types within ROI
        pvals = [r["p"] for r in results]
        reject, pvals_holm, _, _ = multipletests(pvals, method="holm")

        for r, p_holm, rej in zip(results, pvals_holm, reject):
            r["p_holm"] = p_holm
            r["reject_holm"] = rej

        zero_results.extend(results)

    pd.DataFrame(zero_peak_times).to_csv(
        stats_dir / f"rdm_vs_zero_fold_peaks_{fn}.csv", index=False
    )
    zero_results_df = pd.DataFrame(zero_results)
    zero_results_df.to_csv(
        stats_dir / f"rdm_vs_zero_stats_{fn}.csv",
        index=False,
    )

    for roi in rois:
        df = zero_results_df[zero_results_df.roi == roi]
        print(
            f"\n{roi}: held-out distances > 0 (one-sided Wilcoxon, Holm across 9 tests)"
        )
        print(df.drop(columns="roi").to_string(index=False))

    # statistical testing on amodal completion account
    back_object_distances = {
        "orange_isoBack_occluded": ("B", "AB"),  # isolated back vs. occlusion stimuli
        "green_isoBack_fragment": ("B", "deleted_AB"),  # isolated back vs. fragment
        "blue_occluded_fragment": ("AB", "deleted_AB"),  # fragment vs occlusion
    }
    # two hypotheses:
    # 1. orange < blue = occlusion stimuli closer to isolated / complete obj than fragment
    # 2. green < blue = fragment closer to isolated obj than to occlusion
    paired_hypotheses = [
        ("orange_isoBack_occluded", "blue_occluded_fragment"),
        ("green_isoBack_fragment", "blue_occluded_fragment"),
    ]

    back_results = []

    for roi in rois:
        rdm_peak = roi_rdm[roi].sel(time=peak_time[roi], method="nearest")
        results = []

        for name1, name2 in paired_hypotheses:
            pair1 = back_object_distances[name1]
            pair2 = back_object_distances[name2]
            x = rdm_peak.sel(cond1=pair1[0], cond2=pair1[1]).values
            y = rdm_peak.sel(cond1=pair2[0], cond2=pair2[1]).values

            stat, p = wilcoxon(x, y, zero_method="wilcox", alternative="less")

            results.append(
                {
                    "roi": roi,
                    "peak_time_ms": peak_time[roi],
                    "peak_time_reference": "raw",
                    "distance1": name1,
                    "distance2": name2,
                    "pair1": f"{pair1[0]}-{pair1[1]}",
                    "pair2": f"{pair2[0]}-{pair2[1]}",
                    "n": len(x),
                    "stat": stat,
                    "p": p,
                    "median_distance1": np.median(x),
                    "median_distance2": np.median(y),
                    "median_diff": np.median(x - y),
                }
            )

        # Holm correction across the two comparisons within ROI
        pvals = [r["p"] for r in results]
        reject, pvals_holm, _, _ = multipletests(pvals, method="holm")

        for r, p_holm, rej in zip(results, pvals_holm, reject):
            r["p_holm"] = p_holm
            r["reject_holm"] = rej

        back_results.extend(results)

    back_results_df = pd.DataFrame(back_results)
    back_results_df.to_csv(
        stats_dir / f"rdm_back_object_comparisons_{fn}.csv",
        index=False,
    )

    for roi in rois:
        df = back_results_df[back_results_df.roi == roi]
        print(
            f"\n{roi}: back-object distance1 < distance2 (paired Wilcoxon, Holm across 2 tests)"
        )
        print(df.drop(columns="roi").to_string(index=False))

    # 3. Is the occlusion-to-isolated-front distance smaller than the other distances?
    isolated_front_results = []

    isolated_front_pair = ("AB", "A")  # purple

    other_from_occlusion = {
        "isolated_back": ("AB", "B"),  # orange
        "depth_reversed": ("AB", "BA"),  # red
        "matched_fragment": ("AB", "deleted_AB"),  # blue
        "other_fragment": ("AB", "deleted_BA"),
    }

    for roi in rois:
        rdm_peak = roi_rdm[roi].sel(time=peak_time[roi], method="nearest")

        isolated_front = rdm_peak.sel(
            cond1=isolated_front_pair[0],
            cond2=isolated_front_pair[1],
        ).values

        results = []

        for name, pair in other_from_occlusion.items():
            other = rdm_peak.sel(
                cond1=pair[0],
                cond2=pair[1],
            ).values

            valid = np.isfinite(isolated_front) & np.isfinite(other)
            x = isolated_front[valid]
            y = other[valid]

            # H1: isolated_front distance is smaller
            stat, p = wilcoxon(
                x,
                y,
                zero_method="wilcox",
                alternative="less",
            )

            results.append(
                {
                    "roi": roi,
                    "peak_time_ms": peak_time[roi],
                    "peak_time_reference": "raw",
                    "comparison": f"isolated_front_vs_{name}",
                    "pair1": f"{isolated_front_pair[0]}-{isolated_front_pair[1]}",
                    "pair2": f"{pair[0]}-{pair[1]}",
                    "n": len(x),
                    "stat": stat,
                    "p": p,
                    "median_isolated_front": np.median(x),
                    "median_other": np.median(y),
                    "median_diff": np.median(x - y),
                }
            )

        # Holm correction across the 4 tests within ROI
        pvals = [r["p"] for r in results]
        reject, pvals_holm, _, _ = multipletests(pvals, method="holm")

        for r, p_holm, rej in zip(results, pvals_holm, reject):
            r["p_holm"] = p_holm
            r["reject_holm"] = rej

        isolated_front_results.extend(results)

    isolated_front_results_df = pd.DataFrame(isolated_front_results)
    isolated_front_results_df.to_csv(
        stats_dir / f"rdm_front_closest_stats_{fn}.csv",
        index=False,
    )

    for roi in rois:
        df = isolated_front_results_df[isolated_front_results_df.roi == roi]
        print(
            f"\n{roi}: isolated front closer than other stimulus (paired Wilcoxon, Holm across 4 tests)"
        )
        print(df.drop(columns="roi").to_string(index=False))
