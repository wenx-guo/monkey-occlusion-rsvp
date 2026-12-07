"""Paired session-level comparisons of Gaussian GAT kernel widths."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from exp_info import ROI_ORDER, get_roi_map
from ._shared import ROOT


def compare_pairs(data, column, left, right):
    """Summarize and compare sigma_ms using complete monkey/session pairs."""
    # one row per session and one column per group (e.g. front_dif_only/back_dif_only)
    wide = data.pivot(
        index=["monkey", "session_date"], columns=column, values="sigma_ms"
    )
    # keep sessions with both values
    paired = wide.reindex(columns=[left, right]).dropna()
    diff = (paired[left] - paired[right]).to_numpy(dtype=float)
    row = dict(
        left=left,
        right=right,
        alternative="greater",
        n_pairs=len(diff),
        n_unpaired=len(wide) - len(paired),
        n_nonzero=int(np.count_nonzero(diff)),
        median_left_sigma_ms=float(paired[left].median()) if len(diff) else np.nan,
        median_right_sigma_ms=float(paired[right].median()) if len(diff) else np.nan,
        mean_diff_ms=float(np.mean(diff)) if len(diff) else np.nan,
        median_diff_ms=float(np.median(diff)) if len(diff) else np.nan,
        wilcoxon_stat=np.nan,
        p_value=np.nan,
        status="ok",
    )
    if len(diff) < 2:
        row["status"] = "fewer than two paired sessions"
    elif np.allclose(diff, 0):
        row["status"] = "all paired differences numerically zero"
    else:
        result = stats.wilcoxon(diff, zero_method="wilcox", alternative="greater")
        row["wilcoxon_stat"] = float(result.statistic)
        row["p_value"] = float(result.pvalue)
    values = paired.reset_index()[["monkey", "session_date"]].copy()
    values["left_sigma_ms"] = paired[left].to_numpy()
    values["right_sigma_ms"] = paired[right].to_numpy()
    values["difference_ms"] = diff
    return row, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT
        / "output/semi_parametric_gat_model/linear_discriminant/neuron_matched",
    )
    args = parser.parse_args()
    fits = pd.read_csv(
        args.input_dir / "session_fits.csv",
        dtype={"session_date": str},
        float_precision="round_trip",
    )
    keys = ["monkey", "session_date", "roi", "component"]
    if fits.duplicated(keys).any():
        raise ValueError("Expected one primary fit per monkey/session/ROI/component")
    for column in (
        "lambda_env",
        "time_start_ms",
        "time_stop_ms",
        "time_step_ms",
        "classifier",
        "population",
    ):
        if fits[column].nunique(dropna=False) > 1:
            raise ValueError(f"Cannot pool fits with different {column}")
    n_failed = int((~fits.success).sum())
    if not fits.success.any():
        raise ValueError("No converged session fits; inspect the fitting diagnostics")
    fits = fits[fits.success].copy()

    front_back, region, paired_values = [], [], []
    for roi in ROI_ORDER:
        frame = fits[fits.roi_label == roi]
        row, values = compare_pairs(
            frame, "component", "front_dif_only", "back_dif_only"
        )
        meta = dict(
            family="front_back", contrast=f"front - back ({roi})", roi_label=roi
        )
        front_back.append(dict(meta, **row))
        paired_values.append(values.assign(**meta))

    for monkey in ("M1", "M2"):
        posterior = get_roi_map(monkey, "TEO")
        for component in ("front_dif_only", "back_dif_only"):
            frame = fits[(fits.monkey == monkey) & (fits.component == component)]
            row, values = compare_pairs(frame, "roi_label", posterior, "V4")
            meta = dict(
                family="region",
                contrast=f"{posterior} - V4 ({component})",
                component=component,
            )
            region.append(dict(meta, **row))
            paired_values.append(values.assign(**meta))

    front_back = pd.DataFrame(front_back)
    region = pd.DataFrame(region)
    # Correct each family separately, including NaN contrasts in its planned size.
    for table in (front_back, region):
        table["p_holm"] = multipletests(table.p_value, method="holm")[1]
    front_back.to_csv(args.input_dir / "front_back_stats.csv", index=False)
    region.to_csv(args.input_dir / "region_stats.csv", index=False)
    pd.concat(paired_values, ignore_index=True).to_csv(
        args.input_dir / "paired_sigma_values.csv", index=False
    )
    for table in (front_back, region):
        print(
            table[
                [
                    "contrast",
                    "n_pairs",
                    "n_unpaired",
                    "wilcoxon_stat",
                    "p_value",
                    "p_holm",
                    "status",
                ]
            ].to_string(index=False)
        )
    if n_failed:
        print(
            f"Excluded {n_failed} matrices with no converged fit; incomplete session pairs are counted above."
        )


if __name__ == "__main__":
    main()
