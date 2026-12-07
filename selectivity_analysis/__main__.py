"""Estimate selectivity from raw spikes for the category.nc diagonal only."""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
import xarray as xr

from exp_info import get_roi_map
from . import selectivity_index

ROOT = Path(__file__).resolve().parents[1]
FACE = ("monkey_face", "human_face")
ANIMATE = FACE + ("monkey_hand", "human_hand")
PSTH_EDGES = np.arange(201)
ANALYSIS_START_MS, ANALYSIS_END_MS = -200, 450


def change_point_latency(rate):
    """Knee of an unsmoothed cumulative PSTH, bounded by 50 ms and its peak."""
    # Restrict the peak to the initial response, before 200 ms.
    peak = 50 + np.argmax(rate[50:200]) + 1
    time = np.arange(peak + 1)
    cumulative = np.r_[0, np.cumsum(rate[:peak]) / 1000]
    onset, minimum_error = np.nan, np.inf
    for candidate in range(50, peak):
        # Continuous two-line fit, starting at cumulative count zero.
        design = np.column_stack((time, np.maximum(0, time - candidate)))
        slopes = np.linalg.lstsq(design, cumulative, rcond=None)[0]
        error = np.sum((cumulative - design @ slopes) ** 2)
        if slopes[1] > 0 and error < minimum_error:
            onset, minimum_error = candidate, error
    return onset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "neural_data/spike_data")
    parser.add_argument(
        "--category-path", type=Path, default=ROOT / "neural_data/metadata/category.nc"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "output/selectivity_analysis"
    )
    parser.add_argument(
        "--contrast", dest="contrasts", nargs="+", choices=("face", "animacy"),
        default=["face"], help="Selectivity figures to plot (default: face)",
    )
    parser.add_argument("--format", choices=("pdf", "svg", "png"), default="pdf")
    args = parser.parse_args()

    with xr.open_dataarray(
        args.category_path
    ) as source:
        category = source.transpose("front", "back").load()
    objects = category.front.values.astype(str)
    stimulus_ids = np.array(
        [category.sel(front=obj, back=obj).item() for obj in objects]
    ).astype(str)
    if len(objects) != 8 or not set(ANIMATE).issubset(objects):
        raise ValueError(
            "Expected eight categories including monkey/human face and monkey/human hand"
        )
    paths = sorted(
        path
        for path in args.data_dir.glob("M*_????????_*_spike_timestamps.xr")
        if re.fullmatch(r"M[12]_\d{8}_(V4|TEO)_spike_timestamps\.xr", path.name)
    )
    if not paths:
        parser.error(
            "No raw M1/M2 *_spike_timestamps.xr files found in {}".format(args.data_dir)
        )

    responses, indices = [], []
    for path in paths:
        monkey, session, roi = path.stem.split("_")[:3]
        meta = dict(
            monkey=monkey,
            session=session,
            roi=roi,
            analysis_roi=get_roi_map(monkey, roi),
        )
        print("Loading {}".format(path), flush=True)
        with xr.open_dataarray(path) as source:
            positions = np.flatnonzero(
                np.isin(source.trials.values.astype(str), stimulus_ids)
            )
            neuron_dim = next(dim for dim in source.dims if "neuron" in dim)
            data = (
                source.isel(trials=positions)
                .transpose("trials", neuron_dim, "spikes")
                .load()
            )
        neuron_ids = data[neuron_dim].values
        trial_ids = data.trials.values.astype(str)
        # Preserve the saved trial selection; use only the common analysis window.
        spikes = np.where(
            (data.values >= ANALYSIS_START_MS) & (data.values <= ANALYSIS_END_MS),
            data.values,
            np.nan,
        )
        selections, trial_counts, psth, baselines, screen_means, screen_sems = (
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for obj, stimulus in zip(objects, stimulus_ids):
            selected = np.flatnonzero(trial_ids == stimulus)
            if not len(selected):
                raise ValueError(
                    "{}: missing isolated {} stimulus {}".format(path, obj, stimulus)
                )
            selections.append(selected)
            trial_counts.append(len(selected))
            values = spikes[selected]
            baseline = ((values >= 0) & (values < 50)).sum(axis=2).mean(axis=0) / 0.05
            trial_rates = ((values >= 60) & (values < 160)).sum(axis=2) / 0.1
            baselines.append(baseline)
            screen_means.append(trial_rates.mean(axis=0) - baseline)
            screen_sems.append(
                trial_rates.std(axis=0, ddof=1) / np.sqrt(len(selected))
                if len(selected) > 1
                else np.full(len(neuron_ids), np.nan)
            )
            # Unsmoothed, repetition-averaged 1-ms rates in spikes/s.
            psth.append(
                [
                    np.histogram(values[:, n, :], bins=PSTH_EDGES)[0]
                    / len(selected)
                    * 1000
                    for n in range(len(neuron_ids))
                ]
            )
        baselines, screen_means, screen_sems = map(
            np.asarray, (baselines, screen_means, screen_sems)
        )
        driven = screen_means > 2 * screen_sems
        responsive = driven.any(axis=0)
        net_psth = np.asarray(psth) - baselines[:, :, None]
        image_onsets = np.full(driven.shape, np.nan)
        onset = np.full(len(neuron_ids), np.nan)
        onset_category = np.full(len(neuron_ids), "", dtype=object)
        for n in np.flatnonzero(responsive):
            for i in np.flatnonzero(driven[:, n]):
                image_onsets[i, n] = change_point_latency(net_psth[i, n])
            valid = np.flatnonzero(np.isfinite(image_onsets[:, n]))
            if len(valid):
                first = valid[np.argmin(image_onsets[valid, n])]
                onset[n] = image_onsets[first, n]
                onset_category[n] = objects[first]
        covered = np.isfinite(onset) & (onset + 40 <= ANALYSIS_END_MS)
        print(
            "{}: {}/{} visually responsive; {} with an onset and complete 40-ms window".format(
                path.stem, responsive.sum(), len(neuron_ids), covered.sum()
            ),
            flush=True,
        )
        means = np.full((len(objects), len(neuron_ids)), np.nan)
        for n in np.flatnonzero(covered):
            for i, selected in enumerate(selections):
                values = spikes[selected, n, :]
                means[i, n] = (
                    ((values >= onset[n]) & (values < onset[n] + 40)).sum()
                    / len(selected)
                    / 0.04
                )
        net_means = means - baselines
        for n, neuron in enumerate(neuron_ids):
            neuron_meta = dict(
                meta,
                neuron=neuron,
                onset_category=onset_category[n],
                visually_responsive=responsive[n],
                response_start_ms=onset[n],
                response_end_ms=onset[n] + 40,
                response_window_covered=covered[n],
            )
            for i, (obj, stimulus, trials) in enumerate(
                zip(objects, stimulus_ids, trial_counts)
            ):
                responses.append(
                    dict(
                        neuron_meta,
                        category=obj,
                        stimulus=stimulus,
                        trials=trials,
                        baseline_hz=baselines[i, n],
                        screen_net_rate_hz=screen_means[i, n],
                        screen_sem_hz=screen_sems[i, n],
                        image_visually_responsive=driven[i, n],
                        image_onset_ms=image_onsets[i, n],
                        raw_mean_rate_hz=means[i, n],
                        net_mean_rate_hz=net_means[i, n],
                    )
                )
        for contrast, positive in (("face", FACE), ("animacy", ANIMATE)):
            mask = np.isin(objects, positive)
            # Equal image weights, regardless of repetition counts.
            mu_positive = net_means[mask].mean(axis=0)
            mu_negative = net_means[~mask].mean(axis=0)
            baseline_positive = baselines[mask].mean(axis=0)
            baseline_negative = baselines[~mask].mean(axis=0)
            index, denominator, tolerance, near_zero = selectivity_index(
                mu_positive, mu_negative, baseline_positive, baseline_negative
            )
            for n, neuron in enumerate(neuron_ids):
                indices.append(
                    dict(
                        meta,
                        neuron=neuron,
                        contrast=contrast,
                        baseline_positive_hz=baseline_positive[n],
                        baseline_negative_hz=baseline_negative[n],
                        onset_category=onset_category[n],
                        visually_responsive=responsive[n],
                        response_start_ms=onset[n],
                        response_end_ms=onset[n] + 40,
                        response_window_covered=covered[n],
                        mu_positive_hz=mu_positive[n],
                        mu_negative_hz=mu_negative[n],
                        denominator_hz=denominator[n],
                        denominator_tolerance_hz=tolerance[n],
                        denominator_near_zero=near_zero[n],
                        selectivity_index=index[n],
                    )
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(responses).to_csv(
        args.output_dir / "isolated_stimulus_responses.csv", index=False
    )
    indices = pd.DataFrame(indices)
    indices.to_csv(args.output_dir / "neuron_selectivity.csv", index=False)
    from .plots import make_plots

    make_plots(
        indices, args.output_dir, ROOT / "figures/selectivity_analysis",
        contrasts=args.contrasts, file_format=args.format,
    )
    print("Saved selectivity tables to {}".format(args.output_dir))


if __name__ == "__main__":
    main()
