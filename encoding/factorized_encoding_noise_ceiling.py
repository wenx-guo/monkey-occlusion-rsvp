"""Empirical repetition-mean R² references using the model's exact CV folds.

Lower: all training repetitions; upper: all repetitions including the held-out
target. These are performance references, not strict bounds on model scores.
Encoding and complexity CLIs save these automatically; this CLI can run alone.
"""

import argparse
import json
from functools import partial

import numpy as np

from . import _shared as shared


def run_analysis(
    data,
    conditions,
    window_start=0,
    window_end=450,
    *,
    variant=shared.DEFAULT_VARIANT,
    baseline_window=(-200, -50),
):
    variant = shared.variant_name(variant)
    time = data.time.values
    window = (time >= window_start) & (time <= window_end)
    if not window.any():
        raise ValueError("No samples in scoring window")
    upper = np.stack(
        [
            data.values[data.trials.values == label].mean(axis=0)
            for label in conditions.values
        ]
    )
    scores = {
        f"{metric}_{bound}": []
        for bound in ("lower", "upper")
        for metric in shared.METRICS
    }
    for fold, (train, heldout) in enumerate(shared.cv_splits(data, conditions)):
        fold_upper = upper
        if variant == "baseline-subtracted":
            baseline = shared.fold_baseline(data, conditions, fold, baseline_window)
            train = train - baseline[None, :, None]
            heldout = heldout - baseline[None, :, None]
            # The upper reference includes target repetitions; its baseline
            # is estimated exclusively from training repetitions.
            fold_upper = upper - baseline[None, :, None]
        for bound, prediction in (("lower", train), ("upper", fold_upper)):
            for metric, value in shared.score_prediction(
                prediction, heldout, window
            ).items():
                scores[f"{metric}_{bound}"].append(value)
    return {key: np.asarray(value) for key, value in scores.items()}


def ensure_saved(args, job, data, conditions, load_metadata):
    baselines = []
    if args.variant == "baseline-subtracted":
        window = (data.time.values >= args.window_start) & (data.time.values <= args.window_end)
        negative_ss, total_ss = 0.0, 0.0
        for fold, (train, _) in enumerate(shared.cv_splits(data, conditions)):
            baseline = shared.fold_baseline(
                data, conditions, fold, args.baseline_window
            )
            baselines.append(baseline)
            target = train[:, :, window] - baseline[None, :, None]
            negative_ss += float(np.sum(target[target < 0] ** 2))
            total_ss += float(np.sum(target**2))
        fraction = negative_ss / total_ss if total_ss > 0 else np.nan
        identity = shared.session_identity(job)
        shared.report_progress(
            f"[{identity['monkey']}_{identity['session']} {identity['ROI']}] "
            f"negative-SS={fraction:.6g}"
        )
    configuration = shared.data_configuration(args)
    directory = (
        args.output_dir / "noise_ceiling" / shared.get_output_name(configuration)
    )
    stem = "_".join(job)
    metadata_path = directory / f"{stem}_metadata.json"
    if metadata_path.is_file() and not args.overwrite:
        metadata = json.loads(metadata_path.read_text())
        if (
            metadata.get("status") == "complete"
            and metadata.get("configuration") == configuration
            and metadata.get("data") == load_metadata
            and (directory / f"{stem}_parameters.npz").is_file()
            and (directory / f"{stem}_scores.csv").is_file()
        ):
            return
        raise ValueError(
            f"Incompatible/incomplete noise ceiling; use --overwrite: {metadata_path}"
        )
    shared.check_outputs(directory, job, args.overwrite)
    scores = run_analysis(
        data,
        conditions,
        args.window_start,
        args.window_end,
        variant=args.variant,
        baseline_window=args.baseline_window,
    )
    n_folds = len(next(iter(scores.values())))
    arrays = {f"fold_{key}": value for key, value in scores.items()}
    if args.variant == "baseline-subtracted":
        arrays["fold_baseline"] = np.stack(baselines)
    shared.write_scores(
        directory,
        job,
        configuration,
        {
            "n_folds": n_folds,
            "n_neurons": data.sizes["neuron"],
            **{key: float(np.mean(value)) for key, value in scores.items()},
        },
        arrays,
        {
            "data": load_metadata,
            "n_folds": n_folds,
        },
        args.overwrite,
    )


def process_session(job, *, args, conditions):
    data, meta = shared.load_session_data(args, job, conditions)
    ensure_saved(args, job, data, conditions, meta)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    shared.add_data_arguments(parser)
    args = parser.parse_args(argv)
    jobs = shared.session_jobs(args)
    conditions = shared.load_conditions(args.category_path)

    process = partial(process_session, args=args, conditions=conditions)
    shared.run_jobs(process, jobs, args.n_jobs, desc="Noise ceilings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

