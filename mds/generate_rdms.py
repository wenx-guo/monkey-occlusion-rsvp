"""Generate raw full-covariance crossnobis RDM movies from processed firing rates."""

import argparse
from functools import partial
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from rsatoolbox.rdm import RDMs, concat
from rsatoolbox.rdm.calc import _calc_rdm_crossnobis_single
from sklearn.covariance import LedoitWolf

from decoding._shared import ROOT, check_output, load_rates, run_jobs
from mds import RDM_METHOD
from utils import average_by


def _build_balanced_cv_descriptor(stim_labels, rng=42):
    """Assign trials to min-count folds, balancing each stimulus across folds."""
    rng = np.random.default_rng(rng)
    unique_stims, counts = np.unique(stim_labels, return_counts=True)
    n_folds = counts.min()
    fold_ids = np.arange(n_folds)
    cv = np.empty_like(stim_labels, dtype=int)
    for s in unique_stims:
        idx = np.where(stim_labels == s)[0]
        reps = len(idx) // n_folds
        rem = len(idx) % n_folds
        labels = np.concatenate([np.tile(fold_ids, reps), fold_ids[:rem]])
        rng.shuffle(labels)
        cv[idx] = labels
    return cv


def _build_crossnobis_cv_splits(stim_labels, rng=42):
    """Return (train_mask, test_mask) pairs with every stimulus in both sets.

    Use balanced folds when all stimuli have at least three trials. Otherwise,
    hold out one of two randomly selected trials per stimulus in each of two
    splits; unselected trials are training-only, and training sets overlap.
    """
    stim_labels = np.asarray(stim_labels)
    rng = np.random.default_rng(rng)
    unique_stims, counts = np.unique(stim_labels, return_counts=True)
    if counts.min() < 2:
        raise ValueError("Crossnobis requires at least two trials per stimulus")
    if counts.min() >= 3:
        cv = _build_balanced_cv_descriptor(stim_labels, rng=rng)
        return [(cv != fold, cv == fold) for fold in np.unique(cv)]

    # Two test observations per stimulus; other observations remain training-only.
    splits = []
    test_indices_by_stim = {}
    for stim in unique_stims:
        indices = np.flatnonzero(stim_labels == stim)
        test_indices_by_stim[stim] = rng.choice(indices, size=2, replace=False)
    for fold in range(2):
        test_mask = np.zeros(stim_labels.shape, dtype=bool)
        for stim in unique_stims:
            test_mask[test_indices_by_stim[stim][fold]] = True
        splits.append((~test_mask, test_mask))
    return splits


def _crossnobis_single_time_trainprec(X_t, stim_labels, cv_splits):
    """Average split RDMs using LedoitWolf precision from training residuals.

    Only training stimuli with at least two trials contribute to covariance.
    """
    unique_stims = sorted(np.unique(stim_labels))
    fold_rdms = []
    for train_mask, test_mask in cv_splits:
        X_train = X_t[train_mask]
        X_test = X_t[test_mask]
        measurements_train = average_by(X_train, "trials", "trials").loc[unique_stims]
        train_stims, train_counts = np.unique(X_train.trials.values, return_counts=True)
        covariance_stims = train_stims[train_counts >= 2]
        covariance_data = X_train[np.isin(X_train.trials.values, covariance_stims)]
        if covariance_data.sizes["trials"] == 0:
            raise ValueError(
                "No training stimulus has two repetitions for full covariance estimation"
            )
        residuals = (
            covariance_data - measurements_train.loc[covariance_data.trials.values]
        )
        prec = LedoitWolf().fit(residuals.values).precision_
        measurements_test = average_by(X_test, "trials", "trials").loc[unique_stims]
        assert np.array_equal(
            measurements_train.trials.values, measurements_test.trials.values
        )
        fold_rdms.append(
            _calc_rdm_crossnobis_single(
                measurements_train.values, measurements_test.values, prec
            )
        )

    rdms = np.array(fold_rdms)
    rdm = np.einsum("ij->j", rdms) / rdms.shape[0]
    result = RDMs(
        dissimilarities=rdm,
        dissimilarity_measure=RDM_METHOD,
        pattern_descriptors={"stims": unique_stims},
    )
    return result


def calc_crossnobis_movie(trial_neural_data, rng=42, progress=None):
    """Compute time-resolved crossnobis RDMs using one shared seeded split set."""
    stim_labels = trial_neural_data.trials.values
    # Use one seeded split set for the whole movie, independent of worker order.
    cv_splits = _build_crossnobis_cv_splits(stim_labels, rng=rng)
    rdm_list = []
    for i_time, time in enumerate(trial_neural_data.time.values):
        rdm_list.append(
            _crossnobis_single_time_trainprec(
                trial_neural_data.loc[:, :, time], stim_labels, cv_splits
            )
        )
        if progress is not None:
            progress(i_time + 1, trial_neural_data.sizes["time"])
    rdm_movie = concat(rdm_list)
    rdm_movie.rdm_descriptors["time"] = trial_neural_data.time.values
    rdm_movie.descriptors["covariance"] = "full LedoitWolf, training residuals"
    return rdm_movie


def process_session(job, report, args):
    """Load one session/ROI, compute its RDM movie, and save it as HDF5."""
    monkey, date, roi = job
    path = args.data_dir / f"{monkey}_{date}_{roi}.xr"
    output = (
        args.output_dir
        / monkey
        / f"{date}_rdm_movie_{roi}_{RDM_METHOD}_unit_{args.interval}ms.hdf5"
    )
    check_output(output, args.overwrite)
    report(f"{date} {roi}: loading {args.interval}-ms samples")
    # Select the saved 1-ms rate samples directly; no averaging or interpolation.
    data = load_rates(path, np.arange(args.t_min, args.t_max + 1, args.interval))

    def progress(done, total):
        """Report completion of one timepoint."""
        report(f"{date} {roi}: timepoint {done}/{total}", completed=1)

    try:
        rdm = calc_crossnobis_movie(data, rng=args.seed, progress=progress)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    rdm.descriptors["cv_seed"] = args.seed
    report(f"{date} {roi}: saving results")
    rdm.save(str(output), file_type="hdf5", overwrite=args.overwrite)
    report(f"{date} {roi}: saved")


def main():
    """Parse CLI options and run RDM generation for matching sessions and ROIs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=ROOT / "neural_data/gaussian_25ms"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/rdms")
    parser.add_argument("--monkey", choices=("M1", "M2"))
    parser.add_argument(
        "--session-dates",
        nargs="+",
        metavar="DDMMYYYY",
        help="Process only these session dates; default: all available sessions",
    )
    parser.add_argument(
        "--roi", nargs="+", choices=("V4", "TEO"), default=["V4", "TEO"]
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Independent session/ROI processes; 1 runs serially",
    )
    parser.add_argument("--t-min", type=int, default=-200)
    parser.add_argument("--t-max", type=int, default=450)
    parser.add_argument(
        "--interval",
        type=int,
        default=10,
        help="Sampling interval of the saved RDM movie, in ms",
    )
    parser.add_argument("--seed", type=int, default=42, help="CV seed; default: 42")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error("--n-jobs must be positive")
    if (
        args.interval < 1
        or args.t_min > args.t_max
        or args.t_min % args.interval
        or args.t_max % args.interval
    ):
        parser.error(
            "Require a positive --interval and ordered --t-min/--t-max that are multiples of it"
        )

    jobs = []
    for path in sorted(args.data_dir.glob("M*_????????_*.xr")):
        match = re.fullmatch(r"(M[12])_(\d{8})_(V4|TEO)\.xr", path.name)
        if (
            match
            and match[3] in args.roi
            and (args.monkey is None or match[1] == args.monkey)
        ):
            if args.session_dates and match[2] not in args.session_dates:
                continue
            jobs.append(match.groups())
    if not jobs:
        parser.error(
            f"No processed M1/M2 firing-rate files in {args.data_dir}; raw timestamps are not inputs"
        )

    n_times = len(np.arange(args.t_min, args.t_max + 1, args.interval))
    totals = {
        monkey: n_times * sum(job[0] == monkey for job in jobs)
        for monkey in sorted({job[0] for job in jobs})
    }
    process = partial(process_session, args=args)
    run_jobs(
        process,
        jobs,
        args.n_jobs,
        total_subsamples=totals,
        report_status=True,
        progress_label="overall RDM",
    )
    print(f"All RDMs saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
