"""Figure 2 pairwise cross-temporal or fine-resolution same-time accuracy."""

import argparse
from functools import partial
import numpy as np
import xarray as xr
from sklearn import config_context
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from ._shared import (
    ROOT,
    stimulus_pairs,
    add_analysis_arguments,
    session_jobs,
    load_rates,
    neuron_subsets,
    run_jobs,
    save_array,
    check_output,
)


def cross_temporal_decoding_by_stim_pair(
    measurements,
    pairwise_component,
    decoder="linear_discriminant",
    random_state=42,
    progress=None,
    *,
    same_time=False,
):
    """Compute cross-validated decoding accuracy for each stimulus pair.

    Args:
        measurements (xr.DataArray): Firing rates with trials, neuron, and time
            dimensions, with stimulus IDs in the trials coordinate.
        pairwise_component (list[tuple[str, str]]): Stimulus-ID pairs generated
            by stimulus_pairs().
        decoder (str): "linear_discriminant" for linear discriminant analysis
            or "svm" for a linear support vector machine. Linear discriminant
            analysis uses a precision matrix estimated from within-stimulus
            training residuals and shared across pairs at each training time.
            The support vector machine is fitted separately for each pair and
            training time. Defaults to "linear_discriminant".
        random_state (int): Seed for shuffling stratified folds. Defaults to 42.
        progress (callable, optional): Callback receiving the completed and
            total fold counts. Defaults to None.
        same_time (bool): If False, evaluate each classifier at every test time
            to measure cross-temporal generalization. If True, evaluate only at
            its training time to measure same-time decoding. Defaults to False.

    Returns:
        xr.DataArray: Accuracy pooled over held-out trials, with dimensions
            (stim_pair, time_1, time_2) for cross-temporal generalization
            (training time, then test time), or (stim_pair, time) for same-time
            decoding.
    """
    if decoder not in ("svm", "linear_discriminant"):
        raise ValueError(f"Unknown decoder: {decoder!r}")
    neuron_dim = next(dim for dim in measurements.dims if "neuron" in dim)
    measurements = measurements.transpose("trials", neuron_dim, "time")
    values = measurements.values
    if not np.isfinite(values).all():
        raise ValueError("Decoding needs finite firing rates")
    if not np.issubdtype(values.dtype, np.floating):
        values = values.astype(np.float64)
    time = measurements.time.values
    _, n_neurons, n_time = values.shape
    stim_labels = measurements.trials.values
    # Sorted distinct stimulus IDs, stimulus index for each trial, trial counts.
    unique_stims, label_codes, stim_counts = np.unique(
        stim_labels, return_inverse=True, return_counts=True
    )
    n_splits = int(stim_counts.min())
    if n_splits < 2:
        raise ValueError(
            "Need at least 2 trials per stimulus for cross-temporal decoding"
        )

    label_index = {label: index for index, label in enumerate(unique_stims)}
    pair_codes = [(label_index[a], label_index[b]) for a, b in pairwise_component]
    n_pairs = len(pairwise_component)
    time_shape = (n_time,) if same_time else (n_time, n_time)
    acc_sum = np.zeros((n_pairs, *time_shape), dtype=np.float32)
    n_test_samples = np.zeros(n_pairs, dtype=np.int64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    for fold, (train_idx, test_idx) in enumerate(
        skf.split(np.zeros(len(stim_labels)), stim_labels), start=1
    ):
        train_values, test_values = values[train_idx], values[test_idx]
        train_codes, test_codes = label_codes[train_idx], label_codes[test_idx]
        train_groups = [
            np.flatnonzero(train_codes == s) for s in range(len(unique_stims))
        ]  # Trials for each unique stimulus.
        test_groups = [
            np.flatnonzero(test_codes == s) for s in range(len(unique_stims))
        ]
        if decoder == "linear_discriminant":
            # Only repeated training stimuli contribute within-stimulus variability.
            cov_mask = np.zeros(len(train_idx), dtype=bool)
            for index in train_groups:
                if len(index) >= 2:
                    cov_mask[index] = True
            if cov_mask.sum() < 2:
                raise ValueError(
                    f"CV fold {fold}: covariance estimation needs at least two training "
                    "observations from stimuli with at least two training trials"
                )
            means = np.stack(
                [train_values[index].mean(axis=0) for index in train_groups]
            )
            weights = np.empty(
                (n_pairs, n_time, n_neurons),
                dtype=np.result_type(values.dtype, np.float32),
            )
            biases = np.empty((n_pairs, n_time), dtype=np.float32)
            for i_t in range(n_time):
                x_train_t = train_values[:, :, i_t]
                residuals = np.empty_like(x_train_t)
                for s, index in enumerate(train_groups):
                    if len(index) >= 2:
                        residuals[index] = x_train_t[index] - means[s, :, i_t]
                # Contiguous arrays preserve rounding for near-zero decisions.
                precision = np.asarray(
                    LedoitWolf().fit(residuals[cov_mask]).precision_,
                    dtype=np.float32,
                    order="C",
                )
                means_t = np.ascontiguousarray(means[:, :, i_t])
                for i_pair, (s0, s1) in enumerate(pair_codes):
                    mu0, mu1 = means_t[s0], means_t[s1]
                    weights[i_pair, i_t] = precision @ (mu1 - mu0)
                    biases[i_pair, i_t] = -0.5 * (
                        mu1 @ precision @ mu1 - mu0 @ precision @ mu0
                    )  # Assumes equal class priors.

        for i_pair, (s0, s1) in enumerate(pair_codes):
            if decoder == "svm":
                index = np.concatenate([train_groups[s0], train_groups[s1]])
                X_train = train_values[index]
                y_train = (train_codes[index] == s1).astype(np.int8)
                # Class balance is unchanged across training times.
                class_counts = np.bincount(y_train)
                class_weight = {
                    label: len(y_train) / (2 * class_counts[label]) for label in (0, 1)
                }
                W = np.empty((n_time, n_neurons), dtype=np.float64)
                B = np.empty(n_time, dtype=np.float32)
                with config_context(skip_parameter_validation=True):
                    for i_t in range(n_time):
                        clf = SVC(kernel="linear", class_weight=class_weight, C=0.0001)
                        clf.fit(X_train[:, :, i_t], y_train)
                        W[i_t] = clf.coef_.reshape(-1)
                        B[i_t] = clf.intercept_[0]
            else:
                W, B = weights[i_pair], biases[i_pair]

            index = np.concatenate([test_groups[s0], test_groups[s1]])
            y_test = (test_codes[index] == s1).astype(
                np.int8
            )  # Positive score predicts s1.
            if same_time:
                # No train x test matrix is allocated, even temporarily.
                # test_values[index]: samples, neurons, times
                # W: times, neurons
                scores = np.einsum("snt,tn->st", test_values[index], W)
                scores += B[None, :]
                correct = (scores > 0) == y_test[:, None]
                acc_sum[i_pair] += correct.sum(axis=0).astype(np.float32)
            else:
                # t = test time; k = training time
                scores = np.einsum("snt,kn->stk", test_values[index], W, optimize=True)
                scores += B[None, None, :]
                correct = (scores > 0) == y_test[:, None, None]
                # Transpose test x train to train x test.
                acc_sum[i_pair] += correct.sum(axis=0).T.astype(np.float32)
            n_test_samples[i_pair] += len(y_test)
        if progress is not None:
            progress(fold, n_splits)

    time_dims = ("time",) if same_time else ("time_1", "time_2")
    result = xr.DataArray(
        acc_sum / n_test_samples.reshape((n_pairs,) + (1,) * len(time_dims)),
        coords={
            "stim_pair": [",".join(pair) for pair in pairwise_component],
            **{dim: time for dim in time_dims},
        },
        dims=("stim_pair", *time_dims),
    )
    for dim in time_dims:
        result[dim].attrs["units"] = "ms"
    return result


def sampling_times(args):
    """Build the selected analysis's grid; intervals and bounds are milliseconds."""
    if args.analysis == "same-time":
        interval_ms = args.same_time_interval_ms
    else:
        interval_ms = args.cross_temporal_interval_ms
    if not np.isfinite(interval_ms) or interval_ms <= 0:
        raise ValueError(
            "Sampling interval must be positive and finite, in milliseconds"
        )
    n_intervals = (args.t_max - args.t_min) / interval_ms
    if n_intervals < 1 or not np.isclose(
        n_intervals, round(n_intervals), rtol=0, atol=1e-7
    ):
        raise ValueError(
            "--t-min/--t-max must span a positive integer multiple of the selected "
            f"{interval_ms:g} ms sampling interval"
        )
    return args.t_min + np.arange(int(round(n_intervals)) + 1) * interval_ms


def process_session(job, report, args, pairs, output_dir):
    monkey, date, roi, target_n = job
    all_pairs = [pair for component_pairs in pairs.values() for pair in component_pairs]
    same_time = args.analysis == "same-time"
    times = sampling_times(args)
    interval_ms = float(times[1] - times[0])
    mode = "neuron_matched" if args.match_neurons else "full"
    paths = {
        component: output_dir / f"{monkey}_{date}_{roi}_{component}.xr"
        for component in pairs
    }
    for path in paths.values():
        check_output(path, args.overwrite)
    report(f"{date} {roi}: loading rates")
    stimuli = list(dict.fromkeys(s for pair in all_pairs for s in pair))
    data = load_rates(args.data_dir / f"{monkey}_{date}_{roi}.xr", times, stimuli)
    labels, counts = np.unique(data.trials.values, return_counts=True)
    if set(stimuli) != set(labels) or counts.min() < 2:
        raise ValueError(
            f"{monkey} {date} {roi}: all 56 occlusion stimuli need at least two trials; "
            "pairs are not silently excluded"
        )
    # Average neuron subsamples within session, using float32 accumulation.
    subsampling = data.shape[1] > target_n
    n_samples = args.num_subsamples if subsampling else 1
    totals = {}
    for i_sample, sample in enumerate(
        neuron_subsets(data, target_n, args, date, roi, "ctd"), start=1
    ):

        def progress(done, total):
            report(
                f"{date} {roi} | subsample {i_sample}/{n_samples} | folds complete {done}/{total}",
                completed=int(done == total),
            )

        progress(0, int(counts.min()))
        result = cross_temporal_decoding_by_stim_pair(
            sample,
            all_pairs,
            decoder=args.classifier,
            random_state=42,
            progress=progress,
            same_time=same_time,
        )
        start = 0
        for component, component_pairs in pairs.items():
            stop = start + len(component_pairs)
            component_acc = result.isel(stim_pair=slice(start, stop))
            start = stop
            if not subsampling:
                totals[component] = component_acc
            else:
                if component not in totals:
                    totals[component] = xr.zeros_like(component_acc, dtype=np.float32)
                totals[component] += component_acc.astype(np.float32)
    report(f"{date} {roi}: saving results")
    for component, result in totals.items():
        if subsampling:
            result = result / n_samples
        result.name = "accuracy"
        result.attrs.update(
            monkey=monkey,
            session_date=date,
            roi=roi,
            classifier=args.classifier,
            population=mode,
            n_neurons=target_n,
            num_subsamples=n_samples,
            subsample_seed=args.seed,
            analysis=args.analysis,
            sampling_interval_ms=interval_ms,
            preprocessed_sampling_interval_ms=data.attrs[
                "preprocessed_sampling_interval_ms"
            ],
        )
        save_array(result, paths[component])
    report(f"{date} {roi}: saved")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_analysis_arguments(parser)
    parser.set_defaults(match_neurons=True)
    parser.add_argument(
        "--analysis",
        choices=("cross-temporal", "same-time"),
        default="cross-temporal",
        help="Full CTD matrix or same-time curve",
    )
    # Same-time scoring/storage grow linearly with sampled times, so 1 ms gives
    # finer curves and cluster boundaries. Full CTD scores every train x test
    # time pair; 10 ms limits its quadratic scoring cost and matrix size.
    # These are sampling intervals, not independent temporal resolution: the
    # default preprocessed rates are smoothed with a 25-ms Gaussian kernel.
    parser.add_argument(
        "--same-time-interval-ms",
        type=float,
        default=1,
        help="Same-time sampling interval in milliseconds (default: 1)",
    )
    parser.add_argument(
        "--cross-temporal-interval-ms",
        type=float,
        default=10,
        help="Train and test sampling interval in milliseconds for CTD (default: 10)",
    )
    parser.add_argument(
        "--classifier",
        choices=("linear_discriminant", "svm"),
        default="linear_discriminant",
    )
    args = parser.parse_args()
    times = sampling_times(args)
    # Validate every input grid before workers start or results are written.
    jobs, total_subsamples = session_jobs(args, times=times)
    category = xr.load_dataarray(args.category_path)
    pairs = stimulus_pairs(category)
    mode = "neuron_matched" if args.match_neurons else "full"
    analysis_dir = (
        "same_time_decoding"
        if args.analysis == "same-time"
        else "cross_temporal_decoding"
    )
    output_dir = (
        (args.output_dir or ROOT / "output" / analysis_dir) / args.classifier / mode
    )
    if args.analysis == "same-time":
        output_dir = output_dir / f"{args.same_time_interval_ms:g}ms"
    elif args.cross_temporal_interval_ms != 10:
        output_dir = output_dir / f"{args.cross_temporal_interval_ms:g}ms"

    process = partial(process_session, args=args, pairs=pairs, output_dir=output_dir)
    run_jobs(
        process,
        jobs,
        args.n_jobs,
        total_subsamples=total_subsamples,
        report_status=True,
    )


if __name__ == "__main__":
    main()
