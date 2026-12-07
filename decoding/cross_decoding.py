"""Figure 3 isolated/fragment cross-decoding and object-presence AUROC."""

import argparse
import itertools
from functools import partial
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import roc_auc_score
from utils import average_by
from ._shared import (
    ROOT,
    add_analysis_arguments,
    session_jobs,
    load_rates,
    neuron_subsets,
    run_jobs,
    check_output,
)


def _predict_pairwise_lda(X_train_t, y_train, X_test_t, precision):
    """
    fisher linear discriminant analysis (LDA)
    X_train_t: (n_train, n_neurons)
    y_train: array-like of 2 class labels
    X_test_t: (n_test, n_neurons)
    precision: (n_neurons, n_neurons)
    """
    X_train_t = np.asarray(X_train_t, dtype=np.float32)
    X_test_t = np.asarray(X_test_t, dtype=np.float32)
    y_train = np.asarray(y_train)

    classes = np.unique(y_train)
    if len(classes) != 2:
        raise ValueError(f"Expected exactly 2 classes, got {classes}")

    c0, c1 = classes[0], classes[1]

    mu0 = X_train_t[y_train == c0].mean(axis=0)
    mu1 = X_train_t[y_train == c1].mean(axis=0)

    # Fisher LDA direction using pooled precision
    w = precision @ (mu1 - mu0)

    b = -0.5 * (mu1 @ precision @ mu1 - mu0 @ precision @ mu0)

    scores = X_test_t @ w + b
    y_pred = np.where(scores > 0, c1, c0)
    return y_pred


def compare_isolated_vs_fragment_decoders(roi_data, category_cond_idx, progress=None):
    """Do neural representations of occluded objects rely on visible parts or inferred wholes?
    we train two classifiers to test decoding accuracy on
    occluded stimuli that differ in back object only
    - one on full object stimulus trials (back object 1 vs back object 2)
    - one on deleted object fragment trials (that match the visible part of the occluded stimuli,
        back object 1 vs back object 2)
    """
    categories = category_cond_idx.front.values
    category_pairs = list(
        itertools.combinations(categories, 2)
    )  # all possible pairs of categories
    _, n_neurons, n_time = roi_data.shape

    single_obj_idx = category_cond_idx.values.diagonal()
    deleted_idx = set(category_cond_idx.values.flatten()) - set(single_obj_idx)
    deleted_idx = [idx + "_partial" for idx in deleted_idx]
    train_idx = np.concatenate([single_obj_idx, deleted_idx])
    train_data = roi_data.loc[roi_data.trials.isin(train_idx)]
    trial_ids, trial_counts = np.unique(train_data.trials.values, return_counts=True)
    assert np.all(trial_counts >= 2), (
        f"Each training stimulus must have at least two repetitions; "
        f"fewer found for: {trial_ids[trial_counts < 2].tolist()}"
    )
    average_train_data = average_by(train_data, "trials", "trials")
    residuals = train_data - average_train_data.loc[train_data.trials]

    global_precisions = np.zeros(
        (n_time, n_neurons, n_neurons),
        dtype=np.float32,
    )
    for i_t in range(n_time):
        if progress is not None:
            progress(f"covariance timepoint {i_t + 1}/{n_time}")
        residuals_t = residuals[:, :, i_t].values  # trials x neurons
        lw = LedoitWolf().fit(residuals_t)
        global_precisions[i_t] = lw.precision_.astype(np.float32)

    acc_df = []
    n_pairs = len(category_pairs) * (len(categories) - 2)
    i_pair = 0

    # back category 1, back category 2
    for cat1, cat2 in category_pairs:  # we look at all possible category pairs
        # single object pair data
        obj1_idx, obj2_idx = (
            category_cond_idx.loc[cat1, cat1].item(),
            category_cond_idx.loc[cat2, cat2].item(),
        )
        stim1_data = roi_data.loc[obj1_idx]
        stim2_data = roi_data.loc[obj2_idx]

        X_full = xr.concat([stim1_data, stim2_data], dim="trials")
        y_full = [cat1] * len(stim1_data) + [cat2] * len(stim2_data)
        front_categories = [c for c in categories if c not in {cat1, cat2}]
        for front in front_categories:
            i_pair += 1
            if progress is not None:
                progress(f"pair {i_pair}/{n_pairs}")
            stim1_idx = category_cond_idx.loc[
                front, cat1
            ].item()  # back object differs only
            stim2_idx = category_cond_idx.loc[front, cat2].item()

            # object fragment deleted trials that match the visible part of the occluded stimuli
            stim1_deleted = roi_data.loc[stim1_idx + "_partial"]
            stim2_deleted = roi_data.loc[stim2_idx + "_partial"]
            X_deleted = xr.concat([stim1_deleted, stim2_deleted], dim="trials")
            y_deleted = [cat1] * len(stim1_deleted) + [cat2] * len(stim2_deleted)
            # test on occluded stimuli
            X_test = xr.concat(
                [roi_data.loc[stim1_idx], roi_data.loc[stim2_idx]], dim="trials"
            )
            y_test = [cat1] * len(roi_data.loc[stim1_idx]) + [cat2] * len(
                roi_data.loc[stim2_idx]
            )

            for i_t, time in enumerate(roi_data.time.values):
                X_full_t = X_full.sel({"time": time})
                X_deleted_t = X_deleted.sel({"time": time})
                X_test_t = X_test.sel({"time": time})

                precision_t = global_precisions[i_t]

                pred_full = _predict_pairwise_lda(
                    X_train_t=X_full_t,
                    y_train=y_full,
                    X_test_t=X_test_t,
                    precision=precision_t,
                )
                pred_deleted = _predict_pairwise_lda(
                    X_train_t=X_deleted_t,
                    y_train=y_deleted,
                    X_test_t=X_test_t,
                    precision=precision_t,
                )

                acc_by_full = np.mean(pred_full == y_test)
                acc_by_deleted = np.mean(pred_deleted == y_test)

                df = pd.DataFrame(
                    {
                        "t": [time],
                        "cat1": cat1,
                        "cat2": cat2,
                        "front": front,
                        "acc_by_full": acc_by_full,
                        "acc_by_deleted": acc_by_deleted,
                    }
                )
                acc_df.append(df)
            if progress is not None:
                progress(f"pair {i_pair}/{n_pairs}: complete")
    acc_df = pd.concat(acc_df, ignore_index=True)
    return acc_df


def cross_decode_object_presence(
    roi_data,
    category_cond_idx,
    C=1.0,  # inverse regularization strength
    max_iter=1000,
    progress=None,
):
    """Measure isolated-object detector generalization to occlusions and fragments.

    At each timepoint, train one binary logistic detector per object on isolated
    responses (one identity versus the other seven). Unlike pairwise decoders,
    these eight detectors provide independent evidence for front and back objects
    when applied to occlusion stimuli, and for matched visible object fragments.
    Back objects and their fragments share visible object content, so differences
    in generalization measure modulation by the co-present front object.

    Pool trial-level scores per detector and condition to compute AUROC for the
    front object (``front_occluded``), back object (``back_occluded``), and fragment
    (``deleted``). For each stimulus, the six identities outside its defining
    front/back pair supply absent-object negatives, using the same exclusion for
    matched fragments. Return AUROC by time, condition, and object; averaging
    across identities and recording sessions is performed downstream.
    """

    categories = list(category_cond_idx.front.values)
    n_cat = len(categories)

    # single-object stimuli
    obj_to_single_idx = {
        obj: category_cond_idx.loc[obj, obj].item() for obj in categories
    }
    single_obj_idx = np.array(list(obj_to_single_idx.values()))

    # all ordered front/back occlusion pairs (exclude diagonal)
    pair_records = []
    for front_obj, back_obj in itertools.permutations(categories, 2):
        occluded_idx = category_cond_idx.loc[front_obj, back_obj].item()
        pair_records.append(
            {
                "front_obj": front_obj,
                "back_obj": back_obj,
                "occluded_idx": occluded_idx,
                "deleted_idx": f"{occluded_idx}_partial",
            }
        )
    assert len(pair_records) == n_cat * (n_cat - 1)

    # training data: all single-object trials
    X_train_all = roi_data.loc[roi_data.trials.isin(single_obj_idx)]
    train_stim_ids = np.asarray(X_train_all.trials.values)

    # multilabel training target for single-object trials: exactly one positive per row
    Y_train = np.column_stack(
        [(train_stim_ids == obj_to_single_idx[obj]).astype(int) for obj in categories]
    )

    base_clf = LogisticRegression(
        penalty="l2",
        C=C,
        solver="liblinear",
        class_weight="balanced",
        max_iter=max_iter,
        random_state=42,
    )

    auc_rows = []

    n_time = len(roi_data.time)
    for i_t, time in enumerate(roi_data.time.values, start=1):
        step = f"timepoint {i_t}/{n_time}"
        if progress is not None:
            progress(step + ": fitting")
        X_train_t = X_train_all.sel({"time": time})

        clf = OneVsRestClassifier(base_clf)
        clf.fit(X_train_t, Y_train)
        if progress is not None:
            progress(step + ": scoring")

        # pooled trial-level storage for AUROC within this session/time
        pooled = {
            "front_occluded": {
                obj: {"y_true": [], "y_score": []} for obj in categories
            },
            "back_occluded": {obj: {"y_true": [], "y_score": []} for obj in categories},
            "deleted": {obj: {"y_true": [], "y_score": []} for obj in categories},
        }

        for rec in pair_records:
            front_obj, back_obj = rec["front_obj"], rec["back_obj"]

            occluded_X = roi_data.loc[rec["occluded_idx"], :, time]
            deleted_X = roi_data.loc[rec["deleted_idx"], :, time]
            occ_prob = clf.predict_proba(occluded_X)
            del_prob = clf.predict_proba(deleted_X)
            # pooled AUROC record
            for obj_idx, obj in enumerate(categories):
                occ_score = occ_prob[:, obj_idx]
                del_score = del_prob[:, obj_idx]

                # front occluded:
                # positive if object is in front
                # negative if object is absent
                # exclude trials where object is in back
                if obj == front_obj:
                    pooled["front_occluded"][obj]["y_true"].extend(
                        np.ones(len(occ_score), dtype=int)
                    )
                    pooled["front_occluded"][obj]["y_score"].extend(occ_score)
                elif obj != back_obj:
                    pooled["front_occluded"][obj]["y_true"].extend(
                        np.zeros(len(occ_score), dtype=int)
                    )
                    pooled["front_occluded"][obj]["y_score"].extend(occ_score)

                # back_occluded:
                # positive if object is in back
                # negative if object is absent
                # exclude trials where object is in front
                if obj == back_obj:
                    pooled["back_occluded"][obj]["y_true"].extend(
                        np.ones(len(occ_score), dtype=int)
                    )
                    pooled["back_occluded"][obj]["y_score"].extend(occ_score)
                elif obj != front_obj:
                    pooled["back_occluded"][obj]["y_true"].extend(
                        np.zeros(len(occ_score), dtype=int)
                    )
                    pooled["back_occluded"][obj]["y_score"].extend(occ_score)

                # deleted:
                # positive if deleted fragment belongs to this object
                # negative if object is absent
                # Exclude the visually deleted front object from negative fragment trials.
                if obj == back_obj:
                    pooled["deleted"][obj]["y_true"].extend(
                        np.ones(len(del_score), dtype=int)
                    )
                    pooled["deleted"][obj]["y_score"].extend(del_score)
                elif obj != front_obj:
                    pooled["deleted"][obj]["y_true"].extend(
                        np.zeros(len(del_score), dtype=int)
                    )
                    pooled["deleted"][obj]["y_score"].extend(del_score)

        for condition in ["front_occluded", "back_occluded", "deleted"]:
            for obj in categories:
                y_true = np.asarray(pooled[condition][obj]["y_true"], dtype=int)
                y_score = np.asarray(pooled[condition][obj]["y_score"], dtype=float)

                if len(np.unique(y_true)) == 2:
                    auc = roc_auc_score(y_true, y_score)
                else:
                    auc = np.nan

                auc_rows.append(
                    {
                        "t": time,
                        "condition": condition,
                        "object": obj,
                        "auc": auc,
                    }
                )
        if progress is not None:
            progress(step + ": complete")

    auc_df = pd.DataFrame(auc_rows)
    return auc_df


def process_session(job, report, args, category, output_dir):
    monkey, date, roi, target_n = job
    times = np.arange(args.t_min, args.t_max + 1, 10)
    path = output_dir / f"{monkey}_{date}_{roi}.csv"
    check_output(path, args.overwrite)
    report(f"{date} {roi}: loading rates")
    data = load_rates(args.data_dir / f"{monkey}_{date}_{roi}.xr", times)
    if np.unique(data.trials.values, return_counts=True)[1].min() < 2:
        raise ValueError(
            f"{monkey} {date} {roi}: decoding requires repeated trials per stimulus"
        )
    results = []
    n_samples = args.num_subsamples if data.shape[1] > target_n else 1
    for i_sample, sample in enumerate(
        neuron_subsets(data, target_n, args, date, roi, "cd"), start=1
    ):

        def progress(message, completed=0):
            report(
                f"{date} {roi} | subsample {i_sample}/{n_samples} | {message}",
                completed=completed,
            )

        if args.analysis == "isolated_vs_fragment_decoding":
            result = compare_isolated_vs_fragment_decoders(
                sample, category, progress=progress
            )
        else:
            result = cross_decode_object_presence(sample, category, progress=progress)
        results.append(result)
        progress("complete", completed=1)
    report(f"{date} {roi}: averaging {len(results)} subsamples")
    values = (
        ["acc_by_full", "acc_by_deleted"]
        if args.analysis == "isolated_vs_fragment_decoding"
        else ["auc"]
    )
    if len(results) == 1:
        result = results[0]
    else:
        groups = [column for column in results[0].columns if column not in values]
        result = (
            pd.concat(results, ignore_index=True)
            .groupby(groups, as_index=False)[values]
            .mean()
        )
    result["monkey"], result["session_date"], result["roi"] = monkey, date, roi
    report(f"{date} {roi}: saving results")
    result.to_csv(path, index=False)
    report(f"{date} {roi}: saved")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_analysis_arguments(parser)
    parser.set_defaults(match_neurons=False)
    parser.add_argument(
        "--analysis",
        choices=("isolated_vs_fragment_decoding", "object_presence_auroc"),
        default="isolated_vs_fragment_decoding",
    )
    args = parser.parse_args()
    jobs, total_subsamples = session_jobs(args)
    category = xr.load_dataarray(args.category_path)
    tag = args.analysis + ("_neuron_matched" if args.match_neurons else "")
    output_dir = (args.output_dir or ROOT / "output/cross_decoding") / tag

    process = partial(
        process_session, args=args, category=category, output_dir=output_dir
    )
    run_jobs(
        process,
        jobs,
        args.n_jobs,
        report_status=True,
        total_subsamples=total_subsamples,
    )


if __name__ == "__main__":
    main()
