import argparse
import json
import multiprocessing as mp
import os
import warnings
import re
from contextlib import contextmanager
from functools import lru_cache
from itertools import zip_longest
from queue import Empty
from time import monotonic
from tqdm import tqdm
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import interp1d
from threadpoolctl import threadpool_limits
from mds import RDM_METHOD

from dnn.checkpoints import unique_checkpoint, inspect_checkpoint, load_checkpoint_model
from dnn import NETWORK_TYPES, RDM_COMPARISONS

ROOT = Path(__file__).resolve().parents[1]


def load_stimuli(stimulus_dir, device="cpu"):
    import torch
    from PIL import Image
    from torchvision import transforms as T

    paths = sorted(
        path
        for path in Path(stimulus_dir).glob("*.bmp")
        if "partial" not in path.name and not path.name.startswith("._")
    )
    if not paths:
        raise FileNotFoundError(f"No stimulus BMPs in {stimulus_dir}")
    transform = T.Compose(
        [
            T.Resize(96),
            T.ToTensor(),
            T.Normalize(
                (0.439768522977829, 0.4143124222755432, 0.39259102940559387),
                (0.2156173139810562, 0.20490702986717224, 0.20918463170528412),
            ),
        ]
    )
    images, stims = [], []
    for path in paths:
        match = re.fullmatch(r"stimulus(\d+)\.bmp", path.name)
        assert match is not None, f"Unexpected stimulus filename: {path.name}"
        stims.append(match[1])
        with Image.open(path) as image:
            assert image.mode == "RGB", f"Expected an RGB stimulus: {path}"
            images.append(transform(image))
    return torch.stack(images).to(device), stims


def find_neural_rdms(neural_rdm_dir, roi, interval=10, distance_type=RDM_METHOD):
    paths = {}
    # Prefer the requested sampling interval, then 10-ms and 1-ms movies.
    candidates = list(
        Path(neural_rdm_dir).glob(
            f"*_rdm_movie_{roi}_{distance_type}_unit_*ms.hdf5"
        )
    )
    candidates.sort(
        key=lambda p: (
            f"_unit_{interval}ms" in p.name,
            "_unit_10ms" in p.name,
            "_unit_1ms" in p.name,
            p.name,
        )
    )
    for path in candidates:
        paths[path.name.split("_")[0]] = path
    if not paths:
        raise FileNotFoundError(
            f"No {roi} {distance_type} RDM movies in {neural_rdm_dir}; run python -m mds.generate_rdms first"
        )
    return {date: paths[date] for date in sorted(paths)}


def load_neural_rdm(path, time_range=(0, 450), interval=10):
    from rsatoolbox.rdm.rdms import load_rdm

    times = np.arange(time_range[0], time_range[1] + 1, interval)
    rdm = load_rdm(str(path), file_type="hdf5")
    if rdm.dissimilarity_measure != RDM_METHOD:
        raise ValueError(f"{path}: expected raw crossnobis distances")
    available = np.asarray(rdm.rdm_descriptors["time"])
    if not np.isin(times, available).all():
        message = f"{path}: requested time samples are unavailable. Input neural RDMs must cover the requested bounds at {interval}-ms spacing; neural distances are not interpolated."
        warnings.warn(message, stacklevel=2)
        raise ValueError(message)
    indices = [np.flatnonzero(available == time)[0] for time in times]
    rdm = rdm[indices]
    full_stims = [
        stim for stim in rdm.pattern_descriptors["stims"] if "_partial" not in str(stim)
    ]
    rdm = rdm.subset_pattern("stims", full_stims)
    if not np.isfinite(rdm.dissimilarities).all():
        raise ValueError(f"{path}: nonfinite neural distances")
    return rdm


def get_neural_rdms(
    rois,
    neural_rdm_dir,
    time_range=(0, 450),
    interval=10,
    distance_type=RDM_METHOD,
    session_dates=None,
):
    if interval < 1 or time_range[0] > time_range[1]:
        raise ValueError("Require a positive interval and ordered time bounds")
    if interval != 10:
        warnings.warn(
            "RSA uses a 10-ms sampling interval by default. Input neural RDMs must contain every requested time sample; neural distances are not interpolated.",
            stacklevel=2,
        )
    paths = {
        roi: find_neural_rdms(neural_rdm_dir, roi, interval, distance_type)
        for roi in rois
    }
    # Require both ROIs for every available session; never silently intersect them.
    sessions = sorted(set().union(*(set(p) for p in paths.values())))
    if session_dates is not None:
        sessions = list(session_dates)
    stim_order = None
    arrays = []
    times = np.arange(time_range[0], time_range[1] + 1, interval)
    for roi in rois:
        session_rdms = []
        for session in sessions:
            if session not in paths[roi]:
                raise FileNotFoundError(
                    f"{neural_rdm_dir}: missing {roi} RDM for session {session}"
                )
            rdm = load_neural_rdm(paths[roi][session], time_range, interval)
            order = list(map(str, rdm.pattern_descriptors["stims"]))
            if stim_order is None:
                stim_order = order
            elif order != stim_order:
                raise ValueError(
                    f"{paths[roi][session]}: stimulus order differs between sessions/ROIs"
                )
            session_rdms.append(rdm.dissimilarities)
        arrays.append(np.stack(session_rdms))
    values = np.stack(arrays)
    result = (
        xr.DataArray(
            values,
            dims=("roi", "session", "time", "stims"),
            coords={
                "roi": rois,
                "session": sessions,
                "time": times,
                "stims": np.arange(values.shape[-1]),
            },
        ),
        stim_order,
    )
    return result


def layer_block(layer_name):
    """Block index; maxpool-k is the first operation of block k+1."""
    return int(layer_name.split("-")[-1]) + ("maxpool" in layer_name)


def get_model_rdms(model, stim_tensor, stims, stim_order):
    """calculate model RDMs from model activations
    model: model object
    stim_tensor: tensor of shape (n_stim, 3, H, W)
    stims: list of stimulus names corresponding to stim_tensor stimulus order
    stim_order: the stim_order from other RDMs (e.g. neural RDMs) to verify stimulus order
    """
    import torch
    from rsatoolbox.data import TemporalDataset
    from rsatoolbox.rdm import calc_rdm_movie
    from dnn.activation_collector import (
        ActivationCollector,
        register_activation_collector,
    )

    collector = ActivationCollector()
    register_activation_collector(model.recurrent_net, collector)
    model.recurrent_net._act_collector.clear()
    with torch.no_grad():
        _ = model(stim_tensor)
    # Forward hooks store layer activations for each model timestep.
    activations = model.recurrent_net._act_collector.activations
    collector.remove()
    model.recurrent_net._act_collector = None

    obs_des = {"stims": stims}
    model_rdms = dict()
    for layer_key in activations.keys():  # sorted by time steps
        layer_idx = layer_block(layer_key)
        model_timestep, layer_acts = [], []
        for layer_act in activations[layer_key]:
            tensor, t = layer_act["tensor"], layer_act["t"]
            model_timestep.append(t)
            layer_acts.append(
                tensor.flatten(1).cpu().numpy()
            )  # tensor shape: (n_stim, n_unit)
        layer_acts = np.stack(layer_acts)  # shape: (num_timesteps, n_stim, n_unit)
        layer_acts = np.transpose(
            layer_acts, (1, 2, 0)
        )  # shape: (n_stim, n_unit, num_timesteps)

        assert len(model_timestep) == model.num_timesteps - layer_idx

        chn_des = {"units": np.arange(layer_acts.shape[1])}
        time_des = {"time": model_timestep}
        temporal_dataset = TemporalDataset(
            layer_acts,
            obs_descriptors=obs_des,
            channel_descriptors=chn_des,
            time_descriptors=time_des,
        )

        rdm_movie = calc_rdm_movie(
            temporal_dataset,
            method="euclidean",
            descriptor="stims",
            time_descriptor="time",
        )
        assert (
            rdm_movie.pattern_descriptors["stims"] == stim_order
        )  # verify rsatoolbox stim order
        model_rdms[layer_key] = rdm_movie

    return model_rdms


def prepare_rdm_vectors(movies, compare_method="corr"):
    """Flatten time and pairs, centering globally for Pearson correlation."""
    if compare_method not in RDM_COMPARISONS:
        raise ValueError(f"Unsupported RDM comparator: {compare_method}")
    vectors = movies.reshape(*movies.shape[:-2], -1)
    if compare_method == "corr":
        vectors = vectors - vectors.mean(axis=-1, keepdims=True)
    return vectors


def compare_rdm_vectors(x, y, compare_method="corr"):
    """Compare movie vectors prepared with the same comparator."""
    if compare_method not in RDM_COMPARISONS:
        raise ValueError(f"Unsupported RDM comparator: {compare_method}")
    numerator = (x * y).sum(axis=-1)
    denominator = np.sqrt((x**2).sum(axis=-1)) * np.sqrt((y**2).sum(axis=-1))
    if compare_method == "corr":
        return numerator / denominator
    # rsatoolbox defines cosine similarity as zero for a zero-norm vector.
    return np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0
    )


def _prepare_movie_comparison(movies, method):
    """Cache target movies and norms for all sessions."""
    if method not in RDM_COMPARISONS:
        raise ValueError(f"Unsupported RDM comparator: {method}")
    values = np.asarray(movies, dtype=float)
    if method == "corr":
        values = values - values.mean(axis=(-2, -1), keepdims=True)
    return {
        "method": method,
        "neural_movies": values,
        "neural_norm": np.sqrt(np.einsum("rstd,rstd->rs", values, values)),
    }


def _compare_model_movie(movie, metric):
    """Score one candidate against every session using cached target movies."""
    values = np.asarray(movie, dtype=float)
    method = metric["method"]
    if method == "corr": # neural RDMs centered in _prepare_movie_comparison
        values = values - values.mean(axis=(-2, -1), keepdims=True)
    # model: ROI x time x distances; neural: ROI x sessions x time x distances
    numerator = np.einsum("rtd,rstd->rs", values, metric["neural_movies"])
    norm_sq = np.einsum("rtd,rtd->r", values, values)[:, None]
    denominator = np.sqrt(norm_sq) * metric["neural_norm"]
    if method == "corr":
        return numerator / denominator
    return np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0
    )


def get_valid_layer_pairs(layer_names):
    """List layer pairs with the V4 block index strictly below the TEO block index.
    """

    valid_combinations = []
    # generate all possible pairs (order matters for the loop, but we filter below)
    for layer_v4 in layer_names:
        for layer_te in layer_names:
            idx_v4 = layer_block(layer_v4)
            idx_te = layer_block(layer_te)

            # strict hierarchy: TE layer index must be > V4 layer index
            if idx_te > idx_v4:
                valid_combinations.append((layer_v4, layer_te))
    return valid_combinations


def interpolate_model_rdm(model_rdm, start_time, predicted_time, neural_time_axis):
    """interpolate model RDMs to neural time axis

    model_rdm: np.array of shape (T, n_dissimilarities)
    start_time: float, the time point when the model starts
    predicted_time: np.array of shape (T,), predicted time points for each model time step
    neural_time_axis: np.array of shape (N,), neural time points to interpolate to

    Returns:
        interpolated_model_rdms: np.array of shape (N, n_dissimilarities)
    """
    # Create an interpolation function for the model RDMs
    # This function can map any continuous time point to a model RDM vector.
    interp_func = interp1d(
        predicted_time,
        model_rdm,
        axis=0,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
    )
    # Interpolate the model's trajectory at the fixed neural time points
    interpolated_model_rdms = interp_func(neural_time_axis)

    # Calculate the correlation between the two full trajectories
    # We correlate the flattened trajectories.
    # apply zero mask for time points before the model starts
    mask = neural_time_axis < start_time
    interpolated_model_rdms[mask] = np.zeros_like(interpolated_model_rdms[mask])

    return interpolated_model_rdms


def grid_search_temporal_model(
    model_rdms,
    neural_rdms,
    start_range,
    duration_range,
    compare_method="corr",
    progress=None,
):
    """Fit V4 onset and shared timestep duration for a hierarchical layer pair.

    The V4 layer precedes the TEO layer. V4 onset is fitted independently of
    absolute layer index, and TEO onset equals V4 onset plus the layer-index
    difference multiplied by timestep duration.

    Args:
        model_rdms (dict): A dictionary where keys are layer names and values are
            np.array of shape (T, n_dissimilarities) representing the model RDM
        neural_rdms (np.array): Shape (R, S, N, n_dissimilarities),
            where R is the number of ROIs,
            S is the number of sessions
            and N is the number of neural timepoints.
        start_range (np.array): Array of start_time values to search.
        duration_range (np.array): Array of duration values to search.

    Returns:
        DataFrame of candidate parameters and mean scores across sessions.
    """
    assert np.array_equal(neural_rdms.roi.values, np.array(["V4", "TEO"]))
    comparison = _prepare_movie_comparison(neural_rdms.values, compare_method)
    parameters, scores = _score_model_grid(
        model_rdms,
        neural_rdms.time.values,
        start_range,
        duration_range,
        comparison,
        progress,
    )
    means = scores.mean(axis=-1)
    parameters.insert(3, "v4_corr", means[:, 0])
    parameters["teo_corr"] = means[:, 1]
    return parameters


def _score_model_grid(
    model_rdms, neural_time_axis, start_range, duration_range, comparison, progress=None
):
    """Evaluate each candidate once per recorded session, retaining its score."""
    n_roi = comparison["neural_norm"].shape[0]
    if n_roi != 2:
        raise ValueError("Temporal fitting requires V4 and TEO in that order")
    record, score_rows = [], []
    valid_layer_pairs = get_valid_layer_pairs(list(model_rdms.keys()))
    for layer_index, (l_v4, l_teo) in enumerate(
        tqdm(
            valid_layer_pairs,
            desc="Grid Search over Layers",
            disable=mp.current_process().name != "MainProcess",
        )
    ):
        l_v4_rdm = model_rdms[l_v4].dissimilarities
        l_teo_rdm = model_rdms[l_teo].dissimilarities
        layer_diff = layer_block(l_teo) - layer_block(l_v4)

        steps_v4 = np.arange(l_v4_rdm.shape[0])
        steps_teo = np.arange(l_teo_rdm.shape[0])

        # start time indicate the time point when V4 starts
        for start_index, t_start_v4 in enumerate(start_range):
            for duration in duration_range:
                # 1. Calculate the predicted time points (in ms) for the model's T steps
                v4_predicted_time = t_start_v4 + steps_v4 * duration
                t_start_teo = t_start_v4 + layer_diff * duration
                teo_predicted_time = t_start_teo + steps_teo * duration
                if teo_predicted_time[0] > neural_time_axis[-1]:
                    # TE starts after the last neural time point, skip
                    continue

                v4_predicted_rdm = interpolate_model_rdm(
                    l_v4_rdm,
                    t_start_v4,
                    v4_predicted_time,
                    neural_time_axis,
                )  # shape: (N, n_dissimilarities)
                teo_predicted_rdm = interpolate_model_rdm(
                    l_teo_rdm,
                    t_start_teo,
                    teo_predicted_time,
                    neural_time_axis,
                )  # shape: (N, n_dissimilarities)
                # ROIs x time x n_dissimilarities
                predicted_rdm = np.stack([v4_predicted_rdm, teo_predicted_rdm], axis=0)
                assert predicted_rdm.shape == (
                    n_roi,
                    neural_time_axis.size,
                    l_v4_rdm.shape[1],
                )
                corrs = _compare_model_movie(predicted_rdm, comparison)
                assert corrs.shape == comparison["neural_norm"].shape
                score_rows.append(corrs)

                curr_record = dict()
                for i_roi, roi in enumerate(("V4", "TEO")):
                    curr_record[f"{roi.lower()}_layer"] = l_v4 if roi == "V4" else l_teo
                    curr_record[f"{roi.lower()}_start_time"] = (
                        t_start_v4 if roi == "V4" else t_start_teo
                    )
                    if i_roi == 0:
                        curr_record["duration"] = duration

                record.append(curr_record)

            if progress is not None:
                progress(
                    layer_index * len(start_range) + start_index + 1,
                    len(valid_layer_pairs) * len(start_range),
                )

    if not record:
        raise ValueError("No valid temporal model candidates")
    return pd.DataFrame(record), np.stack(score_rows)


def calc_test_performance(
    best_params,
    model_rdms,
    neural_rdms,
    compare_method="corr",
):
    test_performance = best_params.copy()
    neural_time_axis = neural_rdms.time.values
    duration = best_params.duration.item()
    for roi in neural_rdms.roi.values:
        l_roi = best_params[f"{roi.lower()}_layer"]
        l_rdm = model_rdms[l_roi].dissimilarities
        steps_roi = np.arange(l_rdm.shape[0])

        predicted_time = (
            best_params[f"{roi.lower()}_start_time"].item() + steps_roi * duration
        )
        predicted_rdm = interpolate_model_rdm(
            l_rdm,
            best_params[f"{roi.lower()}_start_time"].item(),
            predicted_time,
            neural_time_axis,
        )  # shape: (N, n_dissimilarities)
        assert predicted_rdm.shape == (
            neural_time_axis.size,
            l_rdm.shape[1],
        )

        corr = compare_rdm_vectors(
            prepare_rdm_vectors(predicted_rdm, compare_method),
            prepare_rdm_vectors(neural_rdms.loc[roi].values, compare_method),
            compare_method,
        )
        test_performance[f"{roi.lower()}_corr"] = corr.item()
    return test_performance


def fit_session(
    monkey,
    session_date,
    model_rdms,
    neural_rdms,
    start_range,
    duration_range,
    model_row,
    compute_noise_ceiling,
    compare_method="corr",
    progress=None,
    scored_grid=None,
):
    n_roi = neural_rdms.shape[0]
    curr_session_rdms = neural_rdms.sel({"session": session_date})
    assert (
        curr_session_rdms.shape[0] == 2 and curr_session_rdms.ndim == 3
    )  # roi, time, stims
    other_sessions = [
        date for date in neural_rdms.session.values if date != session_date
    ]
    other_session_rdms = neural_rdms.sel({"session": other_sessions})
    assert (
        other_session_rdms.shape[0] == 2 and other_session_rdms.ndim == 4
    )  # roi, session, time, stims
    average_neural_rdm = other_session_rdms.mean("session").values
    if scored_grid is None:
        session_record = grid_search_temporal_model(
            model_rdms,
            other_session_rdms,
            start_range,
            duration_range,
            compare_method,
            progress,
        )
    else:
        parameters, scores = scored_grid
        sessions = list(neural_rdms.session.values)
        target_index = sessions.index(session_date)
        training_indices = [
            i for i, session in enumerate(sessions) if session != session_date
        ]
        means = scores[:, :, training_indices].mean(axis=-1)
        session_record = parameters.copy()
        session_record.insert(3, "v4_corr", means[:, 0])
        session_record["teo_corr"] = means[:, 1]
    session_record = session_record.reset_index()
    session_record.drop(columns="index", inplace=True)
    session_record["network"] = model_row.network
    session_record["kernel_size"] = model_row.kernel_size
    session_record["timestep"] = model_row.timestep
    session_record["session"] = session_date
    session_record["compare_method"] = compare_method
    # Select using training sessions, then score the held-out session.
    best_idx = (session_record.teo_corr + session_record.v4_corr).idxmax()
    best_row = session_record.iloc[best_idx]
    if scored_grid is None:
        session_test = calc_test_performance(
            best_row, model_rdms, curr_session_rdms, compare_method
        )
    else:
        session_test = best_row.copy()
        session_test["v4_corr"] = scores[best_idx, 0, target_index]
        session_test["teo_corr"] = scores[best_idx, 1, target_index]

    noise_ceiling = None
    if compute_noise_ceiling:
        target_vectors = prepare_rdm_vectors(curr_session_rdms.values, compare_method)
        lower_bound = compare_rdm_vectors(
            prepare_rdm_vectors(average_neural_rdm, compare_method),
            target_vectors,
            compare_method,
        )
        upper_bound = compare_rdm_vectors(
            prepare_rdm_vectors(neural_rdms.mean("session").values, compare_method),
            target_vectors,
            compare_method,
        )
        noise_ceiling = pd.DataFrame(
            {
                "roi": curr_session_rdms.roi.values,
                "session": [session_date] * n_roi,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "compare_method": compare_method,
            }
        )
    return monkey, session_record, session_test, noise_ceiling


_RSA_WORKER_CONTEXT = None
_RSA_WORKER_STATUS = None
_RSA_COMPARISONS = {}


@lru_cache(maxsize=1)
def _load_fit_model(cache_path, model_name, timesteps, stim_order):
    """Keep at most one CPU model RDM cache resident in each fitting worker."""
    from rsatoolbox.rdm import RDMs

    with np.load(cache_path, allow_pickle=False) as cached:
        metadata = json.loads(str(cached["metadata_json"].item()))
        if (
            metadata["model"] != model_name
            or metadata["timesteps"] != timesteps
            or metadata["distance"] != "rsatoolbox.euclidean"
            or not metadata["biological_unrolling"]
            or tuple(metadata["stimulus_order"]) != stim_order
        ):
            raise ValueError(
                f"{cache_path}: model RDM cache metadata does not match this fit"
            )
        n_pairs = len(stim_order) * (len(stim_order) - 1) // 2
        rdms = {}
        for layer in metadata["layers"]:
            # Keep activation/RDM precision through temporal interpolation.
            values = np.asarray(cached[layer])
            if (
                values.ndim != 2
                or values.shape[0] < 2
                or values.shape[1] != n_pairs
                or values.dtype.kind not in "fiu"
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"{cache_path}: invalid RDM movie for {layer}")
            rdms[layer] = RDMs(values)
    if not rdms:
        raise ValueError(f"{cache_path}: no model RDM layers")
    return rdms


def _initialize_rsa_worker(
    neural_data, start_range, duration_range, compare_method, stim_order, status=None
):
    """Transfer neural arrays once per process, rather than once per fit job."""
    global _RSA_WORKER_CONTEXT, _RSA_WORKER_STATUS, _RSA_COMPARISONS
    threadpool_limits(limits=1)
    _load_fit_model.cache_clear()
    _RSA_COMPARISONS = {}
    _RSA_WORKER_CONTEXT = (
        neural_data,
        start_range,
        duration_range,
        compare_method,
        tuple(stim_order),
    )
    _RSA_WORKER_STATUS = status
    if status is not None:
        status.put((None, f"worker {os.getpid()} ready", 0.0))


def _score_cached_pair(job):
    ordinal, model_index, monkey, layer_pair, model_row, cache_path = job
    neural, starts, durations, method, stim_order = _RSA_WORKER_CONTEXT
    model_name = model_row.network + str(model_row.kernel_size)
    label = f"{model_name} {monkey} {'/'.join(layer_pair)}"
    last_report = 0.0

    def report(done, total):
        nonlocal last_report
        now = monotonic()
        if _RSA_WORKER_STATUS is not None and (now - last_report >= 5 or done == total):
            _RSA_WORKER_STATUS.put(
                (ordinal, f"{label}: grid {done}/{total}", done / total)
            )
            last_report = now

    try:
        if _RSA_WORKER_STATUS is not None:
            _RSA_WORKER_STATUS.put((ordinal, f"{label}: loading model RDMs", 0.0))
        model_rdms = _load_fit_model(
            str(cache_path), model_name, model_row.timestep, stim_order
        )
        if monkey not in _RSA_COMPARISONS:
            _RSA_COMPARISONS[monkey] = _prepare_movie_comparison(
                neural[monkey].values, method
            )
        if _RSA_WORKER_STATUS is not None:
            _RSA_WORKER_STATUS.put((ordinal, f"{label}: fitting", 0.0))
        parameters, scores = _score_model_grid(
            {layer: model_rdms[layer] for layer in layer_pair},
            neural[monkey].time.values,
            starts,
            durations,
            _RSA_COMPARISONS[monkey],
            report if _RSA_WORKER_STATUS is not None else None,
        )
    except Exception as exc:
        raise RuntimeError(f"RSA grid failed for {label}: {exc}") from exc
    return ordinal, model_index, monkey, parameters, scores


@contextmanager
def _rsa_worker_environment():
    """Limit native threads before spawned workers import numerical libraries."""
    names = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    previous = {name: os.environ.get(name) for name in names}
    try:
        os.environ.update(dict.fromkeys(names, "1"))
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def fit_model_sessions(
    model_entries,
    neural_data,
    start_range,
    duration_range,
    compare_method,
    stim_order,
    n_jobs=1,
):
    """Score independent layer-pair grids, then reuse scores for held-out fits.

    model_entries contains (model_row, cache_path) pairs. Model RDMs have been
    extracted once on the selected device and saved before workers start.
    Scheduling interleaves models; results retain model/monkey/session order.
    """
    if n_jobs < 1:
        raise ValueError("--n-jobs must be positive")
    jobs_by_model = []
    ordinal = 0
    for model_index, (row, cache_path) in enumerate(model_entries):
        jobs = []
        with np.load(cache_path, allow_pickle=False) as cached:
            metadata = json.loads(str(cached["metadata_json"].item()))
        layer_pairs = get_valid_layer_pairs(metadata["layers"])
        for monkey, neural in neural_data.items():
            assert np.array_equal(neural.roi.values, np.array(["V4", "TEO"]))
            for layer_pair in layer_pairs:
                jobs.append((ordinal, model_index, monkey, layer_pair, row, cache_path))
                ordinal += 1
        jobs_by_model.append(jobs)
    if not ordinal:
        raise ValueError(
            "RSA requires at least one model, session, and valid layer pair"
        )
    # Layer-pair grids are independent; all sessions are scored together within
    # each grid. Interleave models even if their layer counts differ.
    jobs = [
        job for group in zip_longest(*jobs_by_model) for job in group if job is not None
    ]
    workers = min(n_jobs, len(jobs))
    print(
        f"Scoring {len(model_entries)} models, {len(jobs)} layer-pair grids across "
        f"{', '.join(neural_data)} with {workers} CPU process(es) total; "
        f"comparator={compare_method}",
        flush=True,
    )
    context = (neural_data, start_range, duration_range, compare_method, stim_order)
    if workers == 1:
        # Keep serial execution available without leaking limits or data into
        # later invocations in the same interpreter.
        global _RSA_WORKER_CONTEXT, _RSA_WORKER_STATUS
        try:
            with threadpool_limits(limits=1):
                _initialize_rsa_worker(*context)
                results = [_score_cached_pair(job) for job in sorted(jobs)]
        finally:
            _RSA_WORKER_CONTEXT = None
            _RSA_WORKER_STATUS = None
            _RSA_COMPARISONS.clear()
            _load_fit_model.cache_clear()
    else:
        # Spawn, never fork CUDA state. Workers load CPU-only RDM caches;
        # neither PyTorch models nor neural arrays are sent with each job.
        process_context = mp.get_context("spawn")
        status = process_context.Queue()
        try:
            with _rsa_worker_environment(), process_context.Pool(
                processes=workers,
                initializer=_initialize_rsa_worker,
                initargs=(*context, status),
            ) as pool, tqdm(total=len(jobs), desc="Completed layer-pair grids") as bar:
                pending = pool.imap_unordered(_score_cached_pair, jobs, chunksize=1)
                results, grid_progress = [], {}
                ready, last_refresh = 0, 0.0
                latest = "waiting for workers"
                while True:
                    try:
                        item = pending.next(timeout=1)
                    except mp.TimeoutError:
                        pass
                    except StopIteration:
                        bar.set_postfix_str("all grids complete", refresh=False)
                        break
                    else:
                        results.append(item)
                        grid_progress[item[0]] = 1.0
                        bar.update(1)
                    while True:
                        try:
                            ordinal, latest, fraction = status.get_nowait()
                        except Empty:
                            break
                        if ordinal is None:
                            ready += 1
                        else:
                            grid_progress[ordinal] = max(
                                grid_progress.get(ordinal, 0.0), fraction
                            )
                    now = monotonic()
                    if now - last_refresh >= 5:
                        bar.set_postfix_str(
                            f"workers ready={ready}/{workers}, "
                            f"grid={sum(grid_progress.values()) / len(jobs):.2%} | {latest}",
                            refresh=False,
                        )
                        bar.refresh()
                        last_refresh = now
        finally:
            status.close()
            status.join_thread()
    results.sort(key=lambda item: item[0])
    scored = {}
    for _, model_index, monkey, parameters, scores in results:
        parameter_parts, score_parts = scored.setdefault(
            (model_index, monkey), ([], [])
        )
        parameter_parts.append(parameters)
        score_parts.append(scores)
    print("Selecting held-out fits from cached session scores", flush=True)
    session_results = []
    for model_index, (row, _) in enumerate(model_entries):
        for monkey, neural in neural_data.items():
            parameter_parts, score_parts = scored.pop((model_index, monkey))
            grid = (
                pd.concat(parameter_parts, ignore_index=True),
                np.concatenate(score_parts),
            )
            for session in neural.session.values:
                session_results.append(
                    fit_session(
                        monkey,
                        session,
                        None,
                        neural,
                        start_range,
                        duration_range,
                        row,
                        model_index == 0,
                        compare_method,
                        scored_grid=grid,
                    )
                )
    return session_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fit BU model RDM dynamics with leave-one-session-out cross-validation"
    )
    parser.add_argument(
        "--monkey", nargs="+", choices=["M1", "M2"], default=["M1", "M2"]
    )
    parser.add_argument("--rdm-dir", type=Path, default=ROOT / "output/rdms")
    parser.add_argument("--models-root", type=Path, default=ROOT / "model_checkpoints")
    parser.add_argument("--stimulus-dir", type=Path, default=ROOT / "neural_data/stimuli")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/dnn")
    parser.add_argument(
        "--models",
        nargs="+",
        help="Checkpoint variants to fit; default: all available recurrent variants",
    )
    parser.add_argument("--session-dates", nargs="+", metavar="DDMMYYYY")
    parser.add_argument(
        "--compare-method",
        choices=RDM_COMPARISONS,
        default="corr",
        help="RDM comparator: corr (Pearson) or cosine",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Total CPU fitting processes shared across all models, monkeys, and held-out sessions",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device for model activations only; grid search always uses CPUs",
    )
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--t-min", type=int, default=0)
    parser.add_argument("--t-max", type=int, default=450)
    args = parser.parse_args()
    if args.n_jobs < 1:
        parser.error("--n-jobs must be positive")
    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    distance = RDM_METHOD
    smoothing_method = "gaussian_25"
    rois = ["V4", "TEO"]
    start_range = np.arange(0, 201, 10)
    duration_range = np.arange(10, 101, 10)
    variants = args.models or sorted(
        {
            p.name.split("_epoch=")[0]
            for p in args.models_root.glob("*_epoch=*-val_top5_both=*.ckpt")
        }
    )
    if len(variants) != len(set(variants)):
        parser.error("Specify each model only once")
    model_rows = []
    for variant in variants:
        if variant.rstrip("0123456789") not in NETWORK_TYPES:
            print(f"Skipping unsupported model: {variant}")
            continue
        checkpoint, _, _ = unique_checkpoint(args.models_root, variant)
        info = inspect_checkpoint(checkpoint, variant)
        kernel = int(re.search(r"(\d+)$", variant)[1])
        model_rows.append(
            dict(
                network=variant[: -len(str(kernel))],
                kernel_size=kernel,
                timestep=info["checkpoint_timesteps"],
                path=checkpoint,
            )
        )
    if not model_rows:
        parser.error(f"No recurrent model checkpoints in {args.models_root}")
    model_df = pd.DataFrame(model_rows)
    print(model_df)

    stim_tensor, stims = load_stimuli(args.stimulus_dir, device)

    neural_data, test_performance, noise_ceilings, search_records = {}, {}, {}, {}
    stim_order = None
    for monkey in args.monkey:
        neural_rdm_dir = args.rdm_dir / monkey
        loaded = get_neural_rdms(
            rois,
            neural_rdm_dir,
            time_range=(args.t_min, args.t_max),
            interval=args.interval,
            session_dates=args.session_dates,
        )
        neural_rdms, monkey_stim_order = loaded
        sessions = neural_rdms.session.values
        if len(sessions) < 2:
            raise ValueError(
                f"{monkey}: leave-one-session-out fitting requires at least two sessions"
            )
        if set(stims) != set(monkey_stim_order):
            raise ValueError(
                f"{monkey}: stimulus BMPs and neural RDM condition sets differ"
            )
        if stim_order is None:
            stim_order = monkey_stim_order
        elif monkey_stim_order != stim_order:
            raise ValueError(
                f"{monkey}: neural RDM stimulus order differs between monkeys"
            )
        print(
            f"{monkey}: {len(sessions)} sessions, {len(neural_rdms.time)} time samples"
        )
        neural_data[monkey] = neural_rdms
        test_performance[monkey] = []
        noise_ceilings[monkey] = []
        search_records[monkey] = []

    model_entries = []
    for i, row in tqdm(
        model_df.iterrows(), total=len(model_df), desc="Model RDM extraction"
    ):
        model = load_checkpoint_model(row.path, device=device)
        # Extract each model's RDMs once for the shared stimulus set.
        model_rdms = get_model_rdms(
            model,
            stim_tensor,
            stims,
            stim_order,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        cache_dir = args.output_dir / "model_rdm_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        metadata = {
            "model": row.network + str(row.kernel_size),
            "distance": "rsatoolbox.euclidean",
            "biological_unrolling": True,
            "timesteps": row.timestep,
            "stimulus_order": stim_order,
            "layers": list(model_rdms),
            "checkpoint": str(row.path),
        }
        np.savez_compressed(
            cache_dir / (metadata["model"] + ".npz"),
            metadata_json=np.array(json.dumps(metadata)),
            **{layer: rdm.dissimilarities for layer, rdm in model_rdms.items()},
        )
        model_entries.append((row, cache_dir / (metadata["model"] + ".npz")))
        del model_rdms

    session_results = fit_model_sessions(
        model_entries,
        neural_data,
        start_range,
        duration_range,
        args.compare_method,
        stim_order,
        n_jobs=args.n_jobs,
    )
    # Order results by model, monkey, and session independently of worker completion.
    for monkey, session_record, session_test, noise_ceiling in session_results:
        search_records[monkey].append(session_record)
        test_performance[monkey].append(session_test)
        if noise_ceiling is not None:
            noise_ceilings[monkey].append(noise_ceiling)

    for monkey in neural_data:
        output_dir = args.output_dir / monkey
        output_dir.mkdir(parents=True, exist_ok=True)
        file_str = f"_compare-{args.compare_method}_rdm_flattened"
        test_performance_df = pd.DataFrame(test_performance[monkey])
        test_performance_df.to_csv(
            output_dir
            / f"bu_model_neural_test_corr_{smoothing_method}_{distance}{file_str}.csv",
            index=False,
        )
        search_record = pd.concat(search_records[monkey])
        search_record.to_csv(
            output_dir
            / f"bu_temporal_model_grid_search_record_{smoothing_method}_{distance}{file_str}.csv",
            index=False,
        )
        noise_ceiling_df = pd.concat(noise_ceilings[monkey])
        noise_ceiling_df.to_csv(
            output_dir
            / f"bu_neural_rdm_noise_ceiling_{smoothing_method}_{distance}{file_str}.csv",
            index=False,
        )
