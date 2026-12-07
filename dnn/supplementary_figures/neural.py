"""Load neural RDMs and reconstruct predictions with fitted temporal mappings."""

import json
import numpy as np
from scipy.interpolate import interp1d


def load_neural(rsa_dir, session, roi):
    """Read only the selected held-out session/ROI for the illustrative RDM panel."""
    from dnn.model_rsa_bu import find_neural_rdms, load_neural_rdm

    paths_by_session = find_neural_rdms(rsa_dir, roi)
    if session not in paths_by_session:
        raise FileNotFoundError(f"{rsa_dir}: no {roi} RDM for {session}")
    times = np.arange(0, 451, 10)
    rdm = load_neural_rdm(paths_by_session[session])
    stims = list(map(str, rdm.pattern_descriptors["stims"]))
    assert (
        len(stims) == 64 and len(set(stims)) == 64
    ), "Expected 64 unique non-partial stimuli"
    assert np.array_equal(
        np.asarray(rdm.rdm_descriptors["time"], float), times
    ), "Neural times must span 0:10:450 ms in order"
    values = np.asarray(rdm.dissimilarities, float)
    assert values.shape == (46, 2016), "Invalid/incomplete neural RDM vectors"
    return values, times, stims


def mapped_rdm(vectors, start, duration, times):
    assert (
        len(vectors) >= 2
    ), "Linear temporal interpolation requires at least two model samples"
    predicted_time = float(start) + np.arange(len(vectors)) * float(duration)
    values = interp1d(
        predicted_time,
        vectors,
        axis=0,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
    )(times)
    values[np.asarray(times) < start] = 0
    return values


def load_model_cache(path, stims, model):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"].item()))
        assert (
            meta["model"] == model and meta["biological_unrolling"]
        ), "Wrong model RDM cache"
        assert meta["distance"] == "rsatoolbox.euclidean", "Wrong model RDM distance"
        assert (
            meta["stimulus_order"] == stims
        ), "Model and neural stimulus orders differ"
        arrays = {layer: np.asarray(data[layer], float) for layer in meta["layers"]}
    return arrays, meta


def trajectory_support(vectors, start, duration, times):
    """Label sampled, interpolated, extrapolated, and pre-onset display times."""
    times = np.asarray(times, float)
    knots = float(start) + np.arange(len(vectors)) * float(duration)
    before = times < knots[0]
    after = times > knots[-1]
    sampled = (
        np.isclose(times[:, None], knots[None, :], rtol=0, atol=1e-9).any(axis=1)
        & ~before
        & ~after
    )
    states = np.full(times.shape, "interpolated", dtype=object)
    states[sampled] = "sampled"
    states[before] = "pre_onset"
    states[after] = "extrapolated"
    return states


def global_zscore(values, indices):
    """One affine transform using all distances at eligible displayed timepoints."""
    values = np.asarray(values, float)
    reference = values[indices]
    mean = float(reference.mean())
    sd = float(reference.std())
    assert (
        np.isfinite(mean) and np.isfinite(sd) and sd > 0
    ), "Global z-scoring requires finite, nonconstant displayed distances"
    return (values - mean) / sd, {
        "mean": mean,
        "std": sd,
        "zero_distance_zscore": -mean / sd,
    }
