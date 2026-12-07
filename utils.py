"""General array and statistical helpers."""

from pathlib import Path

import numpy as np
import xarray as xr
from scipy import stats

# Font files are not distributed with the code. A local copy of
# HelveticaNeue.ttc in the repository root, or the macOS system copy, is used
# when present; otherwise the first installed font family below is used.
FONT_FILES = (
    Path(__file__).resolve().parent / "HelveticaNeue.ttc",
    Path("/System/Library/Fonts/HelveticaNeue.ttc"),
)
FONT_FAMILIES = ("Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans")


def plot_font_name(font_path=None):
    """Register the preferred plot font and return its family name."""
    import matplotlib.font_manager as fm

    paths = [Path(font_path)] if font_path is not None else FONT_FILES
    for path in paths:
        if font_path is not None or path.is_file():
            fm.fontManager.addfont(str(path))
            return fm.FontProperties(fname=str(path)).get_name()
    installed = {font.name for font in fm.fontManager.ttflist}
    return next((name for name in FONT_FAMILIES if name in installed), "DejaVu Sans")


def set_plot_font():
    import matplotlib.pyplot as plt

    name = plot_font_name()
    print("Plot font:", name)
    plt.rcParams["font.family"] = name
    plt.rcParams["mathtext.fontset"] = "custom"
    plt.rcParams["mathtext.cal"] = name
    plt.rcParams["mathtext.rm"] = name
    plt.rcParams["mathtext.it"] = name + ":italic"
    plt.rcParams["mathtext.bf"] = name + ":bold"
    plt.rcParams["pdf.fonttype"] = 42


def generate_xr(coords, fill_val=np.nan):
    dims = list(coords.keys())
    data_shape = [len(value) for key, value in coords.items()]
    data = np.empty(data_shape)
    data[...] = fill_val
    xarray = xr.DataArray(data, dims=dims, coords=coords)

    return xarray


def average_by(spike_train, old_dim="trials", new_dim="stims"):
    """Average spike trains by coordinate values and name the grouped dimension."""
    unique_values = np.unique(spike_train[old_dim])
    # preserve the order of the dims
    dims = list(spike_train.dims)
    pos = np.where(np.array(spike_train.dims) == old_dim)[0][0]
    dims.remove(old_dim)
    dims.insert(pos, new_dim)

    coords = {}
    for dim in dims:
        if dim != new_dim:
            coords[dim] = spike_train[dim].values
        else:
            coords[dim] = unique_values
    average = generate_xr(coords, fill_val=np.nan)

    for unique_value in unique_values:
        if old_dim not in spike_train.loc[unique_value].dims:
            average.loc[unique_value] = spike_train.loc[unique_value]
        else:
            average.loc[unique_value] = spike_train.loc[unique_value].mean(dim=old_dim)
    return average


def pd2xr(df, multiindex1="t", multiindex2="session_date"):
    mat = df.unstack(multiindex2)
    da = xr.DataArray(
        mat.to_numpy(),
        coords={multiindex1: mat.index.to_numpy(), multiindex2: mat.columns.to_numpy()},
        dims=(multiindex1, multiindex2),
        name=df.name,
    )
    return da


def get_significant_mask(
    accuracy,
    baseline,
    p_threshold=0.05,
    df=None,
    one_sided=True,
    return_clusters=False,
    *,
    times=None,
):
    """
    Computes a cluster-based permutation test over post-stimulus samples only.
    accuracy: xarray DataArray of shape (session, time_1, time_2) or (session, time_1)
    baseline: xarray DataArray of shape (time_1, time_2) or (time_1,) or scalar
    times: required time coordinates for a NumPy (session, time) input; xarray
        inputs use their temporal coordinates (both axes for GAT matrices)
    return_clusters: also return clusters and corrected p-values. Masks and
        cluster indices are mapped back to the full input grid; pre-stimulus
        samples are always non-significant.
    """
    # Decoding and stimulus metadata do not need the plotting dependency.
    from mne.stats import permutation_cluster_1samp_test

    # subtract baseline
    if accuracy.ndim == 3:
        assert accuracy.dims == ("session", "time_1", "time_2")
        if isinstance(baseline, xr.DataArray) and baseline.ndim == 2:
            assert baseline.dims == ("time_1", "time_2")

    X = accuracy - baseline

    if isinstance(X, xr.DataArray):
        time_axes = [X[dim].values for dim in X.dims[1:]]
        X = X.values
    else:
        if times is None or X.ndim != 2:
            raise ValueError("NumPy input requires (session, time) data and times")
        time_axes = [np.asarray(times)]

    full_shape = X.shape[1:]
    post_indices = []
    for axis_times, size in zip(time_axes, full_shape):
        if axis_times.shape != (size,):
            raise ValueError("Time coordinates must match each temporal axis")
        indices = np.flatnonzero(axis_times >= 0)
        if not indices.size:
            raise ValueError("Cluster tests require post-stimulus samples (t >= 0)")
        post_indices.append(indices)
    post_grid = np.ix_(*post_indices)
    # Slice before permutation so the null covers only the post-stimulus grid.
    X = X[(slice(None), *post_grid)]

    n_sessions = X.shape[0]
    if df is None:
        df = n_sessions - 1
    if not one_sided:  # Two-tailed
        t_threshold = stats.t.ppf(1 - p_threshold / 2, df)
    else:  # One-tailed
        t_threshold = stats.t.ppf(1 - p_threshold, df)

    T_obs, clusters, cluster_p_values, H0 = permutation_cluster_1samp_test(
        X,
        threshold=t_threshold,
        n_permutations=1000,
        tail=1 if one_sided else 0,  # one-tailed (acc > empirical chance) or two-tailed
        out_type="mask",
        verbose=False,
        seed=42,
    )

    # combine significant clusters into a single mask
    significant_mask = np.zeros(full_shape, dtype=bool)
    full_clusters = []
    for cluster, p_value in zip(clusters, cluster_p_values):
        post_cluster = np.zeros(X.shape[1:], dtype=bool)
        post_cluster[cluster] = True
        full_cluster = np.zeros(full_shape, dtype=bool)
        full_cluster[post_grid] = post_cluster
        # Keep MNE's 1D tuple indexing convention used by cluster-table exports.
        full_clusters.append(
            (np.flatnonzero(full_cluster),) if X.ndim == 2 else full_cluster
        )
        if p_value < 0.05:
            significant_mask |= full_cluster
    if return_clusters:
        return significant_mask, full_clusters, cluster_p_values
    return significant_mask


def timestep_weights(T, mask_T=0, mode="big_weight_on_last_T", alpha=0.5):
    """
    Generates loss weights for T timesteps, masking out the first mask_T steps.

    Args:
        T (int): Total number of timesteps.
        mask_T (int): Number of initial timesteps to ignore (weight=0).
                      Corresponds to biological unrolling depth (num_layers).
        mode (str): Weighting strategy.
        alpha (float): Decay parameter for 'exp' mode.

    Returns:
        torch.Tensor: Normalized weights of shape (T,), summing to 1.0.
    """
    import torch

    if T <= mask_T:
        # Safety check: if mask covers the whole sequence, return zeros or handle error
        raise ValueError(
            f"Total timesteps T ({T}) must be greater than mask_T ({mask_T})"
        )

    valid_T = T - mask_T
    w = torch.zeros(T)

    # 1. Average: Distributed equally among valid steps
    if mode == "average":
        w[mask_T:] = 1.0

    # 2. Linear: Ramp from low to high over the valid range
    elif mode == "linear":
        # linspace from 1/valid_T to 1.0
        w[mask_T:] = torch.linspace(1.0 / valid_T, 1.0, valid_T)

    # 3. Big Weight: Last step gets 0.6, rest of valid steps share 0.4
    elif mode == "big_weight_on_last_T":
        if valid_T == 1:
            w[-1] = 1.0
        else:
            weight_on_last = 0.6
            remaining_weight = 1.0 - weight_on_last
            average_rest = remaining_weight / (valid_T - 1)

            w[mask_T:-1] = average_rest
            w[-1] = weight_on_last

    # 4. Exp: Exponential decay from the last step backwards
    elif mode == "exp":
        # We compute exp relative to the end (T-1)
        # This preserves the slope/decay rate regardless of the mask start point
        t = torch.arange(T)
        weights = torch.exp(alpha * (t - (T - 1)))
        w = weights
        # Explicitly zero out the masked region
        w[:mask_T] = 0.0

    # Normalize so that the sum of weights is 1.0
    return w / w.sum()
