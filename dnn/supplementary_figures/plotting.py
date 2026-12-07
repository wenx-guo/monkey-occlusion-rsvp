"""Plotting only: receives tidy data, does not load checkpoints or recompute fits."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.spatial.distance import squareform
from dnn.model_rsa_bu import layer_block
from dnn.supplementary_figures.common import (
    ORDER,
    FIGURE_WIDTH,
    COLORS,
    LAYER_ORDER,
    family,
    style,
    metric_label,
    model_label,
    readout_metrics,
)


def accuracy_comparison(synthetic, experimental):
    """Synthetic test recognition and the 56 experimental occluded pairs."""
    frames = []
    for name, data in [
        ("synthetic test set", synthetic),
        ("experimental stimuli (occlusion stimuli)", experimental),
    ]:
        if data is not None and not data.empty:
            frames.append(readout_metrics(data).assign(dataset=name))
    assert frames, "No saved recognition metrics available"
    data = pd.concat(frames, ignore_index=True)
    end = max(8, int(data.timestep.max())) if not data.empty else 8
    fig, axes = plt.subplots(
        2, 2, figsize=(FIGURE_WIDTH, 5.3), sharex=True, sharey=False
    )
    handles = {}
    for col, dataset in enumerate(
        ["synthetic test set", "experimental stimuli (occlusion stimuli)"]
    ):
        subset = data[data.dataset.eq(dataset)]
        for row, k in enumerate([2, 5]):
            finite = subset[f"top{k}_both"].to_numpy(float)
            finite = finite[np.isfinite(finite)]
            bounds = (0, 1)
            if finite.size:
                low, high = float(finite.min()), float(finite.max())
                padding = 0.05 * (high - low) if high > low else 0.01
                bounds = (max(0, low - padding), min(1, high + padding))
            ax = axes[row, col]
            for model in ORDER:
                d = subset[subset.model.eq(model)].sort_values("timestep")
                values = d[f"top{k}_both"].dropna()
                if values.empty:
                    continue
                (line,) = ax.plot(
                    d.timestep,
                    d[f"top{k}_both"],
                    **dict(style(model), linewidth=1.15),
                )
                handles.setdefault(model, line)
            ax.set(xlim=(7, end), ylim=bounds)
            ax.set_xticks(np.unique(np.linspace(7, end, min(6, end - 6), dtype=int)))
            if subset.empty:
                ax.text(
                    0.5,
                    0.5,
                    "predictions unavailable",
                    ha="center",
                    transform=ax.transAxes,
                )
            if row == 0:
                ax.set_title(dataset, fontsize=9)
            ax.set_ylabel(f"top-{k} both-object accuracy")
            if row == 1:
                ax.set_xlabel("model timestep (biological unrolling)")
    fig.legend(
        [handles[m] for m in ORDER if m in handles],
        [model_label(m) for m in ORDER if m in handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=6,
        frameon=False,
        handlelength=2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig, data


def accuracy_plot(data, column, models):
    data = readout_metrics(data)
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 2.6), layout="constrained")
    for model in models:
        d = data[data.model.eq(model)].sort_values("timestep")
        if d.empty or column not in d or d[column].isna().all():
            continue
        ax.plot(d.timestep, d[column], label=model_label(model), **style(model))
    high = float(data[column].max())
    ax.set(
        xlabel="model timestep (biological unrolling)",
        ylabel=metric_label(column),
        ylim=(0, min(1, high + 0.04)),
    )
    ticks = sorted(data.timestep.unique())
    if ticks:
        ax.set_xlim(7, max(8, ticks[-1]))
    ax.set_xticks(ticks[:: max(1, len(ticks) // 8)])
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", handlelength=2)
    return fig


def paired_plot(data, column, ylabel, categorical=False):
    models = [m for m in ORDER if m in set(data.model)]
    sessions = sorted(data.session.unique())
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 2.8), layout="constrained")
    for session in sessions:
        row = data[data.session.eq(session)].set_index("model").reindex(models)
        y = (
            row[column].map(LAYER_ORDER.index).to_numpy()
            if categorical
            else row[column].to_numpy(float)
        )
        ax.plot(np.arange(len(models)), y, color=".78", linewidth=0.6, zorder=1)
    for i, model in enumerate(models):
        d = data[data.model.eq(model)].sort_values("session")
        y = (
            d[column].map(LAYER_ORDER.index).to_numpy()
            if categorical
            else d[column].to_numpy(float)
        )
        # Stable offsets expose individual repeated measures, no random jitter.
        offsets = np.linspace(-0.12, 0.12, len(y)) if len(y) > 1 else [0]
        ax.scatter(
            i + np.asarray(offsets), y, s=12, color=COLORS[family(model)], zorder=3
        )
        if not categorical:
            ax.plot(
                [i - 0.17, i + 0.17], [np.mean(y)] * 2, color="black", lw=1.5, zorder=4
            )
    ax.set_xticks(
        range(len(models)), [model_label(m) for m in models], rotation=45, ha="right"
    )
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylabel(ylabel)
    if categorical:
        present = sorted({LAYER_ORDER.index(x) for x in data[column]})
        ax.set_yticks(present, [LAYER_ORDER[i] for i in present])
    elif "corr" in column:
        ax.set_ylim(
            min(0, float(data[column].min()) - 0.04),
            max(0, float(data[column].max()) + 0.04),
        )
    ax.text(
        1,
        1.02,
        f"n = {len(sessions)} sessions",
        ha="right",
        transform=ax.transAxes,
        fontsize=7,
    )
    return fig


def layer_landscape(
    data,
    selected,
    ax=None,
    color_limits=(-1, 1),
    colorbar=True,
    score_label="Pearson r",
):
    landscape = (
        data.groupby(["v4_layer", "teo_layer"], sort=False)
        .joint_train_corr.max()
        .reset_index()
    )
    v4 = [l for l in LAYER_ORDER if l in set(landscape.v4_layer)]
    te = [l for l in LAYER_ORDER if l in set(landscape.teo_layer)]
    matrix = landscape.pivot(
        index="v4_layer", columns="teo_layer", values="joint_train_corr"
    ).reindex(index=v4, columns=te)
    if ax is None:
        fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 3.5), layout="constrained")
    else:
        fig = ax.figure
    im = ax.imshow(
        np.ma.masked_invalid(matrix.to_numpy()),
        origin="lower",
        aspect="equal",
        vmin=color_limits[0],
        vmax=color_limits[1],
        cmap="viridis",
        interpolation="none",
    )
    ax.set_xticks(range(len(te)), te, rotation=90, fontsize=6)
    ax.set_yticks(range(len(v4)), v4, fontsize=6)
    ax.set(xlabel="TEO-assigned layer", ylabel="V4-assigned layer")
    ax.plot(
        te.index(selected.teo_layer),
        v4.index(selected.v4_layer),
        marker="*",
        color="white",
        markeredgecolor="black",
        markersize=8,
    )
    if colorbar:
        fig.colorbar(im, ax=ax, shrink=0.7, label=f"joint training {score_label}")
    return fig, landscape


def temporal_landscape(
    data,
    selected,
    ax=None,
    color_limits=(-1, 1),
    colorbar=True,
    score_label="Pearson r",
):
    d = data[
        data.v4_layer.eq(selected.v4_layer) & data.teo_layer.eq(selected.teo_layer)
    ].copy()
    assert not d.duplicated(
        ["v4_start_time", "duration"]
    ).any(), "Duplicate temporal candidates"
    starts = sorted(d.v4_start_time.unique())
    durations = sorted(d.duration.unique())
    matrix = d.pivot(
        index="v4_start_time", columns="duration", values="joint_train_corr"
    ).reindex(index=starts, columns=durations)
    if ax is None:
        fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 3.0), layout="constrained")
    else:
        fig = ax.figure
    im = ax.imshow(
        np.ma.masked_invalid(matrix.to_numpy()),
        origin="lower",
        aspect="auto",
        vmin=color_limits[0],
        vmax=color_limits[1],
        cmap="viridis",
        interpolation="none",
    )
    ax.set_xticks(range(len(durations)), durations, rotation=90)
    ax.set_yticks(range(0, len(starts), 2), starts[::2])
    ax.set(xlabel="timestep duration (ms)", ylabel="V4 onset (ms)")
    ax.plot(
        durations.index(selected.duration),
        starts.index(selected.v4_start_time),
        marker="*",
        color="white",
        markeredgecolor="black",
        markersize=9,
    )
    if colorbar:
        fig.colorbar(im, ax=ax, shrink=0.7, label=f"joint training {score_label}")
    return fig, d


def teo_temporal_landscape(data, selected, ax, color_limits):
    """Express the fitted BL5 parameter grid in TEO-onset coordinates."""
    d = data.copy()
    layer_diff = layer_block(selected.teo_layer) - layer_block(selected.v4_layer)
    d["teo_start_time"] = d.v4_start_time + layer_diff * d.duration
    starts = np.sort(d.v4_start_time.unique())
    durations = np.sort(d.duration.unique())
    matrix = d.pivot(
        index="v4_start_time", columns="duration", values="joint_train_corr"
    ).reindex(index=starts, columns=durations)

    def edges(values):
        if len(values) == 1:
            return np.array([values[0] - 0.5, values[0] + 0.5])
        return np.r_[
            values[0] - (values[1] - values[0]) / 2,
            (values[:-1] + values[1:]) / 2,
            values[-1] + (values[-1] - values[-2]) / 2,
        ]

    # Keep cell boundaries within the evaluated parameter ranges. Otherwise
    # half-grid padding can imply negative V4 onsets or untested durations
    # after the shear. Interior cell boundaries remain at grid midpoints.
    duration_edges = np.clip(edges(durations), durations.min(), durations.max())
    start_edges = np.clip(edges(starts), starts.min(), starts.max())
    x, y = np.meshgrid(duration_edges, start_edges)
    # Sheared cells map the fitted V4-onset grid into TEO-onset coordinates.
    ax.pcolormesh(
        x,
        y + layer_diff * x,
        np.ma.masked_invalid(matrix.to_numpy(float)),
        shading="flat",
        cmap="viridis",
        vmin=color_limits[0],
        vmax=color_limits[1],
    )
    ax.plot(
        selected.duration,
        selected.teo_start_time,
        marker="*",
        color="white",
        markeredgecolor="black",
        markersize=9,
    )
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set(xlabel="timestep duration (ms)", ylabel="inferred TEO onset (ms)")
    ax.set_title(model_label("BL5") + ": TEO temporal parameters", fontsize=9)
    return d


def fitting_overview(layers, temporal, selected, label, fold, score_label="Pearson r"):
    fig, axes = plt.subplots(2, 3, figsize=(FIGURE_WIDTH, 6.5), layout="constrained")
    axes = axes.ravel()
    scores = pd.concat(
        [
            layers.joint_train_corr,
            temporal.get("joint_train_corr", pd.Series(dtype=float)),
        ]
    )
    limits = (float(scores.min()), float(scores.max()))
    if limits[0] == limits[1]:
        limits = (limits[0] - 0.01, limits[1] + 0.01)
    frames = []
    for ax, model in zip(axes[:4], ["BL5", "BT5", "BLT5", "BR5"]):
        data = layers[layers.model.eq(model)]
        fit = selected[selected.model.eq(model)]
        if data.empty or fit.empty:
            ax.set_axis_off()
            continue
        _, landscape = layer_landscape(
            data,
            fit.iloc[0],
            ax=ax,
            color_limits=limits,
            colorbar=False,
            score_label=score_label,
        )
        ax.set_title(model_label(model), fontsize=9)
        frames.append(landscape.assign(model=model, panel="layer_pair"))
    fit = selected[selected.model.eq("BL5")]
    if not temporal.empty and not fit.empty:
        _, data = temporal_landscape(
            temporal,
            fit.iloc[0],
            ax=axes[4],
            color_limits=limits,
            colorbar=False,
            score_label=score_label,
        )
        axes[4].set_title(model_label("BL5") + ": V4 temporal parameters", fontsize=9)
        frames.append(data.assign(panel="temporal"))
        teo_data = teo_temporal_landscape(data, fit.iloc[0], axes[5], limits)
        frames.append(teo_data.assign(panel="temporal_teo"))
    else:
        axes[4].set_axis_off()
        axes[5].set_axis_off()
    image = plt.cm.ScalarMappable(norm=plt.Normalize(*limits), cmap="viridis")
    fig.colorbar(
        image, ax=list(axes), shrink=0.7, label=f"joint training {score_label}"
    )
    return fig, pd.concat(frames, ignore_index=True).assign(session=fold)


def rdm_snapshots(
    vectors,
    times,
    stims,
    label,
    norm,
    cmap,
    distance_label,
    zero_distance_value=0,
    sampling_states=None,
    grouping=None,
    axes=None,
    label_column=None,
    show_times=True,
    flat_pre_onset=False,
):
    from dnn.supplementary_figures.stimuli import SHORT_LABELS

    values = np.asarray(vectors, float)
    standalone = axes is None
    if standalone:
        fig, axes = plt.subplots(
            1,
            len(times),
            figsize=(FIGURE_WIDTH, 2.7 if grouping is not None else 2.1),
            squeeze=False,
            layout="constrained",
        )
    else:
        axes = np.asarray(axes).reshape(1, -1)
        fig = axes[0, 0].figure
    rows = []
    im = None
    states = sampling_states if sampling_states is not None else ["neural"] * len(times)
    for column, (ax, t, vector, state) in enumerate(
        zip(axes[0], times, values, states)
    ):
        before = state == "pre_onset"
        flat = flat_pre_onset and before
        if flat:
            assert np.all(
                vector == 0
            ), "Pre-onset display must be a flat zero no-geometry placeholder"
        ii, jj = np.triu_indices(64, 1)
        rows.append(
            pd.DataFrame(
                {
                    "time_ms": t,
                    "stimulus_i": [stims[i] for i in ii],
                    "stimulus_j": [stims[j] for j in jj],
                    "distance": vector,
                    "model_sampling_state": state,
                    "geometry_displayed": not flat,
                    "flat_pre_onset": flat,
                }
            )
        )
        matrix = squareform(vector)
        # Pre-onset is a display-only placeholder; other diagonals use the affine value.
        np.fill_diagonal(matrix, 0 if flat else zero_distance_value)
        im = ax.imshow(matrix, cmap=cmap, norm=norm, interpolation="none")
        suffix = {
            "extrapolated": "extrapolated",
            "pre_onset": "before model onset",
            "sampled": "sampled",
            "interpolated": "interpolated",
        }.get(state, "")
        title = f"{t:g} ms" if show_times else ""
        ax.set_title(
            title + ("\n" if title and suffix else "") + suffix,
            fontsize=7 if standalone or show_times else 6,
            pad=4,
        )
        if state == "extrapolated":
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linestyle("--")
                spine.set_color(".35")
        if grouping is not None:
            centers = np.arange(8) * 8 + 3.5
            if not flat and (label_column is None or column == label_column):
                ax.set_xticks(centers, SHORT_LABELS, rotation=90, fontsize=5.5)
            else:
                ax.set_xticks([])
            (
                ax.set_yticks(centers, SHORT_LABELS, fontsize=5.5)
                if not flat and column == (0 if label_column is None else label_column)
                else ax.set_yticks([])
            )
            if not flat:
                for boundary in np.arange(7.5, 63.5, 8):
                    ax.axvline(boundary, color=".35", lw=0.45)
                    ax.axhline(boundary, color=".35", lw=0.45)
                for isolated in np.flatnonzero(grouping.condition_type.eq("isolated")):
                    ax.axvline(isolated - 0.5, color=".4", lw=0.35, ls=":")
                    ax.axhline(isolated - 0.5, color=".4", lw=0.35, ls=":")
        else:
            (
                ax.set_xticks([0, 63], ["1", "64"])
                if not flat and (label_column is None or column == label_column)
                else ax.set_xticks([])
            )
            (
                ax.set_yticks([0, 63], ["1", "64"])
                if not flat and column == (0 if label_column is None else label_column)
                else ax.set_yticks([])
            )
        ax.tick_params(axis="both", labelsize=5.5, length=2, pad=1)
    if not standalone:
        return pd.concat(rows, ignore_index=True)
    label_ax = axes[0, 0 if label_column is None else label_column]
    label_ax.set_ylabel(label + "\nstimulus conditions", fontsize=6, labelpad=2)
    fig.supxlabel(
        (
            "stimulus conditions grouped by front-object identity; 7 occluded pairs, then isolated"
            if grouping is not None
            else "stimulus index"
        ),
        fontsize=6,
    )
    if im is not None:
        bar = fig.colorbar(im, ax=list(axes[0]), shrink=0.75, pad=0.02)
        bar.set_label(distance_label, fontsize=7)
        bar.ax.tick_params(labelsize=6)
    return fig, pd.concat(rows, ignore_index=True)


def rdm_color_scale(values):
    """One zero-centered red/white/blue scale for each globally z-scored row."""
    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    assert finite.size, "No finite display values available for a color scale"
    low, high = float(finite.min()), float(finite.max())
    limit = max(abs(low), abs(high), np.finfo(float).eps)
    norm = TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit)
    cmap, kind = "RdBu_r", "diverging"
    label = "distance (SD)"
    return (
        norm,
        cmap,
        label,
        {
            "vmin": float(norm.vmin),
            "vmax": float(norm.vmax),
            "cmap": cmap,
            "kind": kind,
            "label": label,
            "units": "global z-score",
            "displayed_min": low,
            "displayed_max": high,
            "zero_only": low == high == 0,
        },
    )


def rdm_comparison(rows, times, stims, grouping, label, session):
    """One held-out neural row and four fixed-parameter model predictions."""
    fig, axes = plt.subplots(
        len(rows), len(times), figsize=(FIGURE_WIDTH, 6.6), squeeze=False
    )
    fig.subplots_adjust(
        left=0.14, right=0.85, top=0.93, bottom=0.08, hspace=0.4, wspace=0.85
    )
    frames = []
    limits = {}
    for i, row in enumerate(rows):
        values = np.asarray(row["values"], float)
        norm, cmap, distance_label, scale = rdm_color_scale(values)
        limits[row["model"]] = scale
        # Prefer the second column, but never annotate a pre-onset model cell.
        states = row["states"]
        available = (
            np.arange(len(times))
            if states is None
            else np.flatnonzero(np.asarray(states) != "pre_onset")
        )
        later = available[available >= 1]
        label_column = (
            int(later[0]) if later.size else int(available[0]) if available.size else -1
        )
        data = rdm_snapshots(
            row["values"],
            times,
            stims,
            "",
            norm=norm,
            cmap=cmap,
            distance_label=distance_label,
            zero_distance_value=row["standardization"]["zero_distance_zscore"],
            sampling_states=row["states"],
            grouping=grouping,
            axes=axes[i],
            label_column=label_column,
            show_times=i == 0,
            flat_pre_onset=row["model"] != "neural",
        )
        data["category_labels_displayed"] = (
            data.time_ms.eq(times[label_column]) if label_column >= 0 else False
        )
        data["raw_distance"] = np.asarray(row["raw_values"], float).ravel()
        data["standardized_distance"] = np.asarray(
            row["standardized_values"], float
        ).ravel()
        data["global_mean"] = row["standardization"]["mean"]
        data["global_std"] = row["standardization"]["std"]
        frames.append(
            data.assign(
                model=row["model"],
                session=session,
                color_min=scale["vmin"],
                color_max=scale["vmax"],
                color_scale=scale["kind"],
                display_units="global z-score",
                distance_metric=(
                    "crossnobis distance"
                    if row["model"] == "neural"
                    else "squared Euclidean distance"
                ),
            )
        )
        box = axes[i, 0].get_position()
        name = (
            "held-out neural" if row["model"] == "neural" else model_label(row["model"])
        )
        fig.text(0.01, (box.y0 + box.y1) / 2, name, fontsize=7, va="center")
        image = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        bar_ax = fig.add_axes([0.88, (box.y0 + box.y1) / 2 - 0.035, 0.012, 0.07])
        bar = fig.colorbar(image, cax=bar_ax)
        bar.set_label(distance_label, fontsize=6, labelpad=3)
        bar.ax.tick_params(labelsize=6, length=2, pad=2)
        bar.ax.yaxis.get_offset_text().set_fontsize(6)
    fig.suptitle(f"{label}; held-out session {session}", fontsize=8)
    return fig, pd.concat(frames, ignore_index=True), limits


def category_heatmap(data, value, label, column="model", counts=None):
    from dnn.supplementary_figures.stimuli import IDENTITIES

    rows = [i for i in IDENTITIES if i in set(data.identity)]
    columns = (
        [m for m in ORDER if m in set(data[column])]
        if column == "model"
        else data.groupby(column)["count"]
        .sum()
        .sort_values(ascending=False, kind="stable")
        .head(12)
        .index.tolist()
    )
    matrix = data.pivot(index="identity", columns=column, values=value).reindex(
        index=rows, columns=columns
    )
    # Zero confusion counts mean no occurrence; missing recognition cells stay masked.
    if column != "model":
        matrix = matrix.fillna(0)
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 3.3), layout="constrained")
    im = ax.imshow(
        np.ma.masked_invalid(matrix.to_numpy(float)),
        vmin=0,
        vmax=1,
        cmap="viridis",
        aspect="auto",
        interpolation="none",
    )
    ax.set_xticks(
        range(len(columns)),
        [model_label(m) for m in columns] if column == "model" else columns,
        rotation=55,
        ha="right",
        fontsize=6,
    )
    ax.set_yticks(range(len(rows)), [x.replace("_", " ") for x in rows], fontsize=7)
    if counts and column == "model":
        n = data.pivot(index="identity", columns=column, values=counts).reindex(
            index=rows, columns=columns
        )
        for i in range(len(rows)):
            for j in range(len(columns)):
                v = matrix.iloc[i, j]
                if pd.notna(v):
                    ax.text(
                        j,
                        i,
                        f"{v:.2f}\nn={int(n.iloc[i,j])}",
                        ha="center",
                        va="center",
                        fontsize=5,
                        color="white" if v < 0.5 else "black",
                    )
    ax.set_title(
        label
        + (
            "\nmost common incorrect categories (up to 12)" if column != "model" else ""
        ),
        fontsize=8,
    )
    fig.colorbar(
        im,
        ax=ax,
        shrink=0.8,
        label="accuracy" if value == "accuracy" else "fraction of misses",
    )
    return fig
