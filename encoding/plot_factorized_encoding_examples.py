"""Two supplementary figures: fitted modes and training-selected CV examples.

Read saved primary fits without refitting. Neurons and stimuli are selected
using training repetitions; the mode illustration uses a neuron-rich TEO2
session. Run with python -m encoding.plot_factorized_encoding_examples.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from . import _shared as shared
from .factorized_encoding import (
    ALL_MODELS,
    MODEL_SPECS,
    normalize_factors,
    predict,
)
from .factorized_encoding_model_performance import COLORS, set_style

MODELS = ALL_MODELS
COMPONENT_MODELS = ("nO_tP", "nP_tO")
FOLD = 0
# Within each family: solid for the simplest model, increasingly broken lines.
LINE_STYLES = {
    "nO_t": "-",
    "nO_tP": "--",
    "nO_tPO": "-.",
    "nO_tPS": ":",
    "nPO_tP": "-",
    "nS_t": "-",
    "nS_tS": ":",
    "nP_tO": "-",
    "nPO_tO": "--",
    "nPS_tO": ":",
}


def training_statistics(data, conditions, window):
    """Estimate signal/noise per neuron from non-target repetitions only.

    Signal is across-stimulus variance of training PSTHs, averaged over time,
    minus the expected variance from finite training repetitions. Noise is the
    mean within-stimulus sample trial variance at each time. Both use the saved
    scoring window, and weight stimuli equally despite unequal repetitions.
    """
    means, variances, counts = [], [], []
    for label in conditions.values:
        trials = data.values[data.trials.values == label]
        training = np.delete(trials, FOLD, axis=0)
        if len(training) < 2:
            raise ValueError(
                "Example selection needs at least two training trials per stimulus"
            )
        means.append(training.mean(axis=0))
        variances.append(training[:, :, window].var(axis=0, ddof=1).mean(axis=-1))
        counts.append(len(training))
    means, variances, counts = np.stack(means), np.stack(variances), np.array(counts)
    observed = means[:, :, window].var(axis=0, ddof=1).mean(axis=-1)
    noise = variances.mean(axis=0)
    signal = np.maximum(observed - (variances / counts[:, None]).mean(axis=0), 0)
    reliability = np.divide(
        signal, signal + noise, out=np.zeros_like(signal), where=signal + noise > 0
    )
    return means, pd.DataFrame(
        {
            "neuron_index": np.arange(data.sizes["neuron"]),
            "neuron_label": data.neuron.values.astype(str),
            "stimulus_variance": signal,
            "trial_variance": noise,
            "signal_fraction": reliability,
            "min_training_repetitions": int(counts.min()),
        }
    )


def select_examples(candidates):
    """Among the top signal-variance quartile, maximize signal/(signal+noise)."""
    # Illustrative responsive neurons: high stimulus variance, low trial variance;
    # use training data only, without selecting for favorable prediction errors.
    candidates = candidates.copy()
    candidates["high_signal_candidate"] = False
    candidates["selected"] = False
    selected = []
    for roi in shared.ROI_ORDER:
        positive = candidates[
            (candidates.ROI == roi) & (candidates.stimulus_variance > 0)
        ]
        if positive.empty:
            raise ValueError(
                f"{roi}: no neuron with positive training stimulus variance"
            )
        threshold = positive.stimulus_variance.quantile(0.75)
        indices = positive.index[positive.stimulus_variance >= threshold]
        candidates.loc[indices, "high_signal_candidate"] = True
        ranked = candidates.loc[indices].sort_values(
            ["signal_fraction", "stimulus_variance", "session_uid", "neuron_index"],
            ascending=[False, False, True, True],
            kind="stable",
        )
        winner = ranked.iloc[0]
        candidates.loc[winner.name, "selected"] = True
        selected.append(candidates.loc[winner.name].to_dict())
    return selected, candidates


def load_recording(rows, configuration, conditions):
    """Open the recording used by these saved fits."""
    reference = rows.iloc[0]["_metadata"]["data"]
    if any(meta["data"] != reference for meta in rows["_metadata"]):
        raise ValueError("Selected models were fitted to different recording inputs")
    first = rows.iloc[0]
    job = (first.monkey, str(first.session), first.source_roi)
    settings = {key: configuration[key] for key in shared.DATA_KEYS}
    settings["data_dir"] = Path(reference["source_file"]).parent
    settings["category_path"] = Path(reference["category_file"])
    data, current = shared.load_session_data(
        SimpleNamespace(**settings), job, conditions
    )
    for key in ("condition_labels", "repetition_counts", "n_neurons", "time_ms"):
        if current[key] != reference[key]:
            raise ValueError(f"{job}: recording differs from saved fits ({key})")
    if current["source_file_mtime_ns"] != reference["source_file_mtime_ns"]:
        raise ValueError(
            f"{job}: recording modification time differs from the saved fit"
        )
    return data


def load_fit(selected, row, data, conditions, baseline=None):
    """Check archive identity and dimensions before reconstructing a prediction."""
    path = selected / row.model / f"{row.session_uid}_{row.source_roi}_parameters.npz"
    spec = MODEL_SPECS[row.model]
    with np.load(path, allow_pickle=False) as archive:
        if shared.variant_name(str(archive["variant"])) != row.variant:
            raise ValueError(f"{path}: archive/score variants differ")
        for key, expected in (
            ("model", row.model),
            ("time", data.time.values),
            ("neuron_labels", data.neuron.values.astype(str)),
            ("condition_labels", conditions.values.astype(str)),
            ("front", conditions.front_index.values),
            ("back", conditions.back_index.values),
        ):
            if not np.array_equal(archive[key], expected):
                raise ValueError(f"{path}: incompatible {key}")
        basis = archive["basis"].copy()
        params = {"model": row.model}
        for key, shape in (
            (spec.neural_key, (spec.neural_groups, data.sizes["neuron"])),
            (spec.temporal_key, (spec.temporal_groups, basis.shape[1])),
        ):
            values = archive[f"fold{FOLD}__{key}"].copy()
            if (
                values.shape != shape
                or not np.isfinite(values).all()
                or (values < 0).any()
            ):
                raise ValueError(f"{path}: invalid factor {key}")
            params[key] = values
        if row.variant == "baseline-subtracted":
            saved_baseline = archive[f"fold{FOLD}__baseline"]
            assert baseline is not None and np.allclose(
                saved_baseline, baseline, rtol=1e-12, atol=1e-12
            ), "Saved baseline differs from training-only estimate"
            params["baseline"] = saved_baseline.copy()
        if (
            basis.shape[0] != data.sizes["time"]
            or not np.isfinite(basis).all()
            or (basis < 0).any()
        ):
            raise ValueError(f"{path}: invalid temporal basis")
        scores = {
            metric: float(archive[f"fold_{metric}"][FOLD]) for metric in shared.METRICS
        }
        scores["training_loss"] = float(archive[f"fold{FOLD}__training_loss"])
    # Normalize copies using the fitting code's connected-component convention.
    normalize_factors(params)
    return params, basis, scores


def save_figure(fig, output, stem, formats):
    for file_format in dict.fromkeys(formats):
        fig.savefig(
            output / f"{stem}.{file_format}", format=file_format, bbox_inches=None
        )
    plt.close(fig)


def plot_components(example, output, formats):
    """Show the reciprocal models from one neuron-rich, well-fitted TEO session."""
    data, fits = example["data"], example["fits"]
    first = fits[COMPONENT_MODELS[0]][0]
    neural = first[MODEL_SPECS[COMPONENT_MODELS[0]].neural_key]
    order = np.lexsort((-neural.max(axis=0), neural.argmax(axis=0)))
    height = 3.8
    fig, axes = plt.subplots(2, 2, figsize=(7.08, height))
    fig.subplots_adjust(
        left=0.15,
        right=0.95,
        bottom=0.40 / height,
        top=1 - 0.40 / height,
        wspace=0.62,
        hspace=0.7,
    )
    axes[0, 0].set_title("Neural mode", pad=10)
    axes[0, 1].set_title("Temporal mode", pad=10)
    objects = [f"O{i + 1}" for i in range(shared.N_OBJECTS)]
    for row_index, model in enumerate(COMPONENT_MODELS):
        params, basis, _ = fits[model]
        spec = MODEL_SPECS[model]
        neural, temporal = params[spec.neural_key], params[spec.temporal_key] @ basis.T
        ax, tax = axes[row_index]
        # Each rectangle is one discrete group/neuron pair; avoid interpolation.
        im = ax.pcolormesh(
            neural[:, order],
            cmap="magma",
            vmin=0,
            edgecolors=(1, 1, 1, 0.25),
            linewidth=0.25,
            shading="flat",
        )
        ax.set_ylim(neural.shape[0], 0)
        labels = objects if model == "nO_tP" else ["Front", "Back"]
        ax.set_yticks(np.arange(len(labels)) + 0.5, labels)
        ticks = np.unique(
            np.linspace(0, len(order) - 1, min(5, len(order))).astype(int)
        )
        ax.set_xticks(ticks + 0.5, ticks + 1)
        ax.set_xlabel("Neuron (fixed order)")
        ax.set_ylabel("Object" if model == "nO_tP" else "Position")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="Weight (a.u.)")
        labels = ["Front", "Back"] if model == "nO_tP" else objects
        colors = plt.get_cmap("tab10").colors
        for group, (curve, label) in enumerate(zip(temporal, labels)):
            tax.plot(data.time, curve, color=colors[group], linewidth=1.0, label=label)
        tax.set_ylabel("Temporal factor (a.u.)")
        tax.legend(
            ncol=min(4, len(labels)),
            loc="upper right",
            frameon=False,
            fontsize=6,
            columnspacing=0.7,
            handlelength=1.5,
        )
        # Reserve space above the data so legends do not cover the curves.
        low, high = float(temporal.min()), float(temporal.max())
        span = max(high - low, 1e-3)
        legend_rows = (len(labels) + 3) // 4
        tax.set_ylim(max(0, low - 0.06 * span), high + 0.22 * legend_rows * span)
        tax.axvline(0, color="0.65", linewidth=0.6)
        tax.set_xlabel("Time from stimulus onset (ms)")
        box = ax.get_position()
        fig.text(
            0.04,
            (box.y0 + box.y1) / 2,
            model,
            rotation=0,
            ha="center",
            va="center",
            fontsize=8,
        )
    stem = (
        f"supp_fig5_fitted_modes_{example['session_uid']}_{example['ROI']}_fold{FOLD}"
    )
    if example["variant"] == "baseline-subtracted":
        stem += "_baseline-subtracted"
    save_figure(fig, output, stem, formats)
    return pd.DataFrame(
        {
            "session_uid": example["session_uid"],
            "ROI": example["ROI"],
            "sorted_row": np.arange(len(order)),
            "neuron_index": order,
            "neuron_label": data.neuron.values[order].astype(str),
        }
    )


def plot_predictions(examples, output, formats):
    width = 7.08
    left, right, gap, bottom, top = 0.58, 0.10, 0.40, 0.55, 1.13
    panel = (width - left - right - 2 * gap) / 3
    height = panel + bottom + top
    fig, axes = plt.subplots(1, 3, sharex=True, figsize=(width, height))
    fig.subplots_adjust(
        left=left / width,
        right=1 - right / width,
        bottom=bottom / height,
        top=1 - top / height,
        wspace=gap / panel,
    )
    for column, (ax, example) in enumerate(zip(axes, examples)):
        ax.set_box_aspect(1)
        data, choice = example["data"], example["selection"]
        neuron, times = int(choice["neuron_index"]), data.time.values
        conditions = example["conditions"]
        s = example["stimulus"]
        label = conditions.values[s]
        trials = data.values[data.trials.values == label, neuron, :]
        training = np.delete(trials, FOLD, axis=0)
        for curve in training:
            ax.plot(times, curve, color="0.75", alpha=0.45, linewidth=0.5, zorder=1)
        ax.plot(times, training.mean(axis=0), color="0.45", linewidth=1, zorder=2)
        ax.plot(times, trials[FOLD], color="black", linewidth=1.1, zorder=6)
        for model in MODELS:
            ax.plot(
                times,
                example["predictions"][model][s, neuron],
                color=COLORS[model],
                linestyle=LINE_STYLES[model],
                linewidth=1.1,
                zorder=5,
            )
        ax.axvline(0, color="0.65", linewidth=0.6)
        ax.set_xlim(times[0], times[-1])
        if choice["variant"] == "baseline-subtracted":
            ax.axhline(0, color="0.65", linewidth=0.6)
        else:
            ax.set_ylim(bottom=0)
        front, back = int(conditions.front_index[s]), int(conditions.back_index[s])
        ax.set_title(
            f"{choice['ROI']} · neuron {choice['neuron_label']}\n"
            f"{choice['session_uid']}\n"
            f"Stimulus {label} · Front O{front + 1} / Back O{back + 1}",
            fontsize=7,
        )
        if column == 0:
            ax.set_ylabel(
                "Baseline-adjusted rate (spikes/s)"
                if choice["variant"] == "baseline-subtracted"
                else "Firing rate (spikes/s)"
            )
        ax.set_xlabel("Time from onset (ms)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    handles = [
        Line2D([], [], color="0.75", linewidth=0.6, label="Training trials"),
        Line2D([], [], color="0.45", linewidth=1, label="Training mean"),
        Line2D([], [], color="black", linewidth=1.1, label="Heldout trial"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.02 / height),
        frameon=False,
        ncol=3,
        fontsize=7,
    )
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[model],
            linestyle=LINE_STYLES[model],
            linewidth=1.1,
            label=model,
        )
        for model in MODELS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.25 / height),
        frameon=False,
        ncol=5,
        fontsize=7,
        handlelength=3,
    )
    variant = examples[0]["selection"]["variant"]
    fig.text(
        0.5,
        0.015,
        "Neurons selected for high stimulus variance and low trial variability (training only).",
        ha="center",
        fontsize=6,
    )
    tag = "_baseline-subtracted" if variant == "baseline-subtracted" else ""
    save_figure(fig, output, f"supp_fig5_heldout_examples{tag}", formats)


def select_component_session(frame, roi="TEO2", session_uid=None):
    """Choose a neuron-rich fitted-mode example within one requested TEO region."""
    # Select a neuron-rich session within the illustration's requested region.
    component_rows = frame[
        frame.ROI.eq(roi) & frame.model.isin(COMPONENT_MODELS)
    ]
    if session_uid is not None:
        component_rows = component_rows[component_rows.session_uid.eq(session_uid)]
    component_scores = component_rows.pivot(
        index=["session_uid", "ROI"],
        columns="model",
        values="R2_full_tensor",
    ).reindex(columns=COMPONENT_MODELS)
    if component_scores.empty or not np.isfinite(component_scores.to_numpy()).all():
        raise ValueError(f"Need finite {roi} CV scores for both component models")
    ranked_sessions = component_scores.assign(
        n_neurons=component_rows.groupby(["session_uid", "ROI"]).n_neurons.first(),
        worst_model_R2=component_scores.min(axis=1),
        mean_model_R2=component_scores.mean(axis=1),
    ).reset_index()
    neuron_threshold = ranked_sessions.n_neurons.quantile(0.75)
    ranked_sessions = ranked_sessions[
        ranked_sessions.n_neurons >= neuron_threshold
    ].sort_values(
        ["worst_model_R2", "mean_model_R2", "n_neurons", "session_uid", "ROI"],
        ascending=[False, False, False, True, True],
        kind="stable",
    )
    component_uid = ranked_sessions.iloc[0].session_uid
    component_roi = ranked_sessions.iloc[0].ROI
    component_rows = component_rows[
        (component_rows.session_uid == component_uid)
        & (component_rows.ROI == component_roi)
    ]
    return component_rows, component_scores


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=shared.ROOT / "output/factorized_encoding/models",
    )
    parser.add_argument(
        "--config", default=shared.DEFAULT_VARIANT,
        help="Response variant or full run directory name (default: %(default)s)",
    )
    parser.add_argument("--output-dir", type=Path, default=shared.ROOT / "figures/fig5")
    parser.add_argument(
        "--example-roi", choices=("TEO1", "TEO2"), default="TEO2",
        help="Region for the fitted-mode illustration (default: TEO2)",
    )
    parser.add_argument(
        "--example-session", help="Optional monkey/session ID for the mode illustration, e.g. M2_DDMMYYYY",
    )
    parser.add_argument("--format", nargs="+", choices=("pdf", "svg"), default=["pdf"])
    args = parser.parse_args(argv)
    selected = shared.select_configuration(args.input_dir, args.config)
    frame, config = shared.load_completed_scores(selected)
    category_path = Path(config["category_path"])
    conditions = shared.load_conditions(category_path)
    frame = frame[frame.ROI.isin(shared.ROI_ORDER) & frame.model.isin(MODELS)]
    if frame.duplicated(["session_uid", "ROI", "model"]).any():
        raise ValueError("Duplicate session/ROI/model results")
    candidates, excluded = [], []
    for (uid, roi), rows in frame.groupby(["session_uid", "ROI"], sort=True):
        needed = set(MODELS)
        if not needed <= set(rows.model):
            raise ValueError(
                f"{uid}/{roi}: missing requested models {sorted(needed - set(rows.model))}"
            )
        if min(rows.iloc[0]["_metadata"]["data"]["repetition_counts"]) < 3:
            excluded.append(
                {
                    "session_uid": uid,
                    "ROI": roi,
                    "reason": "fewer than two training repetitions per stimulus",
                }
            )
            continue
        data = load_recording(rows, config, conditions)
        data, baseline = shared.prepare_fold_data(data, conditions, FOLD, config)
        window = (data.time.values >= config["window_start"]) & (
            data.time.values <= config["window_end"]
        )
        _, stats = training_statistics(data, conditions, window)
        candidates.append(
            stats.assign(session_uid=uid, ROI=roi, variant=shared.variant_name(config))
        )
    if not candidates:
        raise ValueError(
            "No eligible recordings: need at least three total repetitions per stimulus"
        )
    choices, candidates = select_examples(pd.concat(candidates, ignore_index=True))
    examples, selection_rows, prediction_rows = [], [], []
    for choice in choices:
        rows = frame[
            (frame.session_uid == choice["session_uid"]) & (frame.ROI == choice["ROI"])
        ]
        data = load_recording(rows, config, conditions)
        data, baseline = shared.prepare_fold_data(data, conditions, FOLD, config)
        window = (data.time.values >= config["window_start"]) & (
            data.time.values <= config["window_end"]
        )
        training, _ = training_statistics(data, conditions, window)
        neuron = int(choice["neuron_index"])
        s = int(np.argmax(training[:, neuron, window].mean(axis=-1)))
        heldout = np.stack(
            [
                data.values[data.trials.values == label][FOLD]
                for label in conditions.values
            ]
        )
        fits, predictions = {}, {}
        for row in rows.itertuples():
            fit = load_fit(selected, row, data, conditions, baseline)
            prediction = predict(
                fit[0],
                conditions.front_index.values,
                conditions.back_index.values,
                fit[1],
            )
            scores = shared.score_prediction(prediction, heldout, window)
            if any(
                not np.isclose(
                    scores[m], fit[2][m], rtol=1e-7, atol=1e-9, equal_nan=True
                )
                for m in shared.METRICS
            ):
                raise ValueError(
                    f"{row.session_uid}/{row.model}: reconstructed held-out scores differ from saved fit"
                )
            training_loss = float(np.sum((training - prediction) ** 2))
            if not np.isclose(
                training_loss, fit[2]["training_loss"], rtol=1e-7, atol=1e-6
            ):
                raise ValueError(
                    f"{row.session_uid}/{row.model}: reconstructed training SSE differs from saved fit"
                )
            fits[row.model], predictions[row.model] = fit, prediction
        example = dict(
            data=data,
            selection=choice,
            conditions=conditions,
            stimulus=s,
            fits=fits,
            predictions=predictions,
        )
        examples.append(example)
        label = conditions.values[s]
        trials = data.values[data.trials.values == label, neuron, :]
        train = np.delete(trials, FOLD, axis=0)
        selection_rows.append(
            choice
            | {
                "fold": FOLD,
                "example": "preferred",
                "variant": shared.variant_name(config),
                "condition_index": s,
                "stimulus_label": str(label),
                "front_index": int(conditions.front_index[s]),
                "back_index": int(conditions.back_index[s]),
                "n_training_trials": len(train),
            }
        )
        for t, time in enumerate(data.time.values):
            prediction_rows.append(
                {
                    "ROI": choice["ROI"],
                    "session_uid": choice["session_uid"],
                    "neuron_label": choice["neuron_label"],
                    "fold": FOLD,
                    "example": "preferred",
                    "variant": shared.variant_name(config),
                    "stimulus_label": str(label),
                    "time_ms": time,
                    "training_mean": train[:, t].mean(),
                    "training_sd": train[:, t].std(ddof=1),
                    "heldout": trials[FOLD, t],
                    **{model: predictions[model][s, neuron, t] for model in MODELS},
                }
            )
    component_rows, component_scores = select_component_session(
        frame, args.example_roi, args.example_session
    )
    component_uid = component_rows.iloc[0].session_uid
    component_roi = component_rows.iloc[0].ROI
    component_data = load_recording(component_rows, config, conditions)
    component_data, component_baseline = shared.prepare_fold_data(
        component_data, conditions, FOLD, config
    )
    component_fits = {
        row.model: load_fit(
            selected, row, component_data, conditions, component_baseline
        )
        for row in component_rows.itertuples()
    }
    output = args.output_dir / selected.name
    output.mkdir(parents=True, exist_ok=True)
    set_style()
    plt.rcParams.update({"svg.fonttype": "none", "savefig.bbox": None})
    component_example = dict(
        data=component_data,
        fits=component_fits,
        session_uid=component_uid,
        ROI=component_roi,
        variant=shared.variant_name(config),
    )
    order = plot_components(component_example, output, args.format)
    plot_predictions(examples, output, args.format)
    candidates.to_csv(output / "example_neuron_candidates.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(output / "example_selection.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        output / "example_prediction_curves.csv", index=False
    )
    order.to_csv(output / "example_component_neuron_order.csv", index=False)
    with xr.open_dataarray(category_path) as category:
        pd.DataFrame(
            {
                "object": [f"O{i + 1}" for i in range(shared.N_OBJECTS)],
                "category_coordinate": category.front.values.astype(str),
            }
        ).to_csv(output / "example_object_labels.csv", index=False)
    provenance = {
        "configuration": config,
        "fold": FOLD,
        "models": MODELS,
        "variant": shared.variant_name(config),
        "predictions": "Raw rates for full; baseline-subtracted rates for baseline-subtracted.",
        "component_models": COMPONENT_MODELS,
        "excluded_sessions": excluded,
        "component_session": {
            "session_uid": component_uid,
            "ROI": component_roi,
            "n_neurons": component_data.sizes["neuron"],
            "selection": f"Top quartile of {args.example_roi} session neuron counts, then maximum weaker-model fold-mean R2_full_tensor; ties by model mean, neuron count, session UID, ROI.",
            "mean_cv_R2_full_tensor": component_scores.loc[
                (component_uid, component_roi)
            ].to_dict(),
        },
    }
    (output / "example_plot_metadata.json").write_text(
        json.dumps(provenance, indent=2, allow_nan=False) + "\n"
    )
    print(f"Supplementary fitted modes and held-out examples: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
