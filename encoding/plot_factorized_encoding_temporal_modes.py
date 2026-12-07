"""Two-panel session mean ± SEM of the nO_tP and nPO_tP temporal modes.

Reconstruct and normalize each saved fold, then average folds within a session.
Regions remain separate; sessions have equal weight, and SEM is across sessions.
Only the two models' saved primary fits are needed, without refitting or rates.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from . import _shared as shared
from .factorized_encoding import MODEL_SPECS, normalize_factors
from .factorized_encoding_model_performance import set_style
from .plot_factorized_encoding_parameters import ROI_COLORS

MODELS = ("nO_tP", "nPO_tP")
POSITIONS = (("Front", "-"), ("Back", "--"))


def session_curves(selected, frame, configuration):
    """Return one normalized, fold-averaged front/back curve per session/model."""
    times = np.arange(
        configuration["analysis_start"],
        configuration["analysis_end"] + 1,
        configuration["downsample_ms"],
    )
    frames = []
    for (uid, roi), pair in frame.groupby(["session_uid", "ROI"], sort=True):
        if set(pair.model) != set(MODELS):
            raise ValueError(f"{uid}/{roi}: require both temporal-mode models")
        metadata = pair["_metadata"].tolist()
        if metadata[0]["data"] != metadata[1]["data"] or pair.n_folds.nunique() != 1:
            raise ValueError(
                f"{uid}/{roi}: models use different recordings or CV folds"
            )
        for row in pair.itertuples():
            path = (
                selected
                / row.model
                / f"{row.session_uid}_{row.source_roi}_parameters.npz"
            )
            spec = MODEL_SPECS[row.model]
            n_folds = int(row.n_folds)
            if n_folds < 1:
                raise ValueError(f"{path}: no saved folds")
            folds = []
            with np.load(path, allow_pickle=False) as archive:
                if (
                    shared.variant_name(str(archive["variant"])) != row.variant
                    or str(archive["response_formulation"])
                    != configuration["response_formulation"]
                ):
                    raise ValueError(f"{path}: archive/configuration variants differ")
                if str(archive["model"].item()) != row.model or not np.array_equal(
                    archive["time"], times
                ):
                    raise ValueError(f"{path}: incompatible model or time coordinates")
                basis = archive["basis"]
                if (
                    basis.shape != (len(times), configuration["n_basis"])
                    or not np.isfinite(basis).all()
                    or (basis < 0).any()
                ):
                    raise ValueError(f"{path}: invalid temporal basis")
                for fold in range(n_folds):
                    params = {"model": row.model}
                    for key, shape in (
                        (spec.neural_key, (spec.neural_groups, int(row.n_neurons))),
                        (spec.temporal_key, (spec.temporal_groups, basis.shape[1])),
                    ):
                        values = archive[f"fold{fold}__{key}"].copy()
                        if (
                            values.shape != shape
                            or not np.isfinite(values).all()
                            or (values < 0).any()
                        ):
                            raise ValueError(
                                f"{path}: invalid fold {fold} factor {key}"
                            )
                        params[key] = values
                    # Preserve predictions while fixing the fitted neural RMS to 1
                    # in each active connected component, including each nPO_tP slot.
                    normalize_factors(params)
                    if row.variant == "baseline-subtracted":
                        baseline = archive[f"fold{fold}__baseline"]
                        assert (
                            baseline.shape == (int(row.n_neurons),)
                            and np.isfinite(baseline).all()
                        )
                    temporal = params[spec.temporal_key] @ basis.T
                    if not np.isfinite(temporal).all():
                        raise ValueError(
                            f"{path}: nonfinite reconstructed temporal mode"
                        )
                    folds.append(temporal)
            curves = np.mean(folds, axis=0)
            frames.append(
                pd.DataFrame(
                    {
                        "session_uid": uid,
                        "ROI": roi,
                        "model": row.model,
                        "variant": shared.variant_name(configuration),
                        "position": np.repeat([p for p, _ in POSITIONS], len(times)),
                        "time_ms": np.tile(times, 2),
                        "temporal_factor": curves.ravel(),
                        "n_folds": n_folds,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def plot_temporal_modes(summary, output, formats):
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.19, top=0.73, wspace=0.24)
    handles = []
    for ax, model in zip(axes, MODELS):
        for roi in shared.ROI_ORDER:
            for position, linestyle in POSITIONS:
                curve = summary[
                    (summary.model == model)
                    & (summary.ROI == roi)
                    & (summary.position == position)
                ].sort_values("time_ms")
                time, mean, sem = (
                    curve[key].to_numpy() for key in ("time_ms", "mean", "sem")
                )
                ax.plot(
                    time,
                    mean,
                    color=ROI_COLORS[roi],
                    linestyle=linestyle,
                    linewidth=1.2,
                )
                ax.fill_between(
                    time,
                    mean - sem,
                    mean + sem,
                    color=ROI_COLORS[roi],
                    alpha=0.13,
                    linewidth=0,
                )
                if model == MODELS[0]:
                    n = int(curve.n_sessions.iloc[0])
                    handles.append(
                        Line2D(
                            [],
                            [],
                            color=ROI_COLORS[roi],
                            linestyle=linestyle,
                            linewidth=1.2,
                            label=f"{roi} {position.lower()} (n={n})",
                        )
                    )
        ax.set_title(model)
        ax.axvline(0, color="0.65", linewidth=0.6)
        ax.set_xlim(summary.time_ms.min(), summary.time_ms.max())
        ax.set_xlabel("Time from stimulus onset (ms)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Temporal factor (a.u.)")
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=7,
        columnspacing=1.2,
        handlelength=2.5,
    )
    variant = summary.variant.iloc[0]
    fig.text(
        0.5,
        0.015,
        f"{variant}: hypothesis modes · session mean ± SEM; folds averaged within session.",
        ha="center",
        fontsize=6,
    )
    for file_format in dict.fromkeys(formats):
        tag = "_baseline-subtracted" if variant == "baseline-subtracted" else ""
        fig.savefig(
            output / f"supp_fig5_temporal_modes_mean_sem{tag}.{file_format}",
            format=file_format,
            bbox_inches=None,
        )
    plt.close(fig)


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
    parser.add_argument("--format", nargs="+", choices=("pdf", "svg"), default=["pdf"])
    args = parser.parse_args(argv)
    selected = shared.select_configuration(args.input_dir, args.config)
    frame, configuration = shared.load_completed_scores(selected)
    frame = frame[frame.model.isin(MODELS) & frame.ROI.isin(shared.ROI_ORDER)]
    if frame.duplicated(["session_uid", "ROI", "model"]).any():
        raise ValueError("Duplicate session/ROI/model results")
    counts = frame[frame.model == MODELS[0]].groupby("ROI").session_uid.nunique()
    if any(counts.get(roi, 0) < 2 for roi in shared.ROI_ORDER):
        raise ValueError("Need at least two paired sessions per ROI for session SEM")
    sessions = session_curves(selected, frame, configuration)
    summary = (
        sessions.groupby(["variant", "ROI", "model", "position", "time_ms"], sort=False)
        .agg(
            mean=("temporal_factor", "mean"),
            sd=("temporal_factor", "std"),
            n_sessions=("session_uid", "nunique"),
        )
        .reset_index()
    )
    summary["sem"] = summary.sd / np.sqrt(summary.n_sessions)
    output = args.output_dir / selected.name
    output.mkdir(parents=True, exist_ok=True)
    set_style()
    plt.rcParams.update({"svg.fonttype": "none", "savefig.bbox": None})
    plot_temporal_modes(summary, output, args.format)
    sessions.to_csv(output / "temporal_modes_session_curves.csv", index=False)
    summary.to_csv(output / "temporal_modes_mean_sem.csv", index=False)
    print(f"Temporal-mode session means and SEM: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
