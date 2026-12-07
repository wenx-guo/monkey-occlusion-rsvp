"""Plot tensor R² against nP_tO basis size, plus the parameter-matched fit.

Primary nO_tP scores must use the same data, folds, and optimizer settings.
The matched point is categorical: its actual basis size varies by session.
Full-variant full-tensor R² panels use a fixed 0.3–0.6 range; other variants autoscale.
Paired exact Wilcoxon comparisons against nO_tP are saved separately, with
Holm correction across sweep sizes and the matched fit within each ROI/metric.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from exp_info import ROI_VIEWS, get_roi_label

from . import _shared as shared
from .factorized_encoding_complexity import MODEL, REFERENCE_MODEL, matched_basis
from .factorized_encoding_model_performance import (
    COLORS,
    LABELS,
    holm_adjust,
    mean_sem,
    set_style,
    wilcoxon_signed_rank,
)


def load_results(selected, reference_root):
    frame, configuration = shared.load_completed_scores(selected)
    reference_configuration = {
        k: v
        for k, v in configuration.items()
        if k
        not in (
            "analysis",
            "model",
            "reference_model",
            "reference_n_basis",
            "basis_sweep",
            "include_matched",
        )
    }
    primary_dir = (
        reference_root
        / shared.get_output_name(reference_configuration)
        / REFERENCE_MODEL
    )
    reference, reference_config = shared.load_completed_scores(primary_dir)
    if reference_config != reference_configuration or set(reference.model) != {
        REFERENCE_MODEL
    }:
        raise ValueError("Primary reference has incompatible numerical settings")
    keys = ["session_uid", "ROI"]
    if (
        reference.duplicated(keys).any()
        or frame.duplicated(keys + ["fit_kind", "n_basis"]).any()
    ):
        raise ValueError("Duplicate session/ROI/fit results")
    if (
        set(frame.model) != {MODEL}
        or not np.isfinite(frame[list(shared.METRICS)].to_numpy(float)).all()
    ):
        raise ValueError("Complexity scores must be finite nP_tO tensor R2")
    skipped = []
    for path in sorted((selected / MODEL / "matched").glob("*_metadata.json")):
        meta = json.loads(path.read_text())
        if meta.get("status") == "skipped":
            if meta.get("configuration") != configuration:
                raise ValueError(f"Incompatible skipped record: {path}")
            skipped.append(meta)
    reference = reference.set_index(keys)
    skip_by_key = {(m["session_uid"], m["ROI"]): m for m in skipped}
    for key, rows in frame.groupby(keys):
        if key not in reference.index:
            raise ValueError(f"Missing nO_tP reference for {key}")
        primary = reference.loc[key]
        if not np.isfinite(primary[list(shared.METRICS)].to_numpy(float)).all():
            raise ValueError(f"Undefined nO_tP reference score: {key}")
        for meta in rows["_metadata"]:
            if meta["data"] != primary["_metadata"]["data"]:
                raise ValueError(f"{key}: complexity/reference recording inputs differ")
        fixed = rows[rows.fit_kind == "fixed"]
        if set(fixed.n_basis.astype(int)) != set(configuration["basis_sweep"]):
            raise ValueError(f"{key}: incomplete fixed-basis sweep")
        matched = rows[rows.fit_kind == "matched"]
        expected = matched_basis(
            int(primary.n_neurons),
            configuration["reference_n_basis"],
            len(primary["_metadata"]["data"]["time_ms"]),
        )
        if configuration["include_matched"]:
            if expected is None:
                if (
                    len(matched)
                    or key not in skip_by_key
                    or skip_by_key[key]["data"] != primary["_metadata"]["data"]
                ):
                    raise ValueError(
                        f"{key}: missing/incompatible unattainable-matching record"
                    )
            elif len(matched) != 1 or int(matched.iloc[0].n_basis) != expected:
                raise ValueError(f"{key}: missing or incorrect parameter-matched fit")
        if not np.all(rows.n_folds.to_numpy(int) == int(primary.n_folds)):
            raise ValueError(f"{key}: fold counts disagree")
    return frame, reference, configuration, skipped


def compare_reference(frame, reference, configuration, metric):
    """Compare fold-averaged session scores with the paired fixed reference."""
    labels = [f"M{size}" for size in configuration["basis_sweep"]]
    if configuration["include_matched"]:
        labels.append("matched")
    comparisons = []
    for roi, group in frame.groupby("ROI", sort=False):
        roi_rows = []
        for label in labels:
            if label == "matched":
                rows = group[group.fit_kind.eq("matched")]
            else:
                rows = group[
                    group.fit_kind.eq("fixed") & group.n_basis.eq(int(label[1:]))
                ]
            scores = rows[metric].to_numpy(float)
            paired = np.asarray(
                [reference.loc[(session, roi), metric] for session in rows.session_uid],
                dtype=float,
            )
            differences = scores - paired
            tested = len(scores) >= 2
            test = (
                wilcoxon_signed_rank(scores, paired)
                if tested
                else {
                    key: np.nan
                    for key in ("R_plus", "R_minus", "rank_biserial", "p", "n_nonzero")
                }
            )
            roi_rows.append(
                {
                    "ROI": roi,
                    "metric": metric,
                    "model": MODEL,
                    "basis_label": label,
                    "reference_model": REFERENCE_MODEL,
                    "reference_n_basis": configuration["reference_n_basis"],
                    "n_sessions": len(scores),
                    "mean_model": float(scores.mean()) if len(scores) else np.nan,
                    "mean_reference": float(paired.mean()) if len(paired) else np.nan,
                    "delta_R2": float(differences.mean()) if len(scores) else np.nan,
                    "median_diff": (
                        float(np.median(differences)) if len(scores) else np.nan
                    ),
                    **test,
                    "status": "tested" if tested else "fewer than two paired sessions",
                    "family_size": len(labels),
                    "test": "exact two-sided Wilcoxon signed-rank",
                    "correction": "Holm",
                }
            )
        # Keep the planned family when a parameter-matched comparison is unavailable.
        adjusted = holm_adjust(
            [row["p"] if row["status"] == "tested" else 1.0 for row in roi_rows]
        )
        for row, pvalue in zip(roi_rows, adjusted):
            row["p_Holm"] = float(pvalue) if row["status"] == "tested" else np.nan
            row["significant"] = bool(row["p_Holm"] < 0.05)
        comparisons.extend(roi_rows)
    return pd.DataFrame(comparisons)


def plot_metric(
    frame,
    reference,
    configuration,
    metric,
    output,
    legend=True,
    file_format="pdf",
    *,
    rois=shared.ROI_ORDER,
    prefix="",
):
    sweep = configuration["basis_sweep"]
    rois = [r for r in rois if r in set(frame.ROI)]
    fig, axes = plt.subplots(
        1,
        len(rois),
        figsize=(7.08 * max(3, len(rois)) / 3, 3.1 if legend else 2.8),
        squeeze=False,
        sharey=True,
        dpi=200,
    )
    rows = []
    for ax, roi in zip(axes[0], rois):
        group = frame[frame.ROI == roi]
        means, sems = [], []
        for size in sweep:
            fixed = group[(group.fit_kind == "fixed") & (group.n_basis == size)]
            mean, sem = mean_sem(fixed[metric])
            means.append(mean)
            sems.append(sem)
            rows.append(
                {
                    "ROI": roi,
                    "metric": metric,
                    "model": MODEL,
                    "basis_label": f"M{size}",
                    "mean": mean,
                    "sem": sem,
                    "n_sessions": len(fixed),
                }
            )
        ax.errorbar(
            np.arange(len(sweep)),
            means,
            yerr=sems,
            color=COLORS[MODEL],
            marker="o",
            ms=3,
            lw=1,
            capsize=2,
            label=MODEL,
        )
        sessions = group[group.fit_kind == "fixed"].session_uid.unique()
        ref = reference.loc[[(session, roi) for session in sessions]]
        ref_mean, ref_sem = mean_sem(ref[metric])
        ref_x = [-0.3, len(sweep) - 0.7]
        ax.plot(
            ref_x,
            [ref_mean] * 2,
            color=COLORS[REFERENCE_MODEL],
            lw=1.2,
            label=f"{REFERENCE_MODEL}, M={configuration['reference_n_basis']}",
        )
        if np.isfinite(ref_sem):
            ax.fill_between(
                ref_x,
                ref_mean - ref_sem,
                ref_mean + ref_sem,
                color=COLORS[REFERENCE_MODEL],
                alpha=0.15,
            )
        rows.append(
            {
                "ROI": roi,
                "metric": metric,
                "model": REFERENCE_MODEL,
                "basis_label": "fixed_reference",
                "mean": ref_mean,
                "sem": ref_sem,
                "n_sessions": len(ref),
            }
        )
        ticks = list(range(len(sweep)))
        labels = [str(m) for m in sweep]
        if configuration["include_matched"]:
            ticks.append(len(sweep))
            labels.append("matched")
            matched = group[group.fit_kind == "matched"]
            if len(matched):
                mean, sem = mean_sem(matched[metric])
                ax.errorbar(
                    len(sweep) - 0.07,
                    mean,
                    yerr=sem,
                    color=COLORS[MODEL],
                    marker="D",
                    ms=4,
                    lw=1,
                    capsize=2,
                )
                paired_reference = reference.loc[
                    [(s, roi) for s in matched.session_uid]
                ]
                matched_ref_mean, matched_ref_sem = mean_sem(paired_reference[metric])
                ax.errorbar(
                    len(sweep) + 0.07,
                    matched_ref_mean,
                    yerr=matched_ref_sem,
                    color=COLORS[REFERENCE_MODEL],
                    marker="s",
                    ms=3,
                    lw=1,
                    capsize=2,
                )
                rows.extend(
                    [
                        {
                            "ROI": roi,
                            "metric": metric,
                            "model": MODEL,
                            "basis_label": "matched",
                            "mean": mean,
                            "sem": sem,
                            "n_sessions": len(matched),
                        },
                        {
                            "ROI": roi,
                            "metric": metric,
                            "model": REFERENCE_MODEL,
                            "basis_label": "matched_reference",
                            "mean": matched_ref_mean,
                            "sem": matched_ref_sem,
                            "n_sessions": len(matched),
                        },
                    ]
                )
            else:
                ax.text(
                    len(sweep),
                    0.03,
                    "unattainable",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    transform=ax.get_xaxis_transform(),
                    color="0.4",
                )
        ax.set(
            title=get_roi_label(roi),
            xticks=ticks,
            xticklabels=labels,
            xlabel=f"{MODEL} temporal basis size",
        )
        ax.tick_params(axis="x", rotation=45)
        if metric == "R2_full_tensor" and shared.variant_name(configuration) == "full":
            ax.set_ylim(0.3, 0.6)
        else:
            ax.axhline(0, color="0.7", lw=0.5, zorder=0)
    axes[0, 0].set_ylabel(LABELS[metric])
    if legend:
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 2.8 / 3.1))
    else:
        fig.tight_layout()
    tag = (
        "_baseline-subtracted"
        if shared.variant_name(configuration) == "baseline-subtracted"
        else ""
    )
    fig.savefig(
        output / f"{prefix}factorized_encoding_complexity_{metric}{tag}.{file_format}"
    )
    plt.close(fig)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legend", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--format",
        choices=("pdf", "svg"),
        default="pdf",
        help="Figure file type (default: pdf)",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=shared.ROOT / "output/factorized_encoding/complexity",
    )
    parser.add_argument(
        "--config", default=shared.DEFAULT_VARIANT,
        help="Response variant or full run directory name (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=shared.ROOT / "figures/fig5",
    )
    parser.add_argument(
        "--reference-input-dir",
        type=Path,
        help="Primary models root; defaults beside --input-dir",
    )
    args = parser.parse_args(argv)
    selected = shared.select_configuration(args.input_dir, args.config)
    frame, reference, configuration, skipped = load_results(
        selected,
        args.reference_input_dir or args.input_dir.parent / "models",
    )
    output = args.output_dir / selected.name
    output.mkdir(parents=True, exist_ok=True)
    set_style()
    source_frame, source_reference = frame, reference.reset_index()
    for region_view, rois in ROI_VIEWS:
        prefix = f"supp_fig5_{region_view}_" if region_view else ""
        frame, ref = source_frame.copy(), source_reference.copy()
        if region_view:
            for data in (frame, ref):
                mask = data.ROI.eq("V4")
                data.loc[mask, "ROI"] = data.loc[mask, "monkey"].map(
                    {"M1": "V4_1", "M2": "V4_2"}
                )
        frame = frame[frame.ROI.isin(rois)]
        reference = ref[ref.ROI.isin(rois)].set_index(["session_uid", "ROI"])
        if frame.empty:
            continue
        summaries = []
        for metric in shared.METRICS:
            compare_reference(frame, reference, configuration, metric).to_csv(
                output / f"{prefix}{metric}_complexity_comparisons.csv", index=False
            )
            summaries.extend(
                plot_metric(
                    frame,
                    reference,
                    configuration,
                    metric,
                    output,
                    legend=args.legend,
                    file_format=args.format,
                    rois=rois,
                    prefix=prefix,
                )
            )
        pd.DataFrame(summaries).to_csv(
            output / f"{prefix}complexity_mean_sem.csv", index=False
        )
        frame.drop(columns="_metadata").to_csv(
            output / f"{prefix}complexity_session_scores.csv", index=False
        )
        reference.reset_index().drop(columns="_metadata").to_csv(
            output / f"{prefix}reference_session_scores.csv", index=False
        )
    (output / "skipped_matching.json").write_text(json.dumps(skipped, indent=2) + "\n")
    (output / "configuration.json").write_text(
        json.dumps(configuration, indent=2) + "\n"
    )
    print(f"Complexity figures: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
