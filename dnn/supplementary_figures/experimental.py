"""Experimental recognition data extraction and plotting; no inference on import."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from dnn.supplementary_figures.common import (
    ORDER,
    model_label,
    readout_metrics,
    save_figure,
)
from dnn.supplementary_figures.stimuli import load_conditions


def recognition_rows(indices, probabilities, conditions, categories, timestep):
    """Score saved PyTorch top-k ranks by object role; absent targets stay NaN."""
    ranks = np.asarray(indices)
    probs = np.asarray(probabilities)
    assert (
        ranks.shape == probs.shape == (len(conditions), 5)
    ), "Expected five ranked categories per image"
    id2cat = {v: k for k, v in categories.items()}
    rows = []
    for i, (_, condition) in enumerate(conditions.iterrows()):
        names = [id2cat[int(x)] for x in ranks[i]]
        row = condition.to_dict()
        row.update(
            timestep=int(timestep),
            top5_categories_json=json.dumps(names),
            top5_probabilities_json=json.dumps(probs[i].tolist()),
        )
        for k in [2, 5]:
            front = condition.front_category in names[:k]
            back = (
                condition.back_category in names[:k] if condition.back_present else None
            )
            row[f"front_in_top{k}"] = int(front)
            row[f"back_in_top{k}"] = int(back) if back is not None else np.nan
            row[f"top{k}_both"] = int(front and back) if back is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def load_predictions(directory, category_path=None):
    frames = []
    conditions = None
    if category_path is not None and Path(category_path).exists():
        conditions = load_conditions(category_path)
    for model in ORDER:
        path = Path(directory) / (model + ".csv")
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype={"stimulus": str})
        assert df.model.eq(model).all(), f"Wrong model predictions: {path}"
        assert not df.duplicated(
            ["stimulus", "timestep"]
        ).any(), "Duplicate experimental image/timestep rows"
        counts = df.groupby(["timestep", "condition_type"]).size().unstack(fill_value=0)
        assert (
            counts["occluded"].eq(56).all() and counts["isolated"].eq(8).all()
        ), "Expected 56 pairs and eight isolated images"
        if conditions is not None:
            columns = ["stimulus", "front_identity", "back_identity", "condition_type"]
            labels = (
                df[columns]
                .drop_duplicates()
                .sort_values("stimulus")
                .reset_index(drop=True)
            )
            original = (
                conditions[columns].sort_values("stimulus").reset_index(drop=True)
            )
            assert labels.fillna("").equals(
                original.fillna("")
            ), "Prediction labels differ from category.nc"
        isolated = df.condition_type.eq("isolated")
        assert (
            df.loc[isolated, ["back_in_top2", "back_in_top5", "top2_both", "top5_both"]]
            .isna()
            .all()
            .all()
        ), "Isolated images must have no back/both scores"
        frames.append(df)
    assert (
        frames
    ), "No experimental predictions; run evaluate_experimental.py explicitly"
    data = pd.concat(frames, ignore_index=True)
    missing = [model_label(m) for m in ORDER if m not in set(data.model)]
    if missing:
        print(
            "Experimental predictions missing for "
            + ", ".join(missing)
            + "; run evaluate_experimental.py explicitly to add these curves"
        )
    return data


def category_summary(data, scope, role, k):
    d = data[data.condition_type.eq(scope)].copy()
    if role == "back":
        d = d[d.back_present]
    col = f"{role}_in_top{k}"
    identity = role + "_identity"
    return (
        d.groupby(["model", identity], dropna=False)[col]
        .agg(accuracy="mean", n_images="count")
        .reset_index()
        .rename(columns={identity: "identity"})
    )


def confusion_summary(data, role, k=2):
    d = data[data.condition_type.eq("occluded")].copy()
    if role == "back":
        d = d[d.back_present]
    rows = []
    for identity, g in d.groupby(role + "_identity"):
        misses = g[g[f"{role}_in_top{k}"].eq(0)]
        counts = {}
        for _, row in misses.iterrows():
            true = {row.front_category, row.back_category}
            wrong = [c for c in json.loads(row.top5_categories_json) if c not in true]
            assert (
                wrong
            ), "No incorrect category in saved top-five ranks for a top-two miss"
            counts[wrong[0]] = counts.get(wrong[0], 0) + 1
        for predicted, count in counts.items():
            rows.append(
                {
                    "identity": identity,
                    "predicted_category": predicted,
                    "count": count,
                    "n_evaluated": len(g),
                    "n_misses": len(misses),
                    "fraction_of_misses": count / len(misses),
                }
            )
    return pd.DataFrame(rows)


def generate_panels(output_dir, directory, category_path=None, *, file_format="pdf"):
    from dnn.supplementary_figures.plotting import category_heatmap

    data = load_predictions(directory, category_path)
    pairs = readout_metrics(data[data.condition_type.eq("occluded")])
    curve = (
        pairs.groupby(["model", "timestep"])[["top2_both", "top5_both"]]
        .mean()
        .reset_index()
    )
    final = data[data.timestep.eq(data.groupby("model").timestep.transform("max"))]
    for scope, role in [
        ("occluded", "front"),
        ("occluded", "back"),
        ("isolated", "front"),
    ]:
        for k in [2, 5]:
            summary = category_summary(final, scope, role, k)
            fig = category_heatmap(
                summary, "accuracy", f"{role} top-{k} inclusion", counts="n_images"
            )
            save_figure(
                output_dir / f"fig_s1/dnn_s1d_{scope}_{role}_top{k}", fig, summary,
                file_format=file_format,
            )
    representative = next(
        (model for model in ["BLT5", "BL5"] if model in set(final.model)), None
    )
    if representative is None:
        print("Skipping S1e: no BLT5 or BL5 predictions")
        return curve
    for role in ["front", "back"]:
        counts = confusion_summary(final[final.model.eq(representative)], role)
        if counts.empty:
            print(f"Skipping S1e {role}: no top-2 misses")
            continue
        counts["model"] = representative
        fig = category_heatmap(
            counts,
            "fraction_of_misses",
            f"{model_label(representative)}: {role} top-2 misses",
            column="predicted_category",
            counts="count",
        )
        save_figure(
            output_dir / f"fig_s1/dnn_s1e_{representative}_{role}", fig, counts,
            file_format=file_format,
        )
    return curve
