"""Optional IoU panel: requires explicitly prepared, image-keyed test predictions."""

from pathlib import Path
import numpy as np
import pandas as pd
from dnn.supplementary_figures.common import (
    ORDER,
    FIGURE_WIDTH,
    style,
    metric_label,
    model_label,
    save_figure,
)


def extract_severity(predictions_dir, test, model):
    path = Path(predictions_dir) / (model + ".csv")
    df = pd.read_csv(path)
    if "model" in df:
        assert df.model.eq(model).all(), f"Wrong model predictions: {path}"
    if "split" in df:
        assert df.split.eq("test").all(), f"Wrong prediction split: {path}"
    assert set(df.image_path) == set(
        test.path
    ), "Predictions must cover the held-out test images"
    assert df.timestep.nunique() == 1, "Expected final-timestep predictions"
    df = df.merge(
        test[["path", "iou"]],
        left_on="image_path",
        right_on="path",
        validate="one_to_one",
    )
    assert df.iou.between(0, 1).all(), "IoU must be between zero and one"
    edges = np.linspace(0, 1, 6)
    df["severity_bin"] = pd.cut(df.iou, edges, include_lowest=True, labels=False)
    rows = []
    for b in range(5):
        curr = df[df.severity_bin.eq(b)]
        row = {
            "model": model,
            "bin": b,
            "iou_low": edges[b],
            "iou_high": edges[b + 1],
            "n_images": len(curr),
            "timestep": int(df.timestep.iloc[0]),
        }
        for col in ["top2_both", "top5_both", "back_in_top2", "back_in_top5"]:
            row[col] = curr[col].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def generate_severity(output_dir, predictions_dir, dataset_root, *, file_format="pdf"):
    import matplotlib.pyplot as plt

    metadata = pd.read_csv(dataset_root / "metadata.csv")
    test = metadata[metadata.split.eq("test")]
    frames = []
    for model in ORDER:
        path = predictions_dir / f"{model}.csv"
        if not path.exists():
            print(f"Missing IoU predictions: {path}")
            continue
        frames.append(extract_severity(predictions_dir, test, model))
    if not frames:
        print("Skipping S1c: no synthetic predictions")
        return
    data = pd.concat(frames, ignore_index=True)
    assert (
        data.groupby("bin").n_images.nunique().eq(1).all()
    ), "Model predictions have different test denominators"
    for col in ["top2_both", "top5_both", "back_in_top2", "back_in_top5"]:
        fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, 2.7), layout="constrained")
        for model, d in data.groupby("model", sort=False):
            ax.plot(
                (d.iou_low + d.iou_high) / 2,
                d[col],
                label=model_label(model),
                **style(model),
            )
        bins = data.drop_duplicates("bin").sort_values("bin")
        ax.set_xticks(
            (bins.iou_low + bins.iou_high) / 2,
            [
                f"{lo:g}–{hi:g}\nn={n}"
                for lo, hi, n in zip(bins.iou_low, bins.iou_high, bins.n_images)
            ],
            fontsize=6,
        )
        ax.set(
            xlabel="mask intersection / union (IoU)",
            ylabel=metric_label(col),
            ylim=(0, 1),
            xlim=(0, 1),
        )
        ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
        save_figure(
            output_dir / ("fig_s1/dnn_s1c_iou_" + col), fig, data,
            file_format=file_format,
        )
