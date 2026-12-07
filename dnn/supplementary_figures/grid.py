"""Read saved training scores for the representative S3 landscapes."""

from pathlib import Path
from time import monotonic

import pandas as pd

from dnn.supplementary_figures.common import BASE


def load_grid_summary(path, selected, representative_session=None, chunksize=20000):
    path = Path(path)
    fold = str(representative_session or min(selected.session))
    fits = selected[selected.session.eq(fold)].set_index("model")
    columns = [
        "network",
        "kernel_size",
        "session",
        "v4_layer",
        "teo_layer",
        "v4_start_time",
        "duration",
        "v4_corr",
        "teo_corr",
    ]
    layers = {}
    temporal = []
    rows = 0
    last_update = monotonic()
    print(f"Reading saved grid once for held-out fold {fold}: {path}")
    for chunk in pd.read_csv(
        path, usecols=columns, dtype={"session": str}, chunksize=chunksize
    ):
        rows += len(chunk)
        df = chunk[chunk.session.eq(fold)].copy()
        df["model"] = df.network.str.replace(
            "Net", "", regex=False
        ) + df.kernel_size.astype(int).astype(str)
        df = df[df.model.isin(BASE)]
        df["joint_train_corr"] = (df.v4_corr + df.teo_corr) / 2
        for key, score in (
            df.groupby(["model", "v4_layer", "teo_layer"])
            .joint_train_corr.max()
            .items()
        ):
            layers[key] = max(layers.get(key, -float("inf")), score)
        if "BL5" in fits.index:
            fit = fits.loc["BL5"]
            curr = df[
                df.model.eq("BL5")
                & df.v4_layer.eq(fit.v4_layer)
                & df.teo_layer.eq(fit.teo_layer)
            ]
            if not curr.empty:
                temporal.append(curr)
        if monotonic() - last_update >= 30:
            print(f"Saved grid: {rows:,} rows read; retaining only fold {fold}")
            last_update = monotonic()
    landscape = pd.DataFrame(
        [
            {
                "model": model,
                "v4_layer": v4,
                "teo_layer": teo,
                "joint_train_corr": score,
            }
            for (model, v4, teo), score in layers.items()
        ],
        columns=["model", "v4_layer", "teo_layer", "joint_train_corr"],
    )
    print(f"Saved landscapes ready for fold {fold}")
    return {
        "representative_session": fold,
        "layers": landscape,
        "temporal": (
            pd.concat(temporal, ignore_index=True) if temporal else pd.DataFrame()
        ),
    }
