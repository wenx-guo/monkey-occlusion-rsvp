#!/usr/bin/env python3
"""Save final-timestep recognition predictions for the synthetic test images."""

import argparse
from pathlib import Path
import pandas as pd
import torch
from tqdm import tqdm
from dnn.dataset import ClutterDataModule
from dnn.compute_test_metric import batch_simple_stats
from dnn.supplementary_figures.common import ORDER, ROOT
from dnn.checkpoints import load_checkpoint_model, unique_checkpoint

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, default=ROOT / "model_checkpoints")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "occlusion_dataset")
    parser.add_argument("--model", choices=ORDER, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output/dnn/synthetic_predictions",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    dest = args.output_dir / (args.model + ".csv")
    assert (
        not dest.exists()
    ), "Preserve existing predictions: select a new output directory"
    checkpoint, _, _ = unique_checkpoint(args.models_root, args.model)

    dm = ClutterDataModule(
        root=args.dataset_root,
        batch_size=args.batch_size,
        img_size=96,
        num_workers=args.workers,
    )
    dm.setup("test")
    assert (
        dm.test_set.num_classes == 82
    ), "Expected verified 82-class synthetic taxonomy"
    model = load_checkpoint_model(checkpoint, device=args.device)
    rows = []
    offset = 0
    with torch.no_grad():
        for images, _, pair in tqdm(
            dm.test_dataloader(), desc="Explicit test evaluation"
        ):
            logits = model(images.to(args.device))[-1]
            stats = batch_simple_stats(
                logits, pair.to(args.device), model.prob_threshold
            )
            df = pd.DataFrame(
                {
                    k: stats[k]
                    for k in [
                        "front_in_top2",
                        "back_in_top2",
                        "top2_both",
                        "front_in_top5",
                        "back_in_top5",
                        "top5_both",
                    ]
                }
            )
            n = len(df)
            df["image_path"] = dm.test_set.meta.path.iloc[
                offset : offset + n
            ].to_numpy()
            df["timestep"] = model.num_timesteps
            df["model"] = args.model
            df["split"] = "test"
            rows.append(df)
            offset += n
    assert offset == len(dm.test_set), "Incomplete dataloader traversal"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(dest, index=False)
    print(f"Saved {dest}")
