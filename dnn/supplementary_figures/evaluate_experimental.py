#!/usr/bin/env python3
"""Save recognition predictions for the 64 experimental BMPs."""

import argparse
import json
from pathlib import Path
import pandas as pd
import torch
from dnn.supplementary_figures.common import ORDER, ROOT
from dnn.checkpoints import load_checkpoint_model, unique_checkpoint
from dnn.model_rsa_bu import load_stimuli
from dnn.supplementary_figures.experimental import recognition_rows
from dnn.supplementary_figures.stimuli import load_conditions, verify_taxonomy

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, default=ROOT / "model_checkpoints")
    parser.add_argument("--stimulus-dir", type=Path, default=ROOT / "neural_data/stimuli")
    parser.add_argument(
        "--category-metadata", type=Path, default=ROOT / "neural_data/metadata/category.nc"
    )
    parser.add_argument(
        "--categories-file",
        type=Path,
        default=ROOT / "occlusion_dataset/categories.json",
    )
    parser.add_argument("--model", choices=ORDER, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output/dnn/experimental_predictions",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    dest = args.output_dir / (args.model + ".csv")
    assert (
        not dest.exists()
    ), "Preserve existing evaluation: choose a new output directory"
    conditions = load_conditions(args.category_metadata)
    categories = json.loads(args.categories_file.read_text())
    verify_taxonomy(categories)
    images, stims = load_stimuli(args.stimulus_dir, args.device)
    assert len(stims) == 64 and set(stims) == set(
        conditions.stimulus
    ), "BMPs must match the 64 conditions in category.nc"
    conditions = conditions.set_index("stimulus").loc[stims].reset_index()
    checkpoint, _, _ = unique_checkpoint(args.models_root, args.model)

    model = load_checkpoint_model(checkpoint, device=args.device)
    rows = []
    with torch.no_grad():
        outputs = model(images)
        first = model.recurrent_net.num_layers
        for t in range(first, len(outputs)):
            probs = torch.sigmoid(outputs[t])
            values, indices = probs.topk(k=5, dim=1)
            rows.append(
                recognition_rows(
                    indices.cpu().numpy(),
                    values.cpu().numpy(),
                    conditions,
                    categories,
                    t + 1,
                )
            )
    assert rows, "No valid readout timesteps"
    data = pd.concat(rows, ignore_index=True)
    data["model"] = args.model
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(dest, index=False, na_rep="NA")
    print(f"Saved {dest}")
