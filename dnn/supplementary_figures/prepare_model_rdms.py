#!/usr/bin/env python3
"""Cache raw model RDMs without repeating neural fitting."""

import argparse
import json
from pathlib import Path
import numpy as np
from rsatoolbox.rdm.rdms import load_rdm
from dnn.model_rsa_bu import find_neural_rdms, get_model_rdms, load_stimuli
from dnn.supplementary_figures.common import ORDER, ROOT
from dnn.checkpoints import unique_checkpoint, load_checkpoint_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, default=ROOT / "model_checkpoints")
    parser.add_argument("--neural-root", type=Path, default=ROOT / "output/rdms")
    parser.add_argument("--stimulus-dir", type=Path, default=ROOT / "neural_data/stimuli")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "output/dnn/model_rdm_cache"
    )
    parser.add_argument(
        "--model",
        choices=ORDER,
        required=True,
        help="One model per explicit invocation to bound memory",
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    dest = args.output_dir / (args.model + ".npz")
    assert (
        not dest.exists()
    ), f"{dest} already exists; use a new cache directory to preserve it"

    order_file = None
    for monkey in ["M1", "M2"]:
        root = args.neural_root / monkey
        if not root.exists():
            continue
        paths = find_neural_rdms(root, "V4")
        order_file = next(iter(paths.values()))
        break
    assert order_file is not None, "No crossnobis neural RDM to supply stimulus order"
    neural_rdm = load_rdm(str(order_file))
    order = [
        str(stim)
        for stim in neural_rdm.pattern_descriptors["stims"]
        if "_partial" not in str(stim)
    ]
    assert len(order) == 64, "Expected 64 non-partial stimuli"
    checkpoint, _, _ = unique_checkpoint(args.models_root, args.model)
    images, stims = load_stimuli(args.stimulus_dir, args.device)
    assert set(stims) == set(order), "Image and neural stimulus sets differ"
    model = load_checkpoint_model(checkpoint, device=args.device)
    rdms = get_model_rdms(model, images, stims, order)
    arrays = {layer: rdm.dissimilarities for layer, rdm in rdms.items()}
    meta = {
        "model": args.model,
        "distance": "rsatoolbox.euclidean",
        "biological_unrolling": True,
        "timesteps": model.num_timesteps,
        "stimulus_order": order,
        "layers": list(arrays),
        "checkpoint": str(checkpoint),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, metadata_json=np.array(json.dumps(meta)), **arrays)
    print(f"Saved {dest}")
