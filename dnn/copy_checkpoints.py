"""Collect selected recurrent-network checkpoints in model_checkpoints/."""

import argparse
import re
import shutil
from pathlib import Path

from dnn import NETWORK_TYPES


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path, help="Directory containing recurrent-network training runs")
    parser.add_argument(
        "--output-dir", type=Path, default=Path.cwd() / "model_checkpoints"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print copies without writing"
    )
    args = parser.parse_args()
    if not args.source_dir.is_dir():
        parser.error(f"Source directory is unavailable: {args.source_dir}")

    copies = []
    for model_dir in sorted(args.source_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        model = model_dir.name
        if model == "B5":
            print("Skipping B5")
            continue
        if model.rstrip("0123456789") not in NETWORK_TYPES:
            continue
        checkpoints = sorted(
            model_dir.glob("*/checkpoints/epoch=*-val_top5_both=*.ckpt")
        )
        if len(checkpoints) != 1:
            parser.error(
                f"Expected one scored checkpoint for {model}; found {len(checkpoints)} "
                f"in {model_dir}. Select one training run before copying."
            )
        checkpoint = checkpoints[0]
        learning_rate = re.search(
            r"_lr_([0-9.eE+-]+)(?:_|$)", checkpoint.parent.parent.name
        )
        lr_suffix = f"-lr={learning_rate[1]}" if learning_rate else ""
        destination = args.output_dir / f"{model}_{checkpoint.stem}{lr_suffix}.ckpt"
        existing = list(args.output_dir.glob(f"{model}_epoch=*-val_top5_both=*.ckpt"))
        if existing:
            parser.error(
                f"A checkpoint for {model} already exists in {args.output_dir}. "
                "Use an empty output directory; existing checkpoints are not overwritten."
            )
        copies.append((checkpoint, destination))

    if not copies:
        parser.error(f"No recurrent model checkpoints in {args.source_dir}")
    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    for checkpoint, destination in copies:
        print(f"{checkpoint} -> {destination}")
        if not args.dry_run:
            shutil.copy2(checkpoint, destination)
    print(
        f"{'Would copy' if args.dry_run else 'Copied'} {len(copies)} recurrent checkpoints"
    )
