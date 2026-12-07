"""Evaluate checkpoints on the held-out occlusion test set at every timestep."""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from dnn.dataset import ClutterDataModule
from dnn.checkpoints import unique_checkpoint, inspect_checkpoint, load_checkpoint_model

ROOT = Path(__file__).resolve().parents[1]


def batch_simple_stats(logits: torch.Tensor, pair: torch.Tensor, threshold: float):
    """
    Returns numpy arrays of per-sample metrics (0/1 or int counts), not averages.
    """
    probs = torch.sigmoid(logits)  # [B, C]
    front = pair[:, 0].long()
    back = pair[:, 1].long()
    B = probs.size(0)

    # Top-2 predictions
    top2 = probs.topk(k=2, dim=1).indices  # [B, 2]
    has_front = (top2 == front[:, None]).any(dim=1)
    has_back = (top2 == back[:, None]).any(dim=1)

    top5 = probs.topk(k=5, dim=1).indices  # [B, 2]
    has_front5 = (top5 == front[:, None]).any(dim=1)
    has_back5 = (top5 == back[:, None]).any(dim=1)

    # Thresholded set
    pred_set = probs >= threshold  # [B, C], boolean
    set_size = pred_set.sum(dim=1)  # [B]
    hit_front = pred_set[torch.arange(B), front]
    hit_back = pred_set[torch.arange(B), back]
    tp = hit_front.int() + hit_back.int()  # true positives

    # false positives
    extras = (set_size - tp).clamp(min=0)

    # exact two correct (pred set == {front, back}) ---
    exact_two_correct = (set_size == 2) & (hit_front & hit_back)

    # Precision, recall, F1 per sample
    denom_prec = set_size.clamp(min=1)
    precision = (tp.float() / denom_prec) * (set_size > 0).float()
    recall = tp.float() / 2.0
    denom_f1 = (precision + recall).clamp(min=1e-8)
    f1 = (2 * precision * recall) / denom_f1

    return {
        "front": front.cpu().numpy(),
        "back": back.cpu().numpy(),
        "top2_1": top2[:, 0].cpu().numpy(),
        "top2_2": top2[:, 1].cpu().numpy(),
        "front_in_top2": has_front.cpu().numpy().astype(int),
        "back_in_top2": has_back.cpu().numpy().astype(int),
        "top2_both": (has_front & has_back).cpu().numpy().astype(int),
        "front_in_top5": has_front5.cpu().numpy().astype(int),
        "back_in_top5": has_back5.cpu().numpy().astype(int),
        "top5_both": (has_front5 & has_back5).cpu().numpy().astype(int),
        "count": set_size.cpu().numpy().astype(int),
        "hit_front": hit_front.cpu().numpy().astype(int),
        "hit_back": hit_back.cpu().numpy().astype(int),
        "both_in_thresh": (hit_front & hit_back).cpu().numpy().astype(int),
        "either_in_thresh": (hit_front | hit_back).cpu().numpy().astype(int),
        "extras": extras.cpu().numpy().astype(int),
        "exact_two_correct": exact_two_correct.cpu().numpy().astype(int),
        "precision": precision.cpu().numpy(),
        "recall": recall.cpu().numpy(),
        "f1": f1.cpu().numpy(),
    }


@torch.no_grad()
def compute_avg_stats_all_timesteps(model, loader):
    device = model.device
    n_total = 0
    per_t_totals = None  # will init after seeing T
    metrics_order = None  # remember column order

    for batch in tqdm(loader):
        x, y, pair = batch
        x = x.to(device)
        y = y.to(device)
        pair = pair.to(device)

        logits_list = model(x)
        T = len(logits_list)
        batch_size = x.size(0)

        if per_t_totals is None:
            # one dict per timestep
            per_t_totals = [defaultdict(float) for _ in range(T)]

        for t, logits_t in enumerate(logits_list):
            stats_t = model._batch_simple_stats(
                logits=logits_t, pair=pair, threshold=model.prob_threshold
            )
            if metrics_order is None:
                metrics_order = list(stats_t.keys())
            # sample-weighted accumulation
            for k, v in stats_t.items():
                per_t_totals[t][k] += float(v) * batch_size

        n_total += batch_size

    # turn into averages & DataFrame with one row per timestep
    rows = []
    for t in range(len(per_t_totals)):
        row = {"timestep": t + 1}  # 1-based for readability
        for k in metrics_order:
            row[k] = per_t_totals[t][k] / n_total
        rows.append(row)

    df = pd.DataFrame(rows, columns=["timestep"] + metrics_order)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Recurrent variant, e.g. BL5 or BR5"
    )
    parser.add_argument("--models-root", type=Path, default=ROOT / "model_checkpoints")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "occlusion_dataset")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "output/dnn/test_metrics"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    checkpoint, _, _ = unique_checkpoint(args.models_root, args.model)
    info = inspect_checkpoint(checkpoint, args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_checkpoint_model(checkpoint, device=device)
    dm = ClutterDataModule(
        args.dataset_dir, batch_size=args.batch_size, num_workers=args.workers
    )
    dm.setup("test")
    if dm.test_set.num_classes != model.num_classes:
        raise ValueError("Dataset and checkpoint class counts differ")
    with torch.no_grad():
        data = compute_avg_stats_all_timesteps(model, dm.test_dataloader())
    data["checkpoint"] = checkpoint.name
    data["initial_learning_rate"] = info["initial_learning_rate"]
    dest = args.output_dir / args.model
    dest.mkdir(parents=True, exist_ok=True)
    data.to_csv(dest / "test_metrics.csv", index=False)
    print(data.round(4))
    print(f"Saved {dest / 'test_metrics.csv'}")
