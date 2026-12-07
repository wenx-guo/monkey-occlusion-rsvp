import os
import argparse
from pathlib import Path
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from tqdm import tqdm


class ImageOnlyDataset(Dataset):
    def __init__(self, root, split="train", img_size=96):
        meta = pd.read_csv(os.path.join(root, "metadata.csv"))
        meta = meta[meta["split"] == split].reset_index(drop=True)
        self.paths = [os.path.join(root, p) for p in meta["path"].tolist()]
        self.transform = T.Compose(
            [
                T.Resize((img_size, img_size)),
                T.ToTensor(),  # RGB in [0, 1] range
            ]
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = self.transform(img)
        return img


@torch.no_grad()
def compute_mean_std(
    root, split="train", img_size=96, batch_size=512, workers=8, device=None
):
    dataset = ImageOnlyDataset(root, split, img_size)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=(workers > 0),
        prefetch_factor=4 if workers > 0 else None,
    )

    # accumulate in float64 for numerical stability
    n_pixels = 0
    sum_c = torch.zeros(3, dtype=torch.float64, device=device)
    sumsq_c = torch.zeros(3, dtype=torch.float64, device=device)

    pbar = tqdm(total=len(dataloader), unit="img", desc=f"stat[{split}]")
    for batch in dataloader:
        if device:
            batch = batch.to(device, non_blocking=True)
        B, C, H, W = batch.shape
        pixels = B * H * W
        s = batch.sum(dim=(0, 2, 3)).to(dtype=torch.float64, device=device)
        s2 = (batch**2).sum(dim=(0, 2, 3)).to(dtype=torch.float64, device=device)
        sum_c += s
        sumsq_c += s2
        n_pixels += pixels
        pbar.update(B)
    pbar.close()

    mean = (sum_c / n_pixels).to(torch.float32)
    var = (sumsq_c / n_pixels) - mean.double() ** 2
    std = torch.sqrt(var.clamp_min(0)).to(dtype=torch.float32)
    return mean.tolist(), std.tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute image channel mean/std; does not change training normalization"
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "occlusion_dataset",
    )
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    mean, std = compute_mean_std(args.dataset_dir, workers=args.workers)
    print(mean, std)
