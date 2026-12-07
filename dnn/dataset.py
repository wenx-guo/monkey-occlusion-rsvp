import os
from pathlib import Path
import json
import ast
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from torchvision.transforms import v2
from PIL import Image
import lightning.pytorch as pl


class ClutterDataset(Dataset):
    """Torch dataset that reads from *pre-generated* metadata."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        img_size: int = 96,
    ) -> None:
        meta = pd.read_csv(os.path.join(root, "metadata.csv"))
        self.meta = meta[meta["split"] == split].reset_index(drop=True)
        with open(os.path.join(root, "categories.json")) as f:
            self.cat2id = json.load(f)
        self.num_classes = len(self.cat2id)
        self.split = split

        mean = (0.439768522977829, 0.4143124222755432, 0.39259102940559387)
        std = (0.2156173139810562, 0.20490702986717224, 0.20918463170528412)

        self.pre_transform = T.Compose(
            [
                T.Resize((img_size, img_size)),
            ]
        )
        self.post_transform = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=mean, std=std),
            ]
        )
        self.train_transform = T.RandomHorizontalFlip()

        self.root = Path(root)

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, idx: int):
        row = self.meta.iloc[idx]
        image = Image.open(self.root / row.path).convert("RGB")

        # Apply pre_transform, train_transform (if train), post_transform
        image = self.pre_transform(image)

        if self.split == "train":
            bg_color = ast.literal_eval(row.bg_color)
            dynamic_affine_transform = v2.RandomAffine(
                degrees=(-30, 30),
                translate=None,
                scale=(0.9, 1.1),
                shear=0,
                fill=bg_color,
            )
            image = dynamic_affine_transform(image)
            image = self.train_transform(image)

        image = self.post_transform(image)

        label_vec = torch.zeros(self.num_classes, dtype=torch.float32)
        front = int(self.cat2id[row.obj1_cat])
        back = int(self.cat2id[row.obj0_cat])
        label_vec[front] = 1.0
        label_vec[back] = 1.0
        pair = torch.tensor([front, back], dtype=torch.long)

        return image, label_vec, pair


class ClutterDataModule(pl.LightningDataModule):  # type: ignore[misc]
    def __init__(
        self,
        root: str | Path,
        batch_size: int = 64,
        img_size: int = 96,
        num_workers: int = 8,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.batch_size = batch_size
        self.img_size = img_size
        self.num_workers = num_workers

    def setup(self, stage: str | None = None):
        self.train_set = ClutterDataset(
            self.root, split="train", img_size=self.img_size
        )
        self.val_set = ClutterDataset(self.root, split="val", img_size=self.img_size)
        self.test_set = ClutterDataset(self.root, split="test", img_size=self.img_size)

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
