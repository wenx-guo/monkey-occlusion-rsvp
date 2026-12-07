from __future__ import annotations

import json
import os
import argparse
from glob import glob
from tqdm import tqdm
import random
import itertools
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
from collections import defaultdict

import colorsys
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import ConvexHull


def _crop_foreground(im):
    """Crop the image to the bounding box of the foreground (non-transparent) pixels."""
    alpha = im[:, :, -1]
    rows = np.any(alpha > 0, axis=1)
    cols = np.any(alpha > 0, axis=0)
    row_min, row_max = np.where(rows)[0][[0, -1]]
    col_min, col_max = np.where(cols)[0][[0, -1]]
    return im[row_min : row_max + 1, col_min : col_max + 1]


def _max_distance_convex_hull(coords):
    """Calculate the maximum distance between points in the convex hull of the given coordinates."""
    if len(coords) < 3:
        return 0
    hull = ConvexHull(coords)
    hull_points = coords[hull.vertices]
    dists = np.linalg.norm(hull_points[:, None, :] - hull_points[None, :, :], axis=-1)
    return float(dists.max())


def _scale_to_canvas(im, target_area, canvas_size):
    """Scale the image by area or convex hull distance."""
    alpha = im[:, :, -1]
    foreground_coords = np.column_stack(np.nonzero(alpha > 0))
    max_distance = _max_distance_convex_hull(foreground_coords)

    area = max(np.sum(alpha > 0), (max_distance**2) / 3.0)  # handle slim objects
    scale = np.sqrt(target_area / area)

    new_size = (int(im.shape[1] * scale), int(im.shape[0] * scale))
    assert new_size[0] > 0 and new_size[1] > 0, "Scaled image size must be positive"
    return cv2.resize(im, new_size, interpolation=cv2.INTER_CUBIC)


def _plan_instance_split(
    categories: Sequence[str], n_exemplars: int, ratios=(0.8, 0.1, 0.1), seed=42
):
    """instance disjointness: each object is assigned to exactly one split"""
    rng = random.Random(seed)
    instance_split = {}
    n_train = int(ratios[0] * n_exemplars)
    n_val = int(ratios[1] * n_exemplars)
    for cat in categories:
        idxs = list(range(n_exemplars))
        rng.shuffle(idxs)
        instance_split[cat] = {
            "train": set(idxs[:n_train]),
            "val": set(idxs[n_train : n_train + n_val]),
            "test": set(idxs[n_train + n_val :]),
        }
    return instance_split


def _plan_pair_split(categories: Sequence[str], ratios=(0.8, 0.1, 0.1), seed=42):
    """composition disjointness:
    for images containing two objects we also disjoint the pair of categories.
    a (cat A, cat B) combination that occurs in train is not produced in val or test.
    """
    rng = random.Random(seed)
    pairs = list(itertools.combinations(categories, 2))
    rng.shuffle(pairs)
    n_pairs = len(pairs)
    n_train = int(ratios[0] * n_pairs)
    n_val = int(ratios[1] * n_pairs)
    return {
        "train": set(pairs[:n_train]),
        "val": set(pairs[n_train : n_train + n_val]),
        "test": set(pairs[n_train + n_val :]),
    }


class ClutterDatasetBuilder:
    """Generate images with instance- & composition-level disjointness among train/val/test splits."""

    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        image_size: int = 512,
        bg_color: float | Tuple[float, float, float] = 0.5,
        random_bg: bool = True,
        size_range: Tuple[float, float] = (0.5, 0.6),
        center_position_range: Tuple[float, float] = (0.3, 0.7),
        clutter_std_dev: float = 0.2,
        rotation_range: Tuple[int, int] = (-30, 30),
        instance_split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        pair_split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        n_exemplars: int = 100,
        seed: int = 42,
    ) -> None:
        """
        Initialize the dataset builder with parameters for image generation.

        Args:
            input_dir (str): Directory containing object images.
            output_dir (str): Directory to save generated images.
            image_size (int): Size of the output images.
            bg_color (float | Tuple[float, float, float]): Background color or RGB tuple.
            random_bg (bool): Whether to use random background colors.
            size_range (Tuple[float, float]): Range for scaling object sizes.
            center_position_range (Tuple[float, float]): Range for the central point of the pair
            clutter_std_dev (float): Std deviation of the Gaussian shift vector for object positioning,
                as a fraction of image_size. Smaller values create more clutter.
            rotation_range (Tuple[int, int]): Range for random rotations.
            n_exemplars (int): Number of exemplars per category.
            seed (int): Random seed for reproducibility.
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.image_size = image_size
        self.bg_color = bg_color
        self.random_bg = random_bg
        self.size_range = size_range
        self.center_position_range = center_position_range
        self.clutter_std_dev = clutter_std_dev
        self.rotation_range = rotation_range
        self.n_exemplars = n_exemplars
        self.rng = random.Random(seed)

        self.categories = sorted(
            [
                d.name
                for d in self.input_dir.iterdir()
                if d.is_dir() and not d.name.startswith(".")
            ]
        )
        self.cat2id = {c: i for i, c in enumerate(self.categories)}

        # pre‑load images per category
        self._images: Dict[str, List[np.ndarray]] = defaultdict(list)
        for cat in tqdm(self.categories, desc="pre-loading category images"):
            paths = sorted(list((self.input_dir / cat).glob("*.png")))
            exemplar_idx = list(range(len(paths)))
            self.rng.shuffle(exemplar_idx)
            selected_idx = exemplar_idx[:n_exemplars]
            assert (
                len(selected_idx) == n_exemplars
            ), f"Category {cat} has fewer than {n_exemplars} images"
            for i in selected_idx:
                im = np.array(Image.open(paths[i]).convert("RGBA"))
                assert im.shape[-1] == 4, "Expect RGBA images"
                self._images[cat].append(im)

        # build split plans
        self.instance_plan = _plan_instance_split(
            self.categories, n_exemplars, ratios=instance_split_ratios, seed=seed
        )
        self.pair_plan = _plan_pair_split(
            self.categories, ratios=pair_split_ratios, seed=seed
        )

    def _make_single_image(self, split: str, global_idx: int, digits: int) -> Dict:
        cat_pair = self.rng.choice(sorted(self.pair_plan[split]))
        # pick concrete instance indices that belong to the same split
        idx0 = self.rng.choice(sorted(self.instance_plan[cat_pair[0]][split]))
        idx1 = self.rng.choice(sorted(self.instance_plan[cat_pair[1]][split]))

        # background canvas
        if self.random_bg:
            h = self.rng.random()
            s = self.rng.uniform(0.1, 0.5)
            v = self.rng.uniform(0.2, 0.8)
            r, g, b = colorsys.hsv_to_rgb(h, s, v)
            r, g, b = int(r * 255), int(g * 255), int(b * 255)
            canvas_rgb = np.full(
                (self.image_size, self.image_size, 3), fill_value=0, dtype=np.uint8
            )
            canvas_rgb[..., 0] = r
            canvas_rgb[..., 1] = g
            canvas_rgb[..., 2] = b
            canvas_pil = Image.fromarray(canvas_rgb)
        else:
            canvas = (
                np.ones((self.image_size, self.image_size, 3)) * self.bg_color * 255
            )
            canvas_pil = Image.fromarray(canvas.astype(np.uint8))
            r, g, b = canvas_pil.getpixel((0, 0))

        # randomize object placement depths
        obj_info = [
            (cat_pair[0], idx0),
            (cat_pair[1], idx1),
        ]
        self.rng.shuffle(obj_info)

        # 1. Sample a central point for the pair
        center_x = self.rng.uniform(*self.center_position_range) * self.image_size
        center_y = self.rng.uniform(*self.center_position_range) * self.image_size

        # 2. Sample a shift vector from a Gaussian distribution
        std_dev_pixels = self.clutter_std_dev * self.image_size
        dx = self.rng.gauss(0, std_dev_pixels)
        dy = self.rng.gauss(0, std_dev_pixels)

        # 3. Determine the two object positions based on the center and shift
        positions = [
            (int(center_x - dx / 2), int(center_y - dy / 2)),
            (int(center_x + dx / 2), int(center_y + dy / 2)),
        ]

        object_masks = []  # for IoU calculation
        for (cat, idx), (x, y) in zip(obj_info, positions):
            im = self._images[cat][idx]
            im = _crop_foreground(im)
            target_area = (self.rng.uniform(*self.size_range) * self.image_size) ** 2
            im = _scale_to_canvas(im, target_area, self.image_size)
            pil = Image.fromarray(im, mode="RGBA")
            angle = self.rng.uniform(*self.rotation_range)
            pil = pil.rotate(angle, expand=True)

            paste_pos = (x - pil.width // 2, y - pil.height // 2)
            canvas_pil.paste(pil, paste_pos, pil)

            # Create and store the binary mask for this object
            mask_canvas = Image.new("L", (self.image_size, self.image_size), 0)
            alpha_channel = pil.getchannel("A")
            mask_canvas.paste(alpha_channel, paste_pos)
            object_masks.append(np.array(mask_canvas) > 0)

        # calculate IoU
        mask0, mask1 = object_masks[0], object_masks[1]
        intersection = np.sum(mask0 & mask1)
        union = np.sum(mask0 | mask1)
        iou = intersection / union if union > 0 else 0.0

        fname = f"{str(global_idx).zfill(digits)}.png"
        out_path = self.output_dir / fname
        canvas_pil.save(out_path)

        return {
            "id": global_idx,
            "split": split,
            "path": str(out_path.relative_to(self.output_dir)),
            "obj0_cat": obj_info[0][0],  # back object
            "obj0_idx": obj_info[0][1],
            "obj0_instance_idx": self.cat2id[obj_info[0][0]],
            "obj0_coords": positions[0],
            "obj1_cat": obj_info[1][0],  # front object
            "obj1_idx": obj_info[1][1],
            "obj1_instance_idx": self.cat2id[obj_info[1][0]],
            "obj1_coords": positions[1],
            "iou": float(iou),
            "bg_color": (r, g, b),
        }

    def generate(self, n_per_split: Dict[str, int]):
        """generate dataset images and metadata"""
        meta_records = []
        counters = defaultdict(int)
        total = sum(n_per_split.values())
        digits = len(str(total))  # for filename padding

        for split, quota in n_per_split.items():
            with tqdm(total=quota, desc=f"Generating {split}", unit="img") as pbar:
                while counters[split] < quota:
                    record = self._make_single_image(
                        split=split, global_idx=len(meta_records), digits=digits
                    )
                    meta_records.append(record)
                    counters[split] += 1
                    pbar.update(1)

        # save artefacts
        meta_df = pd.DataFrame.from_records(meta_records)
        meta_path = self.output_dir / "metadata.csv"
        meta_df.to_csv(meta_path, index=False)
        with (self.output_dir / "categories.json").open("w") as f:
            json.dump(self.cat2id, f, indent=2)
        return meta_path


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[1]

    argparser = argparse.ArgumentParser(
        description="Generate cluttered images with objects."
    )
    argparser.add_argument(
        "--im_dir",
        type=Path,
        default=ROOT / "dnn_datasets/obj_segment_dataset",
        help="Directory containing object images.",
    )
    argparser.add_argument(
        "--output_dir",
        type=Path,
        default=ROOT / "dnn_datasets/occlusion_dataset",
        help="Directory to save generated images.",
    )
    argparser.add_argument("--n_train", type=int, default=480000)
    argparser.add_argument("--n_val", type=int, default=20000)
    argparser.add_argument("--n_test", type=int, default=20000)
    argparser.add_argument("--image_size", type=int, default=512)
    argparser.add_argument(
        "--bg_color",
        type=float,
        nargs="+",
        default=[0.5],
        help="Fixed background gray value or three RGB values in [0, 1].",
    )
    argparser.add_argument(
        "--random_bg",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use random background colors; disable with --no-random_bg.",
    )
    argparser.add_argument("--size_range", type=float, nargs=2, default=(0.5, 0.6))
    argparser.add_argument(
        "--center_position_range", type=float, nargs=2, default=(0.3, 0.7)
    )
    argparser.add_argument("--clutter_std_dev", type=float, default=0.15)
    argparser.add_argument("--rotation_range", type=float, nargs=2, default=(-30, 30))
    argparser.add_argument(
        "--instance_split_ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15)
    )
    argparser.add_argument(
        "--pair_split_ratios", type=float, nargs=3, default=(0.8, 0.1, 0.1)
    )
    argparser.add_argument("--n_exemplars", type=int, default=100)
    argparser.add_argument("--seed", type=int, default=42)
    args = argparser.parse_args()

    if len(args.bg_color) not in (1, 3) or any(
        not 0 <= value <= 1 for value in args.bg_color
    ):
        argparser.error("--bg_color expects one or three values in [0, 1]")
    bg_color = args.bg_color[0] if len(args.bg_color) == 1 else tuple(args.bg_color)
    im_dir = args.im_dir
    output_dir = args.output_dir

    dataset_builder = ClutterDatasetBuilder(
        input_dir=im_dir,
        output_dir=output_dir,
        image_size=args.image_size,
        bg_color=bg_color,
        random_bg=args.random_bg,
        size_range=args.size_range,
        center_position_range=args.center_position_range,
        clutter_std_dev=args.clutter_std_dev,
        rotation_range=args.rotation_range,
        instance_split_ratios=args.instance_split_ratios,
        pair_split_ratios=args.pair_split_ratios,
        n_exemplars=args.n_exemplars,
        seed=args.seed,
    )

    # print some information on the categories
    df = []
    for category in dataset_builder.categories:
        category_dir = os.path.join(im_dir, category)
        n_images = len(glob(os.path.join(category_dir, "*.png")))
        df.append(pd.DataFrame({"category": [category], "n_images": n_images}))
    df = pd.concat(df).reset_index(drop=True)
    print(df)
    print(df[df.n_images == df.n_images.max()])
    print(df[df.n_images == df.n_images.min()])

    meta_csv = dataset_builder.generate(
        {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    )
    print(f"Dataset generated. Metadata: {meta_csv}")

    df = pd.read_csv(os.path.join(output_dir, "metadata.csv"))

    # instance-level disjoint
    ok_inst = True
    categories = set(df["obj0_cat"]).union(set(df["obj1_cat"]))
    for category in tqdm(categories):
        S = {
            split: set(
                pd.concat(
                    [
                        df.loc[
                            (df["split"] == split) & (df["obj0_cat"] == category),
                            "obj0_idx",
                        ],
                        df.loc[
                            (df["split"] == split) & (df["obj1_cat"] == category),
                            "obj1_idx",
                        ],
                    ]
                ).tolist()
            )
            for split in ["train", "val", "test"]
        }
        ok_inst &= (
            S["train"].isdisjoint(S["val"])
            and S["train"].isdisjoint(S["test"])
            and S["val"].isdisjoint(S["test"])
        )
    print("Instance disjoint:", ok_inst)

    # pair-level disjoint
    pairs = df.assign(
        pair=lambda r: r[["obj0_cat", "obj1_cat"]].apply(
            lambda x: tuple(sorted(x)), axis=1
        )
    )
    P = {
        split: set(pairs.loc[pairs["split"] == split, "pair"])
        for split in ["train", "val", "test"]
    }
    print(
        "Pair disjoint:",
        P["train"].isdisjoint(P["val"])
        and P["train"].isdisjoint(P["test"])
        and P["val"].isdisjoint(P["test"]),
    )

    # average iou
    print("average IoU: ", df.iou.mean())
