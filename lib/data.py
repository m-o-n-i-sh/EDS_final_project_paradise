"""Image-only dataset and transforms for the clean PlantVillage splits."""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(image_size: int, train: bool) -> A.Compose:
    """Geometric + mild colour augmentation only.

    Blur, noise and dropout are deliberately left out of training so that
    later corruption-robustness experiments measure genuine out-of-distribution
    behaviour rather than augmentations the model has already seen.
    """
    if train:
        ops = [
            A.RandomResizedCrop(size=(image_size, image_size), scale=(0.7, 1.0)),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=30, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.5),
        ]
    else:
        ops = [A.Resize(image_size, image_size)]
    return A.Compose([*ops, A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])


class LeafDataset(Dataset):
    """Reads a split CSV produced by data/prepare_splits.py (image_path, label, class_name)."""

    def __init__(self, csv_path: str | Path, image_root: str | Path, transform: A.Compose, limit: int | None = None):
        df = pd.read_csv(csv_path)
        if limit:
            # Stratified-ish subset for smoke tests: take the first rows of each class.
            df = df.groupby("label", group_keys=False).head(max(1, limit // df["label"].nunique()))
        self.df = df.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        with Image.open(self.image_root / row["image_path"]) as img:
            image = np.array(img.convert("RGB"))
        return self.transform(image=image)["image"], torch.tensor(int(row["label"]))
