"""
datasets.py - turns the split CSVs into PyTorch datasets and DataLoaders.

Augmentation is applied ONLY to the training set, and only on the fly
(random each epoch). Nothing is saved to disk, so an augmented copy of an
image can never end up in a different split than the original.
"""

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils import IMAGENET_MEAN, IMAGENET_STD


def build_transforms(img_size: int, train: bool):
    """Training: resize + random flips/rotations. Val/test: resize only."""
    steps = [transforms.Resize((img_size, img_size))]
    if train:
        # Data augmentation (a fix for high variance / overfitting).
        # A leaf has no "up", so flipping or rotating it doesn't change its
        # disease label, but it gives the model new-looking training images.
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
        ]
    steps += [
        transforms.ToTensor(),                              # [3, H, W], values 0-1
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),  # (x - mean) / std
    ]
    return transforms.Compose(steps)


class PlantCSV(Dataset):
    """One row of splits/<split>.csv -> (image tensor, label index)."""

    def __init__(self, csv_path, data_dir, transform):
        self.data_dir = Path(data_dir)
        self.transform = transform
        with open(csv_path, newline="") as f:
            self.rows = list(csv.DictReader(f))   # [{"path":..., "label_idx":...}, ...]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = Image.open(self.data_dir / row["path"]).convert("RGB")
        return self.transform(img), int(row["label_idx"])


def make_loader(split, data_dir, img_size, splits_dir="splits", batch_size=64,
                num_workers=4):
    """DataLoader for 'train', 'val' or 'test'.

    Only 'train' is shuffled and augmented, like the labs:
    DataLoader(train_set, batch_size=64, shuffle=True).
    """
    is_train = split == "train"
    ds = PlantCSV(Path(splits_dir) / f"{split}.csv", data_dir,
                  build_transforms(img_size, is_train))
    return DataLoader(ds, batch_size=batch_size, shuffle=is_train,
                      num_workers=num_workers)
