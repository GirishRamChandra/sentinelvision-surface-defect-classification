"""Manifest-backed NEU classification datasets and loaders."""
import csv
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .validate import CLASS_TO_INDEX, SEED

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(image_size: int, channels: int, training: bool) -> T.Compose:
    """Resize the full field of view and augment training using reflections."""
    if channels not in (1, 3) or image_size < 1:
        raise ValueError("Choose one or three channels and a positive image size.")
    steps = [T.Grayscale(num_output_channels=channels), T.Resize((image_size, image_size), antialias=True)]
    if training:
        steps.extend([T.RandomHorizontalFlip(), T.RandomVerticalFlip()])
    steps.append(T.ToTensor())
    if channels == 3:
        steps.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(steps)


class NEUDataset(Dataset):
    """Read one split with stable class indices and configurable transforms."""

    def __init__(self, root: Path, manifest: Path, split: str, image_size: int = 200, channels: int = 1):
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown supervised split {split!r}.")
        self.root = root.resolve()
        self.transform = build_transform(image_size, channels, training=split == "train")
        self.samples: list[tuple[Path, int]] = []
        with manifest.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["split"] != split:
                    continue
                target = int(row["class_index"])
                if CLASS_TO_INDEX.get(row["label"]) != target:
                    raise ValueError(f"Inconsistent class mapping for {row['path']}.")
                path = (self.root / row["path"]).resolve()
                if not path.is_relative_to(self.root):
                    raise ValueError(f"Image path escapes dataset root: {row['path']}")
                self.samples.append((path, target))
        if not self.samples:
            raise ValueError(f"No images available for split {split!r}.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image), label


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(
    root: Path, manifest: Path, split: str, *, image_size: int = 200, channels: int = 1,
    batch_size: int = 32, workers: int = 2, pin_memory: bool = False, seed: int = SEED,
) -> DataLoader:
    dataset = NEUDataset(root, manifest, split, image_size, channels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=split == "train", num_workers=workers,
                      pin_memory=pin_memory, worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(seed))
