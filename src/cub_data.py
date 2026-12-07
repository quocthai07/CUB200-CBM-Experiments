from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def cub_transform(training):
    if training:
        spatial = [transforms.RandomResizedCrop(IMAGE_SIZE), transforms.RandomHorizontalFlip()]
    else:
        spatial = [transforms.Resize(256), transforms.CenterCrop(IMAGE_SIZE)]
    return transforms.Compose([
        *spatial, transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class CUBConceptDataset(Dataset):
    """Đọc ảnh CUB theo split và nhãn đã chốt trong thư mục bàn giao."""

    def __init__(self, cub_root, prepared_dir, split, transform=None):
        if split not in {"train", "val", "test"}:
            raise ValueError("split phải là train, val hoặc test.")
        self.cub_root = Path(cub_root)
        prepared_dir = Path(prepared_dir)
        manifest = pd.read_csv(prepared_dir / "manifest.csv")
        rows = np.flatnonzero(manifest["split"].to_numpy() == split)
        self.rows = manifest.iloc[rows].reset_index(drop=True)
        with np.load(prepared_dir / "concept_labels.npz", allow_pickle=False) as data:
            if not np.array_equal(manifest["image_id"].to_numpy(), data["image_id"]):
                raise ValueError("Thứ tự image_id của manifest.csv và concept_labels.npz không khớp.")
            ids = pd.read_csv(prepared_dir / "concepts.csv")["attribute_id"].to_numpy()
            if not np.array_equal(ids, data["attribute_id"]):
                raise ValueError("Thứ tự concept của concepts.csv và concept_labels.npz không khớp.")
            self.c = data["c"][rows].astype(np.float32)
            self.c_image = data["c_image"][rows]
            self.certainty = data["certainty"][rows]
        self.transform = transform if transform is not None else cub_transform(split == "train")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        image_file = self.cub_root / "images" / row.relative_path
        with Image.open(image_file) as source:
            image = self.transform(source.convert("RGB"))
        return {
            "image_id": int(row.image_id),
            "image": image,
            "y": int(row.y),
            "c": torch.from_numpy(self.c[index]),
            "c_image": torch.from_numpy(self.c_image[index]),
            "certainty": torch.from_numpy(self.certainty[index]),
            "visible": torch.from_numpy(self.certainty[index] != 1),
        }
