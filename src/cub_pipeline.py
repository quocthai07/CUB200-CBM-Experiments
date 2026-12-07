"""Prepare CUB-200-2011 and extract one shared frozen ResNet-50 feature cache."""

import hashlib
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from cbm_io import SPLITS, atomic_output, fingerprint, read_json, read_npz, save_json, save_npz, sha256_file
from cub_preprocessing import aggregate_class_concepts, make_manifest, read_concept_annotations, read_id_map


CONCEPT_BANK = Path(__file__).with_name("cub112_concept_bank.csv")
PREPARED_FILES = ("manifest.csv", "concepts.csv", "classes.csv", "concept_labels.npz", "protocol.json")
CUB_ARCHIVE = "CUB_200_2011.tgz"


@dataclass
class CUBMetadata:
    manifest: pd.DataFrame
    concepts: pd.DataFrame
    classes: pd.DataFrame
    labels: dict
    protocol: dict
    data_id: str

    def split(self, name):
        rows = self.manifest["split"].to_numpy() == name
        return {
            "image_id": self.manifest.loc[rows, "image_id"].to_numpy(dtype=np.int32),
            "y": self.manifest.loc[rows, "y"].to_numpy(dtype=np.int64),
            "c": self.labels["c"][rows],
            "c_image": self.labels["c_image"][rows],
            "visible": self.labels["certainty"][rows] != 1,
        }


def _raw_cub(root):
    for candidate in (root, root / "CUB_200_2011"):
        if (candidate / "images.txt").is_file() and (candidate / "attributes/image_attribute_labels.txt").is_file():
            return candidate
    raise FileNotFoundError(f"Cần thư mục CUB đủ images.txt và attributes/image_attribute_labels.txt trong {root}.")


def local_cub_root(project, existing_root=None, cache_dir="/content/cub200_cache"):
    if existing_root is not None:
        return _raw_cub(Path(existing_root))

    archive = Path(project) / "data/raw" / CUB_ARCHIVE
    if not archive.is_file():
        raise FileNotFoundError(f"Đặt {CUB_ARCHIVE} vào {archive.parent} hoặc điền CUB_ROOT trong notebook.")
    stat = archive.stat()
    archive_key = fingerprint({"path": str(archive), "size": stat.st_size, "modified_ns": stat.st_mtime_ns})[:12]
    cache = Path(cache_dir)
    extracted = cache / f"CUB_200_2011_{archive_key}"
    if extracted.exists():
        return _raw_cub(extracted)

    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as directory:
        staging = Path(directory)
        local_archive = staging / CUB_ARCHIVE
        print("Chép archive từ Drive sang thư mục local của runtime ...", flush=True)
        shutil.copyfile(archive, local_archive)
        unpack = staging / "dataset"
        unpack.mkdir()
        with tarfile.open(local_archive, "r:gz") as tar:
            tar.extractall(unpack, filter="data")
        root = _raw_cub(unpack)
        root.rename(extracted)
    return extracted


def _read_prepared(directory, config):
    if not all((directory / name).is_file() for name in PREPARED_FILES):
        raise FileNotFoundError("Chạy Prepare_CUB200_Data.ipynb để tạo đủ metadata.")
    protocol = read_json(directory / "protocol.json")
    if (protocol["split_seed"] != config["data"]["split_seed"]
            or protocol["val_fraction_of_official_train"] != config["data"]["val_fraction"]):
        raise ValueError("Split trong data/prepared khác experiment_config.json. Dùng cấu hình split tương ứng hoặc thư mục dự án khác.")

    manifest = pd.read_csv(directory / "manifest.csv")
    concepts = pd.read_csv(directory / "concepts.csv")
    classes = pd.read_csv(directory / "classes.csv")
    labels = read_npz(directory / "concept_labels.npz")
    hashes = {name: sha256_file(directory / name) for name in ("manifest.csv", "concepts.csv", "classes.csv")}
    if hashes["manifest.csv"] != protocol["manifest_sha256"] or hashes["concepts.csv"] != protocol["concepts_sha256"]:
        raise ValueError("Manifest hoặc thứ tự concept khác protocol.json.")
    if (not manifest["image_id"].is_unique
            or manifest["split"].value_counts().to_dict() != protocol["split_counts"]
            or not np.array_equal(manifest["image_id"], labels["image_id"])
            or not np.array_equal(concepts["attribute_id"], labels["attribute_id"])
            or not np.array_equal(concepts["column"], np.arange(len(concepts)))
            or not np.array_equal(classes["y"], np.arange(len(classes)))):
        raise ValueError("Manifest, lớp, thứ tự concept hoặc ID trong ma trận nhãn không khớp.")
    expected_shape = (len(manifest), len(concepts))
    if any(labels[key].shape != expected_shape for key in ("c", "c_image", "certainty")):
        raise ValueError("Ma trận nhãn concept sai kích thước.")
    if (labels["class_concepts"].shape != (len(classes), len(concepts))
            or not np.array_equal(labels["c"], labels["class_concepts"][manifest["y"].to_numpy()])):
        raise ValueError("Nhãn concept theo loài không khớp ma trận nhãn.")
    hashes["labels"] = {
        key: hashlib.sha256(np.ascontiguousarray(labels[key], dtype=np.uint8)).hexdigest()
        for key in ("c", "c_image", "certainty")
    }
    data_id = fingerprint(hashes)
    return CUBMetadata(manifest, concepts, classes, labels, protocol, data_id)


def load_prepared(project, config):
    return _read_prepared(Path(project) / "data/prepared", config)


def prepare_cub(project, config, existing_root=None, prepared_zip=None, cache_dir="/content/cub200_cache"):
    project = Path(project)
    output = project / "data/prepared"
    if all((output / name).is_file() for name in PREPARED_FILES):
        data = load_prepared(project, config)
        print(f"Dùng lại metadata hợp lệ trong {output}")
        return data

    output.mkdir(parents=True, exist_ok=True)
    if prepared_zip is not None:
        # Validate the imported metadata before publishing it to Drive.
        with TemporaryDirectory() as staging, ZipFile(prepared_zip) as package:
            stage = Path(staging)
            for name in PREPARED_FILES:
                (stage / name).write_bytes(package.read(name))
            data = _read_prepared(stage, config)
            expected = pd.read_csv(CONCEPT_BANK)["attribute_id"].to_numpy()
            if not np.array_equal(data.concepts["attribute_id"], expected):
                raise ValueError("ZIP cần dùng đúng thứ tự 112 concept của Koh et al.")
            for name in PREPARED_FILES:
                with atomic_output(output / name) as temporary:
                    shutil.copyfile(stage / name, temporary)
        print(f"Đã nhập metadata từ {Path(prepared_zip).name}")
        return data

    root = local_cub_root(project, existing_root, cache_dir)
    concepts = pd.read_csv(CONCEPT_BANK)
    val_fraction, seed = config["data"]["val_fraction"], config["data"]["split_seed"]
    manifest = make_manifest(root, val_fraction, seed)
    classes = read_id_map(root / "classes.txt", ["class_id", "class_name"]).sort_index().reset_index()
    classes.insert(0, "y", classes["class_id"] - 1)

    ids = manifest["image_id"].to_numpy(dtype=np.int32)
    y = manifest["y"].to_numpy(dtype=np.int64)
    attribute_ids = concepts["attribute_id"].to_numpy(dtype=np.int16)
    c_image, certainty = read_concept_annotations(root, ids, attribute_ids.tolist())
    class_concepts = aggregate_class_concepts(y, manifest["split"].to_numpy(), c_image, certainty)
    missing = [name for name in manifest["relative_path"] if not (root / "images" / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu {len(missing)} ảnh CUB. Ví dụ {missing[:3]}")

    for table, name in ((manifest, "manifest.csv"), (classes, "classes.csv"), (concepts, "concepts.csv")):
        with atomic_output(output / name) as temporary:
            table.to_csv(temporary, index=False)
    save_npz(output / "concept_labels.npz", image_id=ids, attribute_id=attribute_ids, c=class_concepts[y],
             c_image=c_image, certainty=certainty, class_concepts=class_concepts)
    protocol = {
        "dataset": "CUB-200-2011",
        "split_seed": seed,
        "val_fraction_of_official_train": val_fraction,
        "split_counts": manifest["split"].value_counts().to_dict(),
        "n_classes": len(classes),
        "n_concepts": len(concepts),
        "concept_labels": {
            "c": "class-level binary targets estimated from the fitting train split",
            "c_image": "original binary annotations per image",
            "certainty": "original CUB certainty codes; 1 means not visible",
        },
        "class_voting": "Ignore negatives with certainty 1. For ties, choose 1 as in Koh et al.",
        "image_size": 224,
        "manifest_sha256": sha256_file(output / "manifest.csv"),
        "concepts_sha256": sha256_file(output / "concepts.csv"),
    }
    save_json(output / "protocol.json", protocol)
    return load_prepared(project, config)


def feature_recipe(metadata, config):
    return {
        "data_id": metadata.data_id,
        "backbone": config["features"]["backbone"],
        "weights": config["features"]["weights"],
        "transform": "torchvision weights.transforms() fixed on all splits",
        "pooling": "resnet avgpool before fc",
        "backbone_training": "frozen",
    }


def feature_directory(project, metadata, config):
    recipe = feature_recipe(metadata, config)
    feature_id = fingerprint(recipe)
    return Path(project) / "features/resnet50_frozen" / feature_id[:12], feature_id, recipe


def _read_feature_split(path, ids, feature_id):
    arrays = read_npz(path)
    x = arrays["features"]
    if (arrays["feature_id"].item() != feature_id or not np.array_equal(ids, arrays["image_id"])
            or x.ndim != 2 or x.shape[0] != len(ids) or not np.isfinite(x).all()):
        raise ValueError(f"Cache feature không khớp image_id hoặc cấu hình trong {path}.")
    return x.astype(np.float32, copy=False)


def load_features(project, metadata, config):
    directory, feature_id, _ = feature_directory(project, metadata, config)
    if not (directory / "feature_protocol.json").is_file():
        raise FileNotFoundError("Chạy Extract_ResNet50_Features.ipynb trước khi huấn luyện.")
    spec = read_json(directory / "feature_protocol.json")
    if spec["feature_id"] != feature_id:
        raise ValueError("Cấu hình cache đặc trưng không khớp.")
    features = {
        split: _read_feature_split(directory / f"features_{split}.npz", metadata.split(split)["image_id"], feature_id)
        for split in SPLITS
    }
    if any(matrix.shape[1] != spec["feature_dim"] for matrix in features.values()):
        raise ValueError("Kích thước feature khác nhau giữa cache và feature_protocol.json.")
    return features


def extract_features(project, config, existing_root=None, cache_dir="/content/cub200_cache"):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import __version__ as torchvision_version
    from torchvision.models import ResNet50_Weights, resnet50

    from cub_data import CUBConceptDataset

    project = Path(project)
    metadata = load_prepared(project, config)
    directory, feature_id, recipe = feature_directory(project, metadata, config)
    directory.mkdir(parents=True, exist_ok=True)
    missing = []
    for split in SPLITS:
        path = directory / f"features_{split}.npz"
        if path.is_file():
            x = _read_feature_split(path, metadata.split(split)["image_id"], feature_id)
            if x.shape[1] != 2048:
                raise ValueError(f"ResNet-50 cần 2048 đặc trưng ở {path}.")
            print(f"{split}: dùng lại {x.shape}")
        else:
            missing.append(split)

    if missing:
        root = local_cub_root(project, existing_root, cache_dir)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = ResNet50_Weights[config["features"]["weights"]]
        model = resnet50(weights=weights)
        model.fc = nn.Identity()
        model.requires_grad_(False).eval().to(device)

        print(f"Trích ResNet-50 trên {device}", flush=True)
        for split in missing:
            dataset = CUBConceptDataset(root, project / "data/prepared", split, transform=weights.transforms())
            loader = DataLoader(dataset, batch_size=config["features"]["batch_size"], shuffle=False,
                                num_workers=config["features"]["workers"], pin_memory=(device.type == "cuda"))
            features, ids = [], []
            with torch.inference_mode():
                for batch_index, batch in enumerate(loader, start=1):
                    features.append(model(batch["image"].to(device, non_blocking=True)).cpu().float().numpy())
                    ids.append(batch["image_id"].numpy())
                    if batch_index == len(loader) or batch_index % 25 == 0:
                        print(f"{split}: {batch_index}/{len(loader)} batches", flush=True)
            x, image_ids = np.concatenate(features), np.concatenate(ids)
            if not np.array_equal(image_ids, metadata.split(split)["image_id"]) or x.shape != (len(dataset), 2048):
                raise ValueError("Đặc trưng vừa trích sai thứ tự ảnh hoặc kích thước.")
            if not np.isfinite(x).all():
                raise ValueError(f"Đặc trưng {split} chứa NaN hoặc Inf.")
            save_npz(directory / f"features_{split}.npz", feature_id=np.array(feature_id), image_id=image_ids, features=x)
            print(f"{split}: lưu {x.shape} → {directory}")

    protocol_path = directory / "feature_protocol.json"
    if missing or not protocol_path.is_file():
        save_json(protocol_path, {**recipe, "feature_id": feature_id, "feature_dim": 2048,
                                  "torchvision": torchvision_version})
    return directory
