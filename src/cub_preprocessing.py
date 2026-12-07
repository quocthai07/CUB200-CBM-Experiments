"""CUB-200-2011 metadata parsing and training-only majority voting."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def read_id_map(path, columns):
    return pd.read_csv(path, sep=r"\s+", header=None, names=columns).set_index(
        columns[0], verify_integrity=True
    )


def make_manifest(root, val_fraction, seed):
    images = read_id_map(root / "images.txt", ["image_id", "relative_path"])
    labels = read_id_map(root / "image_class_labels.txt", ["image_id", "class_id"])
    official_split = read_id_map(root / "train_test_split.txt", ["image_id", "is_train"])
    if set(images.index) != set(labels.index) or set(images.index) != set(official_split.index):
        raise ValueError("Danh sách image_id trong ba file metadata của CUB không khớp.")

    manifest = images.join(labels).join(official_split).sort_index().reset_index()
    if manifest["is_train"].value_counts().to_dict() != {1: 5994, 0: 5794}:
        raise ValueError("CUB đầy đủ cần đúng 5.994 ảnh train chính thức và 5.794 ảnh test.")
    if set(manifest["class_id"]) != set(range(1, 201)):
        raise ValueError("CUB đầy đủ cần nhãn class_id từ 1 đến 200.")

    manifest["y"] = manifest["class_id"] - 1
    manifest["split"] = "test"
    official_train_rows = np.flatnonzero(manifest["is_train"].to_numpy() == 1)
    train_rows, val_rows = train_test_split(
        official_train_rows, test_size=val_fraction, random_state=seed,
        stratify=manifest.loc[official_train_rows, "y"],
    )
    manifest.loc[train_rows, "split"] = "train"
    manifest.loc[val_rows, "split"] = "val"
    return manifest[["image_id", "relative_path", "class_id", "y", "split"]]


def read_concept_annotations(root, image_ids, concept_ids):
    annotations = pd.read_csv(
        root / "attributes" / "image_attribute_labels.txt",
        sep=r"\s+", header=None, usecols=[0, 1, 2, 3],
        names=["image_id", "attribute_id", "is_present", "certainty"],
        dtype={"image_id": "int32", "attribute_id": "int16", "is_present": "int16", "certainty": "int16"},
    )
    selected = annotations.loc[annotations["attribute_id"].isin(concept_ids)]
    if not selected["is_present"].isin([0, 1]).all() or not selected["certainty"].isin([1, 2, 3, 4]).all():
        raise ValueError("File thuộc tính có is_present hoặc certainty ngoài miền của CUB.")

    indexed = selected.set_index(["image_id", "attribute_id"], verify_integrity=True)
    expected = pd.MultiIndex.from_product([image_ids, concept_ids], names=["image_id", "attribute_id"])
    if len(indexed) != len(expected) or not indexed.index.isin(expected).all():
        raise ValueError("File thuộc tính thiếu ảnh hoặc thiếu cặp image_id–attribute_id của 112 concept.")
    aligned = indexed.reindex(expected)
    shape = (len(image_ids), len(concept_ids))
    return (
        aligned["is_present"].to_numpy(dtype=np.uint8).reshape(shape),
        aligned["certainty"].to_numpy(dtype=np.uint8).reshape(shape),
    )


def aggregate_class_concepts(y, split, c_image, certainty):
    train_rows = split == "train"
    train_c = c_image[train_rows]
    train_certainty = certainty[train_rows]
    positives = np.zeros((200, c_image.shape[1]), dtype=np.int32)
    negatives = np.zeros_like(positives)
    np.add.at(positives, y[train_rows], train_c == 1)
    np.add.at(negatives, y[train_rows], (train_c == 0) & (train_certainty != 1))
    # Quy tắc majority voting trong mã của Koh et al. Khi hòa, chọn 1.
    return (positives >= negatives).astype(np.uint8)
