"""Common file operations and experiment settings."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


SPLITS = ("train", "val", "test")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_config(root):
    root = Path(root)
    config_path = root / "experiment_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Thiếu {config_path}. Giải nén cả bộ notebook vào thư mục dự án.")
    config = read_json(config_path)
    profile = config["active_profile"]
    if profile not in config["profiles"]:
        raise ValueError("active_profile phải là một mục có trong profiles.")
    return config


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fingerprint(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


@contextmanager
def atomic_output(path):
    """Publish the new file after it has been written successfully."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}_", suffix=path.suffix, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, data):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def save_npz(path, **columns):
    with atomic_output(path) as temporary:
        np.savez(temporary, **columns)


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
