"""Train and resume the black-box and CBM heads with a shared frozen backbone."""

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from cbm_io import SPLITS, atomic_output, fingerprint, read_json, read_npz, save_json, save_npz
from cub_pipeline import feature_directory, load_features, load_prepared


MODEL_PROTOCOL = "frozen_resnet50_linear_heads_sigmoid_v1"
CONCEPT_DEPENDENTS = ("independent", "sequential", "concept_count_ablation")


class JointCBM(nn.Module):
    def __init__(self, n_features, n_concepts, n_classes):
        super().__init__()
        self.concept_head = nn.Linear(n_features, n_concepts)
        self.label_head = nn.Linear(n_concepts, n_classes)

    def forward(self, x):
        concept_logits = self.concept_head(x)
        return self.label_head(concept_logits.sigmoid()), concept_logits


def make_run(project, metadata, config, model, seed, joint_lambda=None, concept_columns=None):
    profile = config["active_profile"]
    profile_config = config["profiles"][profile]
    epochs_key = "sequential" if model == "concept_count_ablation" else model
    directory, feature_id, _ = feature_directory(project, metadata, config)
    feature_protocol_path = directory / "feature_protocol.json"
    if not feature_protocol_path.is_file():
        raise FileNotFoundError("Chạy Extract_ResNet50_Features.ipynb để chuẩn bị cache.")
    feature_protocol = read_json(feature_protocol_path)
    if feature_protocol["feature_id"] != feature_id:
        raise ValueError("Cache không khớp cấu hình đặc trưng.")

    spec = {
        "model_protocol": MODEL_PROTOCOL,
        "model": model,
        "profile": profile,
        "seed": int(seed),
        "data_id": metadata.data_id,
        "feature_id": feature_id,
        "feature_dim": feature_protocol["feature_dim"],
        "epochs": int(profile_config["epochs"][epochs_key]),
        "training": config["training"],
        "n_classes": int(len(metadata.classes)),
        "n_concepts": int(len(metadata.concepts)),
        "concept_loss": "binary_cross_entropy_with_logits_mean",
        "task_loss": "cross_entropy_mean",
        "validation_selection": "loss" if model == "concept_predictor" else "task_top1",
    }
    run_dir = Path(project) / "runs" / profile / model
    if model == "joint":
        spec["lambda"] = float(joint_lambda)
        value = format(joint_lambda, "g").replace(".", "p")
        run_dir = run_dir / f"lambda_{value}"
    if model == "concept_count_ablation":
        spec["concept_columns"] = [int(value) for value in concept_columns]
        run_dir = run_dir / f"concepts_{len(concept_columns)}"
    if model in CONCEPT_DEPENDENTS:
        _, source_spec = make_run(project, metadata, config, "concept_predictor", seed)
        spec["concept_predictor_signature"] = source_spec["signature"]
    spec["signature"] = fingerprint(spec)
    return run_dir / f"seed_{seed}" / spec["signature"][:12], spec


def completed_run(directory, spec):
    path = directory / "result.json"
    if not path.is_file():
        return None
    result = read_json(path)
    if result["signature"] != spec["signature"]:
        raise ValueError(f"Kết quả không khớp cấu hình: {directory}")
    files = ["best.pt", "history.csv", *(f"predictions_{split}.npz" for split in SPLITS)]
    if spec["model"] not in {"blackbox", "concept_predictor"}:
        files.append("label_head.npz")
    if not all((directory / name).is_file() for name in files):
        raise FileNotFoundError(f"Kết quả thiếu file ở {directory}. Kiểm tra thư mục lượt chạy.")
    return result


def read_predictions(path, target_split, spec, split):
    predictions = read_npz(path)
    if (predictions["run_signature"].item() != spec["signature"]
            or predictions["split"].item() != split
            or not np.array_equal(predictions["image_id"], target_split["image_id"])
            or not np.array_equal(predictions["y_true"], target_split["y"])):
        raise ValueError(f"File dự đoán không khớp split, nhãn hoặc model ở {path}.")
    rows = len(target_split["image_id"])
    if spec["model"] != "concept_predictor":
        logits = predictions["task_logits"]
        if (logits.shape != (rows, spec["n_classes"])
                or not np.isfinite(logits).all()
                or not np.array_equal(predictions["y_pred"], logits.argmax(axis=1))):
            raise ValueError(f"Dự đoán loài sai kích thước hoặc giá trị trong {path}.")
    if spec["model"] != "blackbox":
        shape = (rows, spec["n_concepts"])
        if (any(predictions[key].shape != shape or not np.isfinite(predictions[key]).all()
                for key in ("concept_logits", "concept_scores"))
                or ((predictions["concept_scores"] < 0) | (predictions["concept_scores"] > 1)).any()):
            raise ValueError(f"Điểm concept sai kích thước hoặc giá trị trong {path}.")
    return predictions


def _source_concepts(project, metadata, config, seed, targets):
    source_dir, spec = make_run(project, metadata, config, "concept_predictor", seed)
    if completed_run(source_dir, spec) is None:
        raise FileNotFoundError(f"Chạy Train_Concept_Predictor.ipynb cho seed {seed} và profile hiện tại.")
    return {
        split: read_predictions(source_dir / f"predictions_{split}.npz", targets[split], spec, split)
        for split in SPLITS
    }


def _forward(model, name, x):
    if name == "joint":
        return model(x)
    if name == "concept_predictor":
        return None, model(x)
    return model(x), None


def _loss(task_logits, concept_logits, y, c, spec):
    if task_logits is None:
        return F.binary_cross_entropy_with_logits(concept_logits, c)
    loss = F.cross_entropy(task_logits, y)
    if concept_logits is not None:
        loss = loss + spec["lambda"] * F.binary_cross_entropy_with_logits(concept_logits, c)
    return loss


def _evaluate_split(model, spec, x, y, c):
    task_outputs, concept_outputs = [], []
    total_loss = 0.0
    batch_size = spec["training"]["batch_size"]
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            rows = slice(start, start + batch_size)
            task_logits, concept_logits = _forward(model, spec["model"], x[rows])
            total_loss += _loss(task_logits, concept_logits, y[rows], c[rows], spec).item() * len(x[rows])
            if task_logits is not None:
                task_outputs.append(task_logits.cpu())
            if concept_logits is not None:
                concept_outputs.append(concept_logits.cpu())
    scores = {"loss": total_loss / len(x)}
    predictions = {}
    if task_outputs:
        logits = torch.cat(task_outputs).numpy()
        predictions["task_logits"] = logits
        predictions["y_pred"] = logits.argmax(axis=1)
        scores["top1"] = float(np.mean(predictions["y_pred"] == y.cpu().numpy()))
    if concept_outputs:
        logits = torch.cat(concept_outputs)
        predictions["concept_logits"] = logits.numpy()
        predictions["concept_scores"] = logits.sigmoid().numpy()
    return scores, predictions


def _save_checkpoint(path, payload):
    with atomic_output(path) as temporary:
        torch.save(payload, temporary)


def _cpu_weights(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _run_one(project, metadata, config, model_name, seed, features=None, joint_lambda=None, concept_columns=None):
    directory, spec = make_run(project, metadata, config, model_name, seed, joint_lambda, concept_columns)
    existing = completed_run(directory, spec)
    if existing is not None:
        print(f"Dùng lại {model_name}, seed {seed} → {directory}")
        return existing

    targets = {split: metadata.split(split) for split in SPLITS}
    source = None
    if model_name in CONCEPT_DEPENDENTS:
        source = _source_concepts(project, metadata, config, seed, targets)
        inputs = {split: source[split]["concept_scores"] for split in SPLITS}
        if model_name == "independent":
            inputs["train"] = targets["train"]["c"]
        if concept_columns is not None:
            inputs = {split: value[:, concept_columns] for split, value in inputs.items()}
    else:
        inputs = features

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_in = inputs["train"].shape[1]
    if model_name == "joint":
        model = JointCBM(n_in, spec["n_concepts"], spec["n_classes"])
    else:
        n_out = spec["n_concepts"] if model_name == "concept_predictor" else spec["n_classes"]
        model = nn.Linear(n_in, n_out)
    model.to(device)

    x = {split: torch.tensor(inputs[split], dtype=torch.float32, device=device) for split in SPLITS}
    y = {split: torch.tensor(targets[split]["y"], dtype=torch.long, device=device) for split in SPLITS}
    c = {split: torch.tensor(targets[split]["c"], dtype=torch.float32, device=device) for split in SPLITS}
    options = spec["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"])
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / "config.json", spec)

    start_epoch = 1
    best_epoch = 0
    best_score = None
    best_state = None
    history = []
    previous_seconds = 0.0
    last_path = directory / "last.pt"
    if last_path.is_file():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        if checkpoint["signature"] != spec["signature"]:
            raise ValueError(f"Checkpoint không khớp cấu hình trong {last_path}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        best_epoch = checkpoint["best_epoch"]
        best_score = tuple(checkpoint["best_score"])
        best_state = checkpoint["best_model"]
        history = checkpoint["history"]
        previous_seconds = checkpoint["training_seconds"]
        if checkpoint["training_finished"]:
            start_epoch = spec["epochs"] + 1
        print(f"Tiếp tục {model_name}, seed {seed}, epoch kế tiếp {start_epoch}")

    timer = time.perf_counter()
    for epoch in range(start_epoch, spec["epochs"] + 1):
        model.train()
        generator = torch.Generator().manual_seed(seed + epoch * 1009)
        order = torch.randperm(len(x["train"]), generator=generator).to(device)
        total = 0.0
        for rows in order.split(options["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            task_logits, concept_logits = _forward(model, model_name, x["train"][rows])
            loss = _loss(task_logits, concept_logits, y["train"][rows], c["train"][rows], spec)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss chứa NaN hoặc Inf ở {model_name}, seed {seed}, epoch {epoch}.")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)

        val, _ = _evaluate_split(model, spec, x["val"], y["val"], c["val"])
        score = (-val["loss"],) if model_name == "concept_predictor" else (val["top1"], -val["loss"])
        if best_score is None or score > best_score:
            best_score, best_epoch, best_state = score, epoch, _cpu_weights(model)
        history.append({"epoch": epoch, "train_loss": total / len(order),
                        "val_loss": val["loss"], "val_top1": val.get("top1")})
        finished = epoch == spec["epochs"] or epoch - best_epoch >= options["early_stopping_patience"]
        if epoch % options["checkpoint_every"] == 0 or epoch == 1 or finished:
            _save_checkpoint(last_path, {
                "signature": spec["signature"], "epoch": epoch, "model": _cpu_weights(model),
                "optimizer": optimizer.state_dict(), "best_epoch": best_epoch,
                "best_score": list(best_score), "best_model": best_state, "history": history,
                "training_seconds": previous_seconds + time.perf_counter() - timer,
                "training_finished": finished,
            })
            metric = f"val top-1 {val['top1']:.4f}" if "top1" in val else f"val BCE {val['loss']:.4f}"
            print(f"{model_name}, seed {seed}, epoch {epoch}: train loss {total / len(order):.4f} | {metric}",
                  flush=True)
        if finished:
            break

    if best_state is None:
        raise RuntimeError("Không có checkpoint validation hợp lệ.")
    model.load_state_dict(best_state)
    _save_checkpoint(directory / "best.pt", {"config": spec, "model": best_state, "best_epoch": best_epoch})
    with atomic_output(directory / "history.csv") as temporary:
        pd.DataFrame(history).to_csv(temporary, index=False)
    if model_name in {"independent", "sequential", "joint", "concept_count_ablation"}:
        head = model.label_head if model_name == "joint" else model
        save_npz(directory / "label_head.npz", run_signature=np.array(spec["signature"]),
                 weight=head.weight.detach().cpu().numpy(), bias=head.bias.detach().cpu().numpy())

    all_scores = {}
    for split in SPLITS:
        scores, predictions = _evaluate_split(model, spec, x[split], y[split], c[split])
        if source is not None:
            predictions["concept_logits"] = source[split]["concept_logits"]
            predictions["concept_scores"] = source[split]["concept_scores"]
        save_npz(
            directory / f"predictions_{split}.npz",
            **predictions, image_id=targets[split]["image_id"], y_true=targets[split]["y"],
            run_signature=np.array(spec["signature"]), split=np.array(split),
        )
        all_scores[split] = scores
    result = {
        **spec, "best_epoch": best_epoch, "epochs_ran": len(history),
        "training_seconds": previous_seconds + time.perf_counter() - timer,
        "device": str(device), "torch_version": str(torch.__version__),
        "scores": all_scores,
        "run_directory": str(directory.relative_to(project)),
    }
    save_json(directory / "result.json", result)
    print(f"Hoàn tất → {directory}")
    return result


def train_model(project, config, model_name):
    metadata = load_prepared(project, config)
    profile = config["profiles"][config["active_profile"]]
    features = None
    if model_name not in CONCEPT_DEPENDENTS:
        features = load_features(project, metadata, config)
    results = []
    for seed in profile["seeds"]:
        lambdas = profile["joint_lambdas"] if model_name == "joint" else [None]
        for joint_lambda in lambdas:
            results.append(_run_one(project, metadata, config, model_name, seed, features, joint_lambda))
    return pd.DataFrame([
        {"model": item["model"], "seed": item["seed"], "lambda": item.get("lambda"),
         "best_epoch": item["best_epoch"], "val_top1": item["scores"]["val"].get("top1"),
         "test_top1": item["scores"]["test"].get("top1"), "val_loss": item["scores"]["val"]["loss"],
         "run_directory": item["run_directory"]}
        for item in results
    ])


def ablation_settings(metadata, config):
    options = config["evaluation"]
    widths = options["ablation_widths"]
    if widths[0] != len(metadata.concepts) or any(width < 1 or width > len(metadata.concepts) for width in widths):
        raise ValueError("ablation_widths cần bắt đầu bằng số concept đầy đủ và các số hợp lệ.")
    permutation = np.random.default_rng(options["ablation_seed"]).permutation(len(metadata.concepts))
    return {width: sorted(permutation[:width].tolist()) for width in widths}


def train_ablation(project, config):
    metadata = load_prepared(project, config)
    profile = config["profiles"][config["active_profile"]]
    widths = ablation_settings(metadata, config)
    records = []
    for seed in profile["seeds"]:
        full_dir, full_spec = make_run(project, metadata, config, "sequential", seed)
        full = completed_run(full_dir, full_spec)
        if full is None:
            raise FileNotFoundError(f"Chạy Train_Sequential_CBM.ipynb cho seed {seed} trước ablation.")
        records.append({"seed": seed, "n_concepts": len(metadata.concepts), "test_top1": full["scores"]["test"]["top1"]})
        for width, concept_columns in widths.items():
            if width == len(metadata.concepts):
                continue
            result = _run_one(project, metadata, config, "concept_count_ablation", seed,
                              concept_columns=concept_columns)
            records.append({"seed": seed, "n_concepts": width, "test_top1": result["scores"]["test"]["top1"]})
    return pd.DataFrame(records)
