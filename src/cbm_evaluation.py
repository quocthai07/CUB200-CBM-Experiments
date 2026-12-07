"""Evaluate persisted CUB CBM runs and package usable tables for the report."""

import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from cbm_io import atomic_output, fingerprint, read_npz, save_json
from cbm_training import ablation_settings, completed_run, make_run, read_predictions
from cub_pipeline import feature_directory, load_prepared


DISPLAY_NAMES = {"blackbox": "Black-box", "independent": "Independent", "sequential": "Sequential"}


def _expected_runs(project, metadata, config):
    profile = config["profiles"][config["active_profile"]]
    for model, name in DISPLAY_NAMES.items():
        for seed in profile["seeds"]:
            yield name, *make_run(project, metadata, config, model, seed)
    for joint_lambda in profile["joint_lambdas"]:
        for seed in profile["seeds"]:
            yield f"Joint λ={joint_lambda:g}", *make_run(project, metadata, config, "joint", seed, joint_lambda)


def _concept_metrics(hard, target, include):
    valid = include.sum(axis=0) > 0
    correct = ((hard == target) & include).sum(axis=0)
    true_positives = (hard & target & include).sum(axis=0)
    denominator = ((hard | target) & include).sum(axis=0) + true_positives
    per_attribute_acc = np.divide(correct, include.sum(axis=0), out=np.zeros(len(correct)), where=valid)
    f1 = np.divide(2 * true_positives, denominator, out=np.zeros(len(correct)), where=denominator > 0)
    return 100 * per_attribute_acc[valid].mean(), 100 * f1[valid].mean(), int(valid.sum())


def _intervention_orders(concepts, options):
    groups = {name: group["column"].to_numpy() for name, group in concepts.groupby("group", sort=False)}
    rng = np.random.default_rng(options["intervention_seed"])
    orders = [rng.permutation(list(groups)).tolist() for _ in range(options["intervention_repeats"])]
    return groups, orders


def _intervention_curve(base_logits, soft, head, test, groups, orders, step):
    # CUB convention in Koh et al. for selected groups. An unobservable attribute is set to 0.
    replacement = np.where(test["visible"], test["c"], 0).astype(np.float32)
    delta = replacement - soft
    y = test["y"]
    points = sorted(set(range(0, len(groups) + 1, step)) | {len(groups)})
    accuracy = np.empty((len(orders), len(points)), dtype=np.float64)
    for repeat, order in enumerate(orders):
        logits = base_logits.copy()
        accuracy[repeat, 0] = 100 * np.mean(logits.argmax(axis=1) == y)
        for index, end in enumerate(points[1:], start=1):
            start = points[index - 1]
            columns = np.concatenate([groups[group] for group in order[start:end]])
            logits += delta[:, columns] @ head["weight"][:, columns].T
            accuracy[repeat, index] = 100 * np.mean(logits.argmax(axis=1) == y)
    return pd.DataFrame({"groups_intervened": points, "top1_pct": accuracy.mean(axis=0),
                         "gain_pp": accuracy.mean(axis=0) - accuracy[:, 0].mean()})


def _aggregate(frame, group, metrics):
    columns = list(group)
    specs = {"n_seeds": ("seed", "nunique")}
    for metric in metrics:
        specs[f"{metric}_mean"] = (metric, "mean")
        specs[f"{metric}_std"] = (metric, "std")
    if frame.empty:
        return pd.DataFrame(columns=[*columns, *specs])
    return frame.groupby(columns, sort=False, dropna=False).agg(**specs).reset_index()


def _save_table(directory, name, frame, files):
    path = directory / f"{name}.csv"
    with atomic_output(path) as temporary:
        frame.to_csv(temporary, index=False, float_format="%.6f")
    files.append(path)


def _save_figure(figure, directory, name, files):
    path = directory / f"{name}.png"
    with atomic_output(path) as temporary:
        figure.savefig(temporary, dpi=180, bbox_inches="tight")
    plt.close(figure)
    files.append(path)


def _figures(directory, files, task_summary, intervention_summary, gap_summary):
    if not task_summary.empty:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        positions = np.arange(len(task_summary))
        ax.bar(positions, task_summary["top1_pct_mean"], color="#2563a5",
               yerr=task_summary["top1_pct_std"].fillna(0), capsize=3)
        ax.set_xticks(positions, task_summary["model"], rotation=18, ha="right")
        ax.set_ylabel("Test top-1 (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.2)
        _save_figure(fig, directory, "task_accuracy_comparison", files)

    if not intervention_summary.empty:
        fig, ax = plt.subplots(figsize=(7.4, 4.6))
        for model, group in intervention_summary.groupby("model", sort=False):
            group = group.sort_values("groups_intervened")
            ax.plot(group["groups_intervened"], group["top1_pct_mean"], label=model, marker="o", ms=3)
        ax.set_xlabel("Number of concept groups corrected")
        ax.set_ylabel("Test top-1 (%)")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
        _save_figure(fig, directory, "intervention_curve", files)

    if not gap_summary.empty:
        fig, ax = plt.subplots(figsize=(7.2, 4.5))
        ax.scatter(gap_summary["gap_pp_mean"], gap_summary["soft_top1_pct_mean"], color="#2563a5")
        for row in gap_summary.itertuples():
            ax.annotate(row.model, (row.gap_pp_mean, row.soft_top1_pct_mean),
                        xytext=(5, 4), textcoords="offset points")
        ax.margins(x=0.18, y=0.16)
        ax.set_xlabel("Soft–hard accuracy gap (percentage points)")
        ax.set_ylabel("Soft test top-1 (%)")
        ax.grid(alpha=0.2)
        _save_figure(fig, directory, "accuracy_vs_soft_hard_gap", files)


def _ablation_table(project, metadata, config, sequential, test):
    rows = []
    widths = ablation_settings(metadata, config)
    for seed, result in sequential.items():
        rows.append({"seed": seed, "n_concepts": len(metadata.concepts), "top1_pct": result})
        for width, columns in widths.items():
            if width == len(metadata.concepts):
                continue
            directory, spec = make_run(project, metadata, config, "concept_count_ablation", seed, concept_columns=columns)
            if completed_run(directory, spec) is not None:
                pred = read_predictions(directory / "predictions_test.npz", test, spec, "test")
                rows.append({"seed": seed, "n_concepts": width, "top1_pct": 100 * np.mean(pred["y_pred"] == test["y"])})
    return pd.DataFrame(rows, columns=["seed", "n_concepts", "top1_pct"])


def _examples(candidate, metadata, test):
    if candidate is None:
        return pd.DataFrame()
    name, seed, pred, scores, weight = candidate
    correct = pred == test["y"]
    names = metadata.classes["class_name"].to_numpy()
    concepts = metadata.concepts["name"].to_numpy()
    records = []
    rng = np.random.default_rng(42)
    relative_paths = metadata.manifest.loc[metadata.manifest["split"] == "test", "relative_path"].to_numpy()
    for outcome, count in ((True, 3), (False, 2)):
        available = np.flatnonzero(correct == outcome)
        for row in rng.choice(available, size=min(count, len(available)), replace=False):
            contribution = scores[row] * weight[pred[row]]
            columns = np.argsort(-np.abs(contribution))[:5]
            for rank, column in enumerate(columns, start=1):
                records.append({
                    "model": name, "seed": seed, "image_id": int(test["image_id"][row]), "relative_path": relative_paths[row],
                    "true_species": names[test["y"][row]], "predicted_species": names[pred[row]], "correct": bool(outcome),
                    "rank": rank, "concept": concepts[column], "score": float(scores[row, column]),
                    "concept_in_image": int(test["c_image"][row, column]), "visible": bool(test["visible"][row, column]),
                    "logit_contribution": float(contribution[column]),
                })
    return pd.DataFrame(records)


def compare_models(project, config):
    project = Path(project)
    metadata = load_prepared(project, config)
    test = metadata.split("test")
    profile = config["active_profile"]
    options = config["evaluation"]
    threshold = options["hard_threshold"]
    expected = list(_expected_runs(project, metadata, config))
    groups, orders = _intervention_orders(metadata.concepts, options)
    task_rows, concept_rows, gap_rows, curves, status, details = [], [], [], [], [], []
    predictions_by_model = {}
    sequential = {}
    candidate = None

    for name, directory, spec in expected:
        seed = spec["seed"]
        result = completed_run(directory, spec)
        status.append({"model": name, "seed": seed, "status": "ready" if result is not None else "missing",
                       "run_directory": str(directory.relative_to(project))})
        if result is None:
            continue
        details.append(result)
        predictions = read_predictions(directory / "predictions_test.npz", test, spec, "test")
        pred = predictions["y_pred"]
        correct = pred == test["y"]
        top1 = 100 * np.mean(correct)
        predictions_by_model[(name, seed)] = correct
        task_rows.append({"model": name, "seed": seed, "top1_pct": top1,
                          "n_test": len(test["y"]), "best_epoch": result["best_epoch"]})
        if spec["model"] == "blackbox":
            continue
        if spec["model"] == "sequential":
            sequential[seed] = top1

        soft = predictions["concept_scores"]
        hard = soft >= threshold
        for source, target, include in (
            ("class_level", test["c"], np.ones_like(hard, dtype=bool)),
            ("image_visible", test["c_image"], test["visible"]),
        ):
            acc, f1, n_concepts = _concept_metrics(hard, target.astype(bool), include)
            concept_rows.append({"model": name, "seed": seed, "target": source, "n_concepts": n_concepts,
                                 "concept_accuracy_pct": acc, "macro_f1_pct": f1})
        head = read_npz(directory / "label_head.npz")
        if head["run_signature"].item() != spec["signature"] or head["weight"].shape != (
            spec["n_classes"], spec["n_concepts"]
        ):
            raise ValueError(f"Head đánh giá không khớp mô hình {name}, seed {seed}.")
        base_logits = predictions["task_logits"]
        hard_logits = base_logits + (hard.astype(np.float32) - soft) @ head["weight"].T
        hard_acc = 100 * np.mean(hard_logits.argmax(axis=1) == test["y"])
        gap_rows.append({"model": name, "seed": seed, "soft_top1_pct": top1, "hard_top1_pct": hard_acc,
                         "gap_pp": top1 - hard_acc})
        curve = _intervention_curve(base_logits, soft, head, test, groups, orders, options["intervention_step"])
        curve.insert(0, "seed", seed)
        curve.insert(0, "model", name)
        curves.append(curve)
        if candidate is None or (name == "Sequential" and candidate[0] != "Sequential"):
            candidate = (name, seed, pred, soft, head["weight"])
        print(f"{name} | seed {seed} | Top-1 {top1:.2f}% | soft–hard gap {top1 - hard_acc:+.2f} pp", flush=True)

    task = pd.DataFrame(task_rows, columns=["model", "seed", "top1_pct", "n_test", "best_epoch"])
    concept = pd.DataFrame(concept_rows, columns=["model", "seed", "target", "n_concepts",
                                                  "concept_accuracy_pct", "macro_f1_pct"])
    gap = pd.DataFrame(gap_rows, columns=["model", "seed", "soft_top1_pct", "hard_top1_pct", "gap_pp"])
    intervention = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(
        columns=["model", "seed", "groups_intervened", "top1_pct", "gain_pp"]
    )
    run_status = pd.DataFrame(status)
    baseline = task.loc[task["model"] == "Black-box", ["seed", "top1_pct"]].set_index("seed")["top1_pct"]
    task["vs_blackbox_pp"] = task["top1_pct"] - task["seed"].map(baseline)
    task_summary = _aggregate(task, ("model",), ("top1_pct", "vs_blackbox_pp"))
    concept_summary = _aggregate(concept, ("model", "target"), ("concept_accuracy_pct", "macro_f1_pct"))
    gap_summary = _aggregate(gap, ("model",), ("soft_top1_pct", "hard_top1_pct", "gap_pp"))
    intervention_summary = _aggregate(intervention, ("model", "groups_intervened"), ("top1_pct", "gain_pp"))

    paired = []
    for (name, seed), correct in predictions_by_model.items():
        reference = predictions_by_model.get(("Black-box", seed))
        if name != "Black-box" and reference is not None:
            model_only = int(np.sum(correct & ~reference))
            blackbox_only = int(np.sum(reference & ~correct))
            discordant = model_only + blackbox_only
            p_value = binomtest(model_only, discordant, p=0.5).pvalue if discordant else 1.0
            paired.append({"model": name, "seed": seed, "model_only_correct": model_only,
                           "blackbox_only_correct": blackbox_only, "p_exact_unadjusted": p_value})

    ablation = _ablation_table(project, metadata, config, sequential, test)
    ablation_summary = _aggregate(ablation, ("n_concepts",), ("top1_pct",))
    expected_signatures = [spec["signature"] for _, _, spec in expected]
    evaluation_id = fingerprint({"expected": expected_signatures, "options": options})[:12]
    directory = project / "report_results" / profile / evaluation_id
    files = []
    tables = {
        "run_status": run_status,
        "task_accuracy_by_seed": task,
        "task_accuracy_summary": task_summary,
        "concept_metrics_by_seed": concept,
        "concept_metrics_summary": concept_summary,
        "soft_hard_gap_by_seed": gap,
        "soft_hard_gap_summary": gap_summary,
        "intervention_by_seed": intervention,
        "intervention_summary": intervention_summary,
        "mcnemar_by_seed": pd.DataFrame(paired, columns=["model", "seed", "model_only_correct",
                                                        "blackbox_only_correct", "p_exact_unadjusted"]),
        "concept_count_ablation_by_seed": ablation,
        "concept_count_ablation_summary": ablation_summary,
        "qualitative_examples": _examples(candidate, metadata, test),
    }
    for name, table in tables.items():
        _save_table(directory, name, table, files)
    _figures(directory, files, task_summary, intervention_summary, gap_summary)
    snapshots = {
        "experiment_config.json": config,
        "protocol.json": metadata.protocol,
        "run_details.json": details,
        "evaluation_protocol.json": {
            "class_level_target": "majority-voted labels based on train only",
            "image_visible_target": "per-image labels where certainty != 1",
            "hard_threshold": threshold,
            "soft_hard_gap": "Top-1 with sigmoid scores minus top-1 with binary scores, same label head.",
            "intervention": "Replace whole groups with class-level labels. Set selected unobservable values to 0.",
            "intervention_orders": orders,
            "ablation_attribute_ids": {
                str(width): metadata.concepts.iloc[columns]["attribute_id"].tolist()
                for width, columns in ablation_settings(metadata, config).items()
            },
            "units": "Top-1, macro-F1 and concept accuracy in percent; accuracy differences in percentage points",
            "paired_test": "Exact McNemar against the Black-box for matching test rows and seed. Unadjusted p-values.",
        },
    }
    for name, data in snapshots.items():
        path = directory / name
        save_json(path, data)
        files.append(path)
    feature_cache, _, _ = feature_directory(project, metadata, config)
    feature_protocol = directory / "feature_protocol.json"
    with atomic_output(feature_protocol) as temporary:
        shutil.copyfile(feature_cache / "feature_protocol.json", temporary)
    files.append(feature_protocol)
    for name in ("concepts.csv", "classes.csv"):
        target = directory / name
        with atomic_output(target) as temporary:
            shutil.copyfile(project / "data/prepared" / name, temporary)
        files.append(target)

    package = directory / "CUB200_CBM_Results_For_Report.zip"
    with atomic_output(package) as temporary:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, arcname=path.name)
    print(f"Đã đọc {len(task)}/{len(expected)} lượt cần có cho profile {profile}.")
    print(f"Gói bàn giao → {package}")
    return tables, package
