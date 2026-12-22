"""Read-only report card for EVOLVE-NET's own trained models.

Nothing here saves or retrains a stored model. Joblib files can execute code when loaded,
so only pass paths to artifacts that were trained locally.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import warnings

import joblib
import numpy as np
import sklearn
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from .meta_controller import _model_row
from .phase4_surrogate import TARGET_DIRECTIONS, _actual_rows, _hash

REPORT_SCHEMA_VERSION = "evolve-model-report-1.0"


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _regret(row, strategy):
    outcomes = row.get("strategy_outcomes") or {}
    if strategy not in outcomes:
        return None
    return max(map(float, outcomes.values())) - float(outcomes[strategy])


def _mean(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def _matrix(truth, predicted):
    labels = sorted(set(truth) | set(predicted))
    matrix = [[0] * len(labels) for _ in labels]
    for actual, guess in zip(truth, predicted):
        matrix[labels.index(actual)][labels.index(guess)] += 1
    scores = []
    for index, label in enumerate(labels):
        hit, support = matrix[index][index], sum(matrix[index])
        called = sum(row[index] for row in matrix)
        scores.append({"class": label, "precision": hit / called if called else None,
                       "recall": hit / support if support else None,
                       "f1": 2 * hit / (support + called) if support else None, "support": support})
    f1 = [row["f1"] for row in scores if row["f1"] is not None]
    return {"confusion_matrix": {"labels": labels, "matrix": matrix}, "per_class": scores,
            "accuracy": sum(a == p for a, p in zip(truth, predicted)) / len(truth) if truth else None,
            "macro_f1": sum(f1) / len(f1) if f1 else None}


def leave_one_group_out(rows, estimator):
    """Refit a copy of the estimator once per problem group and predict that group's initial choice."""
    initial = {row["problem_group"]: row for row in rows if row.get("decision_stage", "initial") == "initial"}
    truth, predicted, evaluated, majority_truth, majority = [], [], [], [], []
    regret = {"controller": [], "random_search": [], "random_guess": []}
    for group, row in sorted(initial.items()):
        train = [item for item in rows if item["problem_group"] != group and len(item["target_strategies"]) == 1]
        labels = [item["target_strategies"][0] for item in train]
        if len(set(labels)) < 2:
            continue
        model = clone(estimator)
        if "model__n_neighbors" in model.get_params():
            model.set_params(model__n_neighbors=min(model.get_params()["model__n_neighbors"], len(train)))
        model.fit([_model_row(item["features"]) for item in train], labels)
        guess = str(model.predict([_model_row(row["features"])])[0])
        evaluated.append(group)
        regret["controller"].append(_regret(row, guess))
        regret["random_search"].append(_regret(row, "random_search"))
        outcomes = row.get("strategy_outcomes") or {}
        regret["random_guess"].append(_mean([_regret(row, name) for name in outcomes]))
        if len(row["target_strategies"]) == 1:
            truth.append(row["target_strategies"][0])
            predicted.append(guess)
            majority.append(max(sorted(set(labels)), key=labels.count))
    total = len(truth)
    return {**_matrix(truth, predicted), "problem_count": len(evaluated), "classified_count": total,
            "tied_count": len(evaluated) - total,
            "mean_regret": {name: _mean(values) for name, values in regret.items()},
            "baseline_accuracy": {
                "random_search": sum(t == "random_search" for t in truth) / total if total else None,
                "majority_class": sum(t == m for t, m in zip(truth, majority)) / total if total else None,
                "random_guess": _mean([1 / max(1, len(initial[g].get("strategy_outcomes") or {})) for g in evaluated])}}


def controller_section(controller_path, dataset_path):
    controller_path = Path(controller_path)
    metadata = _read(controller_path.with_name("metadata.json"))
    selected = metadata["metrics"][metadata["selected_model"]]
    report = selected["test_report"]
    labels = report["labels"]
    section = {"status": "ok", "artifact_path": controller_path.as_posix(), "sha256": file_hash(controller_path),
               "selected_model": metadata["selected_model"], "trained_at": metadata.get("trained_at"),
               "heldout": {"problem_count": len(metadata.get("heldout_problem_groups", [])),
                           "accuracy": selected.get("test_accuracy"), "macro_f1": selected.get("test_macro_f1"),
                           "confusion_matrix": {"labels": labels, "matrix": report["confusion_matrix"]},
                           "per_class": [{"class": name, **report["per_strategy"][name]} for name in labels],
                           "mean_regret": report.get("learned_mean_regret"),
                           "fixed_strategy_regret": {name: value["mean_regret"] for name, value in
                                                     report.get("fixed_strategy_baselines", {}).items()},
                           "dynamic_checkpoints": report.get("dynamic_switching_evaluation")}}
    if dataset_path and Path(dataset_path).is_file():
        section["leave_one_group_out"] = leave_one_group_out(_read(dataset_path)["rows"], joblib.load(controller_path))
    return section


def ranking_quality(rows, predictions, direction, top=5):
    """Average rank agreement within each task, which is how the search uses the surrogate."""
    tasks = {}
    for row, value in zip(rows, predictions):
        tasks.setdefault(row["task_signature"], {}).setdefault(row["architecture_id"], []).append((row["value"], value))
    correlations, hits, sizes, hit_sizes = [], [], [], []
    for designs in tasks.values():
        actual = [float(np.mean([a for a, _ in pairs])) for pairs in designs.values()]
        guess = [float(np.mean([p for _, p in pairs])) for pairs in designs.values()]
        if len(actual) < top or len(set(actual)) < 2 or len(set(guess)) < 2:
            continue
        correlations.append(float(spearmanr(actual, guess).statistic))
        sizes.append(len(actual))
        if len(actual) >= 2 * top:
            sign = -1 if direction == "max" else 1
            best = lambda values: set(np.argsort(sign * np.asarray(values), kind="stable")[:top].tolist())
            hits.append(len(best(actual) & best(guess)) / top)
            hit_sizes.append(len(actual))
    return {"spearman": float(np.average(correlations, weights=sizes)) if correlations else None,
            "top_k": top, "top_k_hit_rate": float(np.average(hits, weights=hit_sizes)) if hits else None,
            "task_count": len(correlations)}


def surrogate_section(surrogate_path, memory_paths, *, point_limit=500):
    surrogate_path = Path(surrogate_path)
    metadata = _read(surrogate_path.with_name("metadata.json"))
    section = {"status": "ok", "artifact_path": surrogate_path.as_posix(), "sha256": file_hash(surrogate_path),
               "trained_at": metadata.get("trained_at"), "limitations": metadata.get("limitations", []), "targets": []}
    rows = []
    for memory in memory_paths:
        if not Path(memory).is_file():
            continue
        from .phase4_memory import ArchitectureMemory
        candidate = _actual_rows(list(ArchitectureMemory(memory).iter_records()))
        if _hash(sorted({row["record_key"] for row in candidate})) == metadata.get("memory_dataset_sha256"):
            rows = candidate
            break
    models = joblib.load(surrogate_path)["models"] if rows else {}
    section["replay_data_available"] = bool(rows)
    for target, direction in TARGET_DIRECTIONS.items():
        summary = metadata["targets"].get(target) or {"status": "not_trained"}
        entry = {"target": target, "status": summary.get("status", "not_trained"),
                 "selected_model": summary.get("selected_model"), "sample_count": summary.get("sample_count"),
                 "heldout_count": summary.get("heldout_count"), "recorded": summary.get("heldout_metrics"),
                 "error_by_depth": summary.get("heldout_error_by_depth"),
                 "error_by_channels": summary.get("heldout_error_by_channels")}
        section["targets"].append(entry)
        if entry["status"] != "trained" or target not in models:
            continue
        subset = [row for row in rows if row["target"] == target]
        groups = [f"{row['task_signature']}::{row['architecture_family']}" for row in subset]
        _, test_index = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=metadata["seed"])
                             .split(np.arange(len(subset)), groups=np.asarray(groups)))
        test = [subset[i] for i in test_index]
        if (len(test) != summary.get("heldout_count")
                or sorted({row["architecture_family"] for row in test}) != summary.get("heldout_architecture_families")):
            entry["replay"] = {"status": "split_not_reproduced"}
            continue
        actual = [row["value"] for row in test]
        predicted = [float(value) for value in models[target].predict([row["features"] for row in test])]
        points = list(zip(actual, predicted))
        if len(points) > point_limit:
            points = random.Random(0).sample(points, point_limit)
        entry["replay"] = {"status": "ok", "sample_count": len(test),
                           "mae": float(mean_absolute_error(actual, predicted)),
                           "rmse": float(mean_squared_error(actual, predicted) ** .5),
                           "r2": float(r2_score(actual, predicted)) if len(set(actual)) > 1 else None,
                           "points": [{"actual": a, "predicted": p} for a, p in points]}
        entry["ranking"] = ranking_quality(test, predicted, direction)
    return section


def reference_section(record_path, checkpoint_dir, dataset_root, experiment_id, *, device="auto"):
    """Replay the saved checkpoint on the stored held-out split and compare with the recorded score."""
    section = {"status": "unavailable", "experiment_id": experiment_id}
    if not Path(record_path).is_file():
        section["reason"] = "The run record is not on this machine."
        return section
    record = _read(record_path)
    test = record["final_test_metrics"]
    dataset = record["dataset"]
    correct = round(test["accuracy"] * test["sample_count"])
    section.update({"classes": dataset["classes"], "dataset_name": dataset.get("name"),
                    "recorded": {"accuracy": test["accuracy"], "loss": test.get("loss"),
                                 "sample_count": test["sample_count"], "correct_count": correct},
                    "model_size_bytes": test.get("model_size_bytes"), "parameter_count": test.get("parameter_count"),
                    "latency_median_seconds": test.get("latency_median_seconds"), "hardware": test.get("gpu_model")})
    checkpoint = Path(checkpoint_dir) / f"{record['best_architecture_id']}.pt"
    if not checkpoint.is_file() or not dataset_root or not Path(dataset_root).is_dir():
        section["reason"] = "The saved model or its test images are not on this machine."
        return section
    import torch
    from torch.utils.data import DataLoader, Subset
    from .builder import build_model
    from .data import image_folder_partitions
    from .genome import Genome
    from .review import classification_report, collect_predictions
    combined, metadata = image_folder_partitions(dataset_root, tuple(dataset["input_shape"][1:]), seed=dataset["split_seed"])
    model = build_model(Genome.from_dict(_read(Path(checkpoint_dir) / "best_architecture.json")))
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("state_dict", state))
    loader = DataLoader(Subset(combined, metadata["split_indices"][2]), batch_size=32)
    labels, probabilities = collect_predictions(model, loader, device)
    predicted = probabilities.argmax(dim=1)
    replay_correct = int((predicted == labels).sum())
    section["replayed"] = {"accuracy": replay_correct / len(labels), "correct_count": replay_correct,
                           "sample_count": len(labels),
                           "loss": float(torch.nn.functional.nll_loss(probabilities.clamp_min(1e-12).log(), labels)),
                           **classification_report(labels, predicted, metadata["classes"])}
    matches = replay_correct == correct and len(labels) == test["sample_count"] and metadata["classes"] == dataset["classes"]
    section["status"] = "reproduced" if matches else "could_not_reproduce"
    return section


def pilot_section(folder):
    files = sorted(Path(folder).glob("*/benchmark.json")) if Path(folder).is_dir() else []
    if not files:
        return None
    data = _read(files[-1])
    training = data.get("training", {})
    return {"label": "Capped systems pilot: checks that the pipeline runs, not a comparison of strategies.",
            "seed_count": len(data.get("seeds", [])), "evaluation_budget": data.get("evaluation_budget"),
            "epochs": training.get("epochs"), "max_batches": training.get("max_batches"),
            "strategies": [{"strategy": name, "mean_test_accuracy": value["final_test_accuracy"]["mean"],
                            "std_test_accuracy": value["final_test_accuracy"]["std"]}
                           for name, value in data.get("aggregate", {}).items()
                           if (value.get("final_test_accuracy") or {}).get("mean") is not None]}


def build_report(**paths):
    def guarded(function, *args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as exc:  # one missing model must not hide the others
            return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}".replace(str(Path.cwd()), ".")}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = {"schema_version": REPORT_SCHEMA_VERSION, "created_at": datetime.now(timezone.utc).isoformat(),
                  "libraries": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
                  "controller": guarded(controller_section, paths["controller"], paths["controller_dataset"]),
                  "surrogate": guarded(surrogate_section, paths["surrogate"], paths["memory"]),
                  "reference_cnn": guarded(reference_section, paths["record"], paths["checkpoint_dir"],
                                           paths["reference_data"], paths["experiment_id"]),
                  "pilot": guarded(pilot_section, paths["pilot"])}
    if any("InconsistentVersionWarning" in type(item.message).__name__ for item in caught):
        report["library_warning"] = "A saved model was created with a different scikit-learn version than the one reading it."
    return report
