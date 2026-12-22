import json

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from backend.app.nas.builder import build_model
from backend.app.nas.data import image_folder_partitions
from backend.app.nas.evaluation import evaluate_model
from backend.app.nas.generator import RandomGenerator
from backend.app.nas.phase4_memory import MEMORY_SCHEMA_VERSION
from backend.app.nas.phase4_surrogate import train_surrogate
from backend.app.nas.storage import save_genome
from backend.app.nas.system_report import file_hash, reference_section, surrogate_section
from tests.fixtures.image_folder import make_image_folder


def test_reference_replay_matches_or_is_flagged(tmp_path):
    torch.manual_seed(0)
    for index, split in enumerate(("Train", "Val", "Test")):
        make_image_folder(tmp_path / "data" / split, per_class=3, size=16, seed=index)
    combined, metadata = image_folder_partitions(tmp_path / "data", (16, 16), seed=1)
    genome = RandomGenerator(seed=2, input_shape=(3, 16, 16), num_classes=4, max_channels=16, max_width=32).generate()
    model = build_model(genome)
    torch.save({"state_dict": model.state_dict()}, tmp_path / f"{genome.architecture_id}.pt")
    save_genome(genome, tmp_path / "best_architecture.json")
    measured = evaluate_model(model, DataLoader(Subset(combined, metadata["split_indices"][2]), batch_size=4), "cpu")
    record = {"best_architecture_id": genome.architecture_id,
              "dataset": {"classes": metadata["classes"], "input_shape": [3, 16, 16], "split_seed": 1},
              "final_test_metrics": {"accuracy": measured["accuracy"], "sample_count": 12}}
    path = tmp_path / "record.json"
    replay = lambda: (path.write_text(json.dumps(record)), reference_section(path, tmp_path, tmp_path / "data", "x", device="cpu"))[1]
    result = replay()
    assert result["status"] == "reproduced"
    matrix = result["replayed"]["confusion_matrix"]["matrix"]
    assert sum(matrix[i][i] for i in range(4)) == result["recorded"]["correct_count"]
    record["final_test_metrics"]["accuracy"] = 1.0 if measured["accuracy"] < 1 else 0.0
    assert replay()["status"] == "could_not_reproduce"
    (tmp_path / f"{genome.architecture_id}.pt").unlink()
    assert replay()["status"] == "unavailable"


def test_surrogate_section_replays_the_split_without_changing_the_model(tmp_path):
    generator = RandomGenerator(seed=4, input_shape=(3, 16, 16), num_classes=4, max_channels=64, max_width=128)
    records = []
    for index in range(60):
        genome = generator.generate()
        records.append({"schema_version": MEMORY_SCHEMA_VERSION, "architecture_id": genome.architecture_id,
                        "genome": genome.to_dict(), "task_signature": "task", "dataset_features": {"name": "toy"}, "search_space": {},
                        "evaluations": [{"status": "completed", "experiment_id": "e", "seed": index,
                                         "metrics_actual": {"validation_accuracy": (index % 7) / 10}}]})
    memory = tmp_path / "memory.jsonl"
    memory.write_text("".join(json.dumps(record) + "\n" for record in records))
    train_surrogate(records, output_dir=tmp_path, seed=3)
    model = tmp_path / "surrogate.joblib"
    before = file_hash(model)
    section = surrogate_section(model, [memory])
    target = next(row for row in section["targets"] if row["target"] == "validation_accuracy")
    assert target["replay"]["status"] == "ok"
    points = target["replay"]["points"]
    assert len(points) == target["heldout_count"]
    assert np.isclose(target["replay"]["mae"], np.mean([abs(p["actual"] - p["predicted"]) for p in points]))
    assert next(row for row in section["targets"] if row["target"] == "robustness_accuracy")["status"] != "trained"
    assert file_hash(model) == before
