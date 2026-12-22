"""Seed groups, baselines, final retrain and re-run."""
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.api.app import app
from backend.app.api.groups import aggregate, rollup
from backend.app.api.schemas import ExperimentCreate
from backend.app.database import Base, SessionLocal, engine
from backend.app.db_models import DatasetRecord, ExperimentRecord
from backend.app.nas.builder import build_model
from backend.app.nas.data import tensor_dataset
from backend.app.nas.dataset_audit import inspect_image_folder
from backend.app.nas.post_selection import baseline_genomes
from backend.app.nas.runner import run_experiment
from tests.fixtures.image_folder import make_image_folder

HEADERS = {"Authorization": "Bearer trust-token"}


@pytest.fixture
def client(monkeypatch):
    Base.metadata.create_all(bind=engine)
    monkeypatch.setenv("EVOLVE_API_TOKEN", "trust-token")
    yield TestClient(app)
    with SessionLocal() as session:  # leave no queued jobs behind for worker tests to claim
        for row in session.query(ExperimentRecord).filter(ExperimentRecord.status == "queued"):
            row.status = "cancelled"
        session.commit()


def make_dataset(root):
    make_image_folder(root, per_class=8, size=16)
    meta = inspect_image_folder(root)
    with SessionLocal() as session:
        row = DatasetRecord(owner_id="api-token-user", name="trust", path=str(root), metadata_json=meta)
        session.add(row)
        session.commit()
        return row.id


def body(dataset_id, **extra):
    return {"name": "trust", "dataset_id": dataset_id, "algorithm": "random_search", "evaluation_budget": 2,
            "population_size": 2, "input_height": 16, "input_width": 16, **extra}


def test_group_shares_the_split_aggregates_and_cancels(client, tmp_path):
    dataset_id = make_dataset(tmp_path)
    made = client.post("/api/v1/experiment-groups", headers=HEADERS, json={"config": body(dataset_id, seed=7), "seeds": [7, 8, 9]})
    assert made.status_code == 202, made.text
    group = made.json()
    assert group["status"] == "queued" and group["split_seed"] == 7 and [run["seed"] for run in group["runs"]] == [7, 8, 9]
    with SessionLocal() as session:
        rows = [session.get(ExperimentRecord, run["experiment_id"]) for run in group["runs"]]
        assert {row.config_json["split_seed"] for row in rows} == {7}
        assert sorted(row.config_json["seed"] for row in rows) == [7, 8, 9]
        for row, accuracy in zip(rows[:2], (0.5, 0.7)):
            row.status = "completed"
            row.result_json = {"best_architecture_id": "a", "final_test_metrics": {"accuracy": accuracy},
                               "evaluations": [{"architecture_id": "a", "metrics": {"validation_accuracy": accuracy}}]}
        session.commit()
    seen = client.get(f"/api/v1/experiment-groups/{group['id']}", headers=HEADERS).json()
    test = seen["aggregates"]["test_accuracy"]
    assert test["n"] == 2 and test["mean"] == pytest.approx(0.6) and test["std"] == pytest.approx(0.1414213562)
    assert seen["status"] == "running" and seen["completed_count"] == 2
    cancelled = client.post(f"/api/v1/experiment-groups/{group['id']}/cancel", headers=HEADERS).json()
    assert cancelled["status"] == "partial" and cancelled["runs"][2]["status"] == "cancelled"
    monkey = client.get(f"/api/v1/experiment-groups/{group['id']}", headers={"Authorization": "Bearer nope"})
    assert monkey.status_code == 401


def test_group_of_another_user_is_hidden_and_seeds_are_checked(client, tmp_path):
    dataset_id = make_dataset(tmp_path)
    assert client.post("/api/v1/experiment-groups", headers=HEADERS, json={"config": body(dataset_id), "seeds": [1, 1]}).status_code == 422
    group = client.post("/api/v1/experiment-groups", headers=HEADERS, json={"config": body(dataset_id), "seeds": [1, 2]}).json()
    from backend.app.db_models import ExperimentGroup
    with SessionLocal() as session:
        session.get(ExperimentGroup, group["id"]).owner_id = "someone-else"
        session.commit()
    assert client.get(f"/api/v1/experiment-groups/{group['id']}", headers=HEADERS).status_code == 404


def test_rerun_copies_the_config_and_warns_when_data_changed(client, tmp_path):
    dataset_id = make_dataset(tmp_path)
    original = client.post("/api/v1/experiments", headers=HEADERS, json=body(dataset_id, seed=3, split_seed=11)).json()
    again = client.post(f"/api/v1/experiments/{original['id']}/rerun", headers=HEADERS)
    assert again.status_code == 202, again.text
    copy = again.json()["config"]
    assert copy.pop("rerun_of") == original["id"] and copy == original["config"]
    extra = next(Path(tmp_path, "circle").glob("*.png"))
    extra.unlink()
    warned = client.post(f"/api/v1/experiments/{original['id']}/rerun", headers=HEADERS)
    assert warned.status_code == 409 and "changed" in warned.json()["detail"]
    assert client.post(f"/api/v1/experiments/{original['id']}/rerun?confirm=true", headers=HEADERS).status_code == 202


def test_group_statistics():
    assert rollup(["queued", "queued"]) == "queued" and rollup(["completed", "failed"]) == "partial"
    assert rollup(["failed", "cancelled"]) == "failed"
    one = aggregate([{"test_accuracy": 0.4}])["test_accuracy"]
    assert one["n"] == 1 and one["std"] is None


def test_adaptive_search_rejects_the_new_options():
    with pytest.raises(ValueError, match="adaptive"):
        ExperimentCreate(dataset_id="x", adaptive_search=True, use_meta_controller=True, evaluation_budget=20, compare_baseline=True)


def test_baselines_build_within_limits_or_are_skipped():
    rows = baseline_genomes((3, 32, 32), 4, max_channels=32, max_width=64, max_depth=8)
    assert [genome is not None for _, genome, _ in rows] == [True, True]
    for _, genome, _ in rows:
        build_model(genome)
    roomy = baseline_genomes((3, 32, 32), 4, max_channels=64, max_width=64, max_depth=12)
    assert "3 convolutions" in roomy[0][0]
    tight = baseline_genomes((3, 32, 32), 4, max_channels=8, max_width=64, max_depth=12)
    assert all(genome is None and reason for _, genome, reason in tight)


def _run(tmp_path, name, test_labels_offset, **extra):
    generator = torch.Generator().manual_seed(1)
    images = torch.rand((48, 3, 16, 16), generator=generator)
    labels = torch.arange(48) % 3
    split = (list(range(24)), list(range(24, 36)), list(range(36, 48)))
    labels[36:] = (labels[36:] + test_labels_offset) % 3
    return run_experiment(dataset_object=tensor_dataset(images, labels), dataset_split_indices=split,
                          dataset_metadata={"name": "toy", "num_classes": 3, "num_samples": 48, "classes": ["a", "b", "c"],
                                            "input_shape": [3, 16, 16], "channels": 3},
                          input_shape=(3, 16, 16), num_classes=3, output=tmp_path / name, device="cpu", seed=5,
                          algorithm="random_search", evaluation_budget=2, population_size=2, epochs=1, batch_size=8,
                          max_channels=32, max_width=32, max_depth=8, channel_options=(16, 32), hidden_width_options=(32,), **extra)


def test_extras_are_recorded_and_test_labels_never_change_the_choice(tmp_path):
    first = _run(tmp_path, "a", 0, compare_baseline=True, final_retrain_epochs=2)
    shuffled = _run(tmp_path, "b", 1, compare_baseline=True, final_retrain_epochs=2)
    assert first["best_architecture_id"] == shuffled["best_architecture_id"]
    retrain = first["final_retrain"]
    assert retrain["exported"] == shuffled["final_retrain"]["exported"]
    assert retrain["exported"] == (retrain["validation_metrics"]["accuracy"] > retrain["search_validation_accuracy"])
    expected = retrain["checkpoint_file"] if retrain["exported"] else f"{first['best_architecture_id']}.pt"
    assert first["exported_checkpoint"] == expected
    folder = Path(first["artifact_dir"])
    assert (folder / retrain["checkpoint_file"]).is_file() and (folder / f"{first['best_architecture_id']}.pt").is_file()
    assert sum(map(sum, retrain["test_metrics"]["confusion_matrix"]["matrix"])) == 12
    assert [row.get("skipped") for row in first["baseline_comparison"]] == [None, None]
    assert first["evaluation_count"] == 2
