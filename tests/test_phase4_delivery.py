"""Sample dataset and the runnable model bundle."""
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.api.app import app
from backend.app.database import Base, SessionLocal, engine
from backend.app.db_models import DatasetRecord, ExperimentRecord
from backend.app.nas.builder import build_model
from backend.app.nas.dataset_audit import inspect_image_folder
from backend.app.nas.post_selection import baseline_genomes
from backend.app.nas.sample_dataset import SAMPLE_CLASSES, sample_zip

HEADERS = {"Authorization": "Bearer delivery-token"}


@pytest.fixture
def client(monkeypatch, tmp_path):
    Base.metadata.create_all(bind=engine)
    monkeypatch.setenv("EVOLVE_API_TOKEN", "delivery-token")
    monkeypatch.setenv("EVOLVE_USER_DATASET_ROOT", str(tmp_path / "datasets"))
    monkeypatch.setenv("EVOLVE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    return TestClient(app)


def test_sample_data_is_deterministic_and_valid(tmp_path):
    first = sample_zip(per_class=12).getvalue()
    assert first == sample_zip(per_class=12).getvalue() and first != sample_zip(seed=8, per_class=12).getvalue()
    with zipfile.ZipFile(io.BytesIO(first)) as archive:
        archive.extractall(tmp_path)
    report = inspect_image_folder(tmp_path)
    assert report["validation_status"] == "valid" and report["classes"] == list(SAMPLE_CLASSES) and report["num_samples"] == 48


def test_sample_endpoint_is_idempotent_and_private(client):
    made = client.post("/api/v1/datasets/sample", headers=HEADERS)
    assert made.status_code == 200, made.text
    dataset = made.json()
    assert dataset["metadata"]["num_samples"] == 480 and dataset["metadata"]["sample"] is True
    assert client.post("/api/v1/datasets/sample", headers=HEADERS).json()["id"] == dataset["id"]
    with SessionLocal() as session:
        session.get(DatasetRecord, dataset["id"]).owner_id = "someone-else"
        session.commit()
    assert client.post("/api/v1/datasets/sample", headers=HEADERS).json()["id"] != dataset["id"]


def test_bundle_runs_on_its_own_and_matches_the_api(client, tmp_path):
    folder = tmp_path / "artifacts" / "api-runs" / "job"
    folder.mkdir(parents=True)
    torch.manual_seed(3)
    _, genome, _ = baseline_genomes((3, 32, 32), 4, max_channels=32, max_width=64, max_depth=8)[1]
    torch.save({"state_dict": build_model(genome).state_dict(), "optimizer_state_dict": None, "best_epoch": 0}, folder / "model.pt")
    (folder / "best_architecture.json").write_text(json.dumps(genome.to_dict()))
    classes = list(SAMPLE_CLASSES)
    with SessionLocal() as session:
        dataset = DatasetRecord(owner_id="api-token-user", name="b", path=str(tmp_path), metadata_json={})
        session.add(dataset)
        session.flush()
        row = ExperimentRecord(owner_id="api-token-user", dataset_id=dataset.id, name="bundle", algorithm="random_search",
                               status="completed", config_json={}, progress_json={}, result_json={
                                   "dataset": {"classes": classes},
                                   "calibration_metrics": {"calibration_fit": {"status": "fitted", "temperature": 2.0}},
                                   "artifacts": {"best_checkpoint": str(folder / "model.pt"), "best_architecture": str(folder / "best_architecture.json")}})
        session.add(row)
        session.commit()
        experiment_id = row.id
    bundle = client.get(f"/api/v1/experiments/{experiment_id}/export?format=bundle", headers=HEADERS)
    assert bundle.status_code == 200, bundle.text
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
        archive.extractall(unpacked)
    metadata = json.loads((unpacked / "model_metadata.json").read_text())
    assert metadata["classes"] == classes and metadata["input"]["height"] == 32 and metadata["input"]["temperature"] == 2.0
    with zipfile.ZipFile(sample_zip(per_class=1)) as archive:
        picture = archive.read("square/square-000.png")
    (tmp_path / "square.png").write_bytes(picture)
    # -I keeps the project off sys.path, so only the bundled runtime can be imported.
    script = "import sys; sys.path.insert(0, sys.argv[1]); sys.argv = ['predict.py', sys.argv[2]]; import runpy; runpy.run_path(sys.path[0] + '/predict.py', run_name='__main__')"
    ran = subprocess.run([sys.executable, "-I", "-c", script, str(unpacked), str(tmp_path / "square.png")], capture_output=True, text=True, cwd=unpacked, timeout=120)
    assert ran.returncode == 0, ran.stderr
    offline = [line.strip().split(": ") for line in ran.stdout.splitlines()[1:]]
    api = client.post(f"/api/v1/inference/{experiment_id}", headers=HEADERS, files={"file": ("square.png", picture, "image/png")}).json()
    assert [name for name, _ in offline] == [item["class_name"] for item in api["predictions"]]
    assert [float(score) for _, score in offline] == pytest.approx([item["score"] for item in api["predictions"]], abs=1e-4)
    assert not (unpacked / "backend").exists()
