"""Each user's worker runs only that user's jobs, on a machine without the server's files."""
import io
import zipfile

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import delete

from backend.app import worker as worker_module
from backend.app.api.app import app
from backend.app.api.security import current_user
from backend.app.database import Base, SessionLocal, engine
from backend.app.db_models import DatasetRecord, ExperimentRecord, WorkerRecord, WorkerToken

SHARED = "worker-test-token"


@pytest.fixture
def client(tmp_path, monkeypatch):
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as session:
        for model in (ExperimentRecord, WorkerRecord, WorkerToken, DatasetRecord):
            session.execute(delete(model))
        session.commit()
    monkeypatch.setenv("EVOLVE_WORKER_TOKEN", SHARED)
    monkeypatch.delenv("EVOLVE_SHARED_WORKER_SERVES_ALL", raising=False)
    monkeypatch.delenv("EVOLVE_ARCHITECTURE_MEMORY", raising=False)
    for name in ("ARTIFACT_DIR", "EXPERIMENT_DIR", "USER_DATASET_ROOT"):
        monkeypatch.setenv(f"EVOLVE_{name}", str(tmp_path / name.lower()))
    monkeypatch.setenv("EVOLVE_WORKER_CACHE_DIR", str(tmp_path / "cache"))

    def signed_in(request: Request):
        return {"sub": request.headers["X-Test-User"], "auth_method": "test"}

    app.dependency_overrides[current_user] = signed_in
    yield TestClient(app)
    app.dependency_overrides.pop(current_user, None)


def as_user(name):
    return {"X-Test-User": name}


def queue(client, user):
    dataset = client.post("/api/v1/datasets/sample", headers=as_user(user)).json()
    created = client.post("/api/v1/experiments", headers=as_user(user), json={
        "name": f"{user} run", "dataset_id": dataset["id"], "evaluation_budget": 2, "population_size": 2,
        "algorithm": "random_search", "input_height": 16, "input_width": 16, "max_batches": 1,
        "device": "cpu", "explain": False})
    assert created.status_code == 202, created.text
    return created.json()["id"]


def key_for(client, user):
    return client.post("/api/v1/worker-tokens", headers=as_user(user), json={"name": "laptop"}).json()


def claim(client, token, worker_id="laptop"):
    return client.post("/api/v1/worker/jobs/claim", headers={"X-Worker-Token": token},
                       json={"worker_id": worker_id, "capabilities": ["cpu"]})


def test_key_is_shown_once_stored_hashed_and_owner_only(client):
    created = key_for(client, "alice")
    listed = client.get("/api/v1/worker-tokens", headers=as_user("alice")).json()["items"]
    assert created["token"].startswith("evw_") and "token" not in listed[0]
    with SessionLocal() as session:
        assert session.get(WorkerToken, created["id"]).token_hash != created["token"]
    assert client.get("/api/v1/worker-tokens", headers=as_user("bob")).json()["items"] == []
    assert client.delete(f"/api/v1/worker-tokens/{created['id']}", headers=as_user("bob")).status_code == 404
    assert client.delete(f"/api/v1/worker-tokens/{created['id']}", headers=as_user("alice")).status_code == 204
    assert claim(client, created["token"]).status_code == 401


def test_a_worker_never_touches_another_users_job(client):
    alice_job = queue(client, "alice")
    bob_key = key_for(client, "bob")["token"]
    assert claim(client, bob_key).status_code == 204
    assert claim(client, SHARED).status_code == 204
    alice_key = key_for(client, "alice")["token"]
    job = claim(client, alice_key).json()
    assert job["job_id"] == alice_job and job["dataset_path"] is None
    assert "dataset_path" not in job["config"]
    headers = {"X-Worker-Token": bob_key}
    base = f"/api/v1/worker/jobs/{alice_job}"
    assert client.get(f"{base}/dataset", headers=headers).status_code == 404
    assert client.get(f"{base}/state", headers=headers).status_code == 404
    assert client.post(f"{base}/complete", headers=headers, json={"result": {}}).status_code == 404
    assert client.post(f"{base}/artifacts/x.json", headers=headers,
                       files={"file": ("x.json", b"{}")}).status_code == 404
    names = zipfile.ZipFile(io.BytesIO(client.get(f"{base}/dataset", headers={"X-Worker-Token": alice_key}).content)).namelist()
    assert names and all(not name.startswith(("/", "..")) for name in names)


def test_worker_status_is_private(client):
    claim(client, key_for(client, "alice")["token"])
    online = lambda user: client.get("/api/v1/config", headers=as_user(user)).json()["compute_worker"]["online"]
    assert online("alice") is True and online("bob") is False


def test_shared_worker_serves_others_only_when_told_to(client, monkeypatch):
    queue(client, "alice")
    assert claim(client, SHARED).status_code == 204
    monkeypatch.setenv("EVOLVE_SHARED_WORKER_SERVES_ALL", "1")
    assert claim(client, SHARED).status_code == 200


def test_completion_cannot_point_at_other_files(client, tmp_path):
    ident = queue(client, "alice")
    key = key_for(client, "alice")["token"]
    claim(client, key)
    secret = tmp_path / "artifact_dir" / "api-runs" / "someone-else" / "model.pt"
    secret.parent.mkdir(parents=True)
    secret.write_bytes(b"private")
    done = client.post(f"/api/v1/worker/jobs/{ident}/complete", headers={"X-Worker-Token": key},
                       json={"result": {"artifacts": {"best_checkpoint": str(secret)}}})
    assert done.status_code == 200
    with SessionLocal() as session:
        assert session.get(ExperimentRecord, ident).result_json["artifacts"] == {}


def test_unsafe_dataset_archive_is_refused(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../outside.txt", "x")
    (tmp_path / "content").mkdir()
    with pytest.raises(RuntimeError):
        worker_module._extract(archive, tmp_path / "content")
    assert not (tmp_path / "outside.txt").exists()


def test_personal_worker_trains_from_a_downloaded_copy_and_the_model_answers(client, tmp_path, monkeypatch):
    ident = queue(client, "alice")
    key = key_for(client, "alice")["token"]
    monkeypatch.setattr(worker_module.httpx, "Client",
                        lambda **kwargs: TestClient(app, headers=kwargs["headers"]))
    worker_module.run_worker(token=key, worker_id="laptop", once=True)
    finished = client.get(f"/api/v1/experiments/{ident}", headers=as_user("alice")).json()
    assert finished["status"] == "completed", finished["error"]
    assert len(list((tmp_path / "cache").iterdir())) == 1
    image = io.BytesIO()
    Image.new("RGB", (16, 16), (200, 30, 30)).save(image, "PNG")
    answer = client.post(f"/api/v1/inference/{ident}", headers=as_user("alice"),
                         files={"file": ("a.png", image.getvalue(), "image/png")})
    assert answer.status_code == 200, answer.text
    assert client.post(f"/api/v1/inference/{ident}", headers=as_user("bob"),
                       files={"file": ("a.png", image.getvalue(), "image/png")}).status_code == 404
