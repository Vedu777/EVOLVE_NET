"""Heartbeat, worker registry, live progress, notes, email and warm-start resume."""
import time
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

from backend.app import worker as worker_module
from backend.app.api import app as api_module
from backend.app.api import notify
from backend.app.api.app import app
from backend.app.database import Base, SessionLocal, engine
from backend.app.db_models import DatasetRecord, ExperimentRecord, WorkerRecord, utcnow
from backend.app.nas import runner as runner_module
from backend.app.nas.progress import Throttle

USER = {"Authorization": "Bearer user-test-token"}
WORKER = {"X-Worker-Token": "worker-test-token"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as session:
        for model in (ExperimentRecord, WorkerRecord, DatasetRecord):
            session.execute(delete(model))
        session.commit()
    monkeypatch.setenv("EVOLVE_API_TOKEN", "user-test-token")
    monkeypatch.setenv("EVOLVE_WORKER_TOKEN", "worker-test-token")
    for name in ("ARTIFACT_DIR", "EXPERIMENT_DIR", "USER_DATASET_ROOT"):
        monkeypatch.setenv(f"EVOLVE_{name}", str(tmp_path / name.lower()))
    monkeypatch.delenv("EVOLVE_ARCHITECTURE_MEMORY", raising=False)
    return TestClient(app)


def make_experiment(client, **overrides):
    dataset = client.post("/api/v1/datasets/sample", headers=USER).json()
    body = {"name": "phase6", "dataset_id": dataset["id"], "evaluation_budget": 4, "population_size": 2,
            "algorithm": "random_search", "input_height": 16, "input_width": 16, "max_batches": 1,
            "device": "cpu", "explain": False, **overrides}
    created = client.post("/api/v1/experiments", headers=USER, json=body)
    assert created.status_code == 202, created.text
    return created.json()["id"]


def claim(client, worker_id="w1"):
    return client.post("/api/v1/worker/jobs/claim", headers=WORKER, json={"worker_id": worker_id, "capabilities": ["cpu"]})


def age_heartbeat(experiment_id, seconds):
    with SessionLocal() as session:
        session.get(ExperimentRecord, experiment_id).heartbeat_at = utcnow() - timedelta(seconds=seconds)
        session.commit()


def status(client, experiment_id):
    return client.get(f"/api/v1/experiments/{experiment_id}", headers=USER).json()


def test_heartbeat_keeps_a_long_candidate_alive_and_a_dead_worker_expires(client, monkeypatch):
    monkeypatch.setenv("EVOLVE_WORKER_LEASE_SECONDS", "60")
    ident = make_experiment(client)
    assert claim(client).json()["job_id"] == ident
    age_heartbeat(ident, 90)
    beat = client.post(f"/api/v1/worker/jobs/{ident}/heartbeat", headers=WORKER, json={"worker_id": "w1"})
    assert beat.status_code == 200
    assert claim(client, "w2").status_code == 204
    assert status(client, ident)["status"] == "running"
    age_heartbeat(ident, 90)
    claim(client, "w2")
    assert status(client, ident)["status"] == "failed"
    assert client.post(f"/api/v1/worker/jobs/{ident}/heartbeat", headers=WORKER, json={"worker_id": "w1"}).status_code == 409


def test_restarted_worker_releases_the_job_it_lost(client):
    ident = make_experiment(client)
    claim(client)
    assert claim(client).status_code == 204 and status(client, ident)["status"] == "running"
    age_heartbeat(ident, 90)
    claim(client)
    assert "stopped before this run finished" in status(client, ident)["error"]


def test_heartbeat_thread_beats_and_survives_errors():
    calls = []

    def beat():
        calls.append(1)
        raise OSError("offline")

    with worker_module.Heartbeat(beat, interval_seconds=.02):
        time.sleep(.15)
    count = len(calls)
    assert count >= 2
    time.sleep(.06)
    assert len(calls) == count


def test_worker_registry_is_shared_and_goes_offline(client):
    def worker_state(api):
        return api.get("/api/v1/config", headers=USER).json()["compute_worker"]

    assert worker_state(client)["online"] is False
    claim(client)
    # A second API client reads the same table, as a second API process would.
    assert worker_state(TestClient(app))["online"] is True
    with SessionLocal() as session:
        session.get(WorkerRecord, "w1").last_seen = utcnow() - timedelta(seconds=api_module.WORKER_OFFLINE_SECONDS + 5)
        session.commit()
    state = worker_state(client)
    assert state["online"] is False and state["seconds_since_seen"] >= api_module.WORKER_OFFLINE_SECONDS


def test_epoch_updates_merge_without_filling_the_event_log(client):
    ident = make_experiment(client)
    claim(client)
    post = lambda progress: client.post(f"/api/v1/worker/jobs/{ident}/progress", headers=WORKER, json={"progress": progress})
    post({"evaluations_completed": 1, "message": "Candidate evaluated"})
    post({"kind": "epoch", "current_candidate": "abc", "epoch": 2, "epochs_total": 5, "epoch_val_accuracy": .5})
    progress = status(client, ident)["progress"]
    assert progress["epoch"] == 2 and progress["evaluations_completed"] == 1 and len(progress["events"]) == 1


def test_throttle_limits_posts():
    now = [0.0]
    throttle = Throttle(2, clock=lambda: now[0])
    seen = []
    for moment in (0, .5, 1.9, 2.0, 3.0, 4.1):
        now[0] = moment
        seen.append(throttle.ready())
    assert seen == [True, False, False, True, False, True]


def test_notes_and_tags_limits_and_ownership(client, monkeypatch):
    ident = make_experiment(client)
    patch = lambda body: client.patch(f"/api/v1/experiments/{ident}", headers=USER, json=body)
    saved = patch({"notes": "best so far", "tags": [" Baseline ", "baseline", "", "night run"]}).json()
    assert saved["notes"] == "best so far" and saved["tags"] == ["Baseline", "night run"]
    assert patch({"tags": ["x"]}).json()["notes"] == "best so far"
    assert patch({"notes": "n" * 4001}).status_code == 422
    assert patch({"tags": ["t" * 31]}).status_code == 422
    assert patch({"tags": [str(i) for i in range(11)]}).status_code == 422
    with SessionLocal() as session:
        session.get(ExperimentRecord, ident).owner_id = "somebody-else"
        session.commit()
    assert patch({"notes": "mine now"}).status_code == 404


def test_email_is_off_by_default_and_failures_stay_quiet(monkeypatch, caplog):
    monkeypatch.delenv("EVOLVE_SMTP_HOST", raising=False)
    assert notify.send_run_email("a@example.test", "run", "completed") is False
    monkeypatch.setenv("EVOLVE_SMTP_HOST", "mail.invalid")
    monkeypatch.setenv("EVOLVE_SMTP_FROM", "evolve@example.test")
    monkeypatch.setenv("EVOLVE_SMTP_PASSWORD", "do-not-log")

    def refuse(*args, **kwargs):
        raise OSError("no server")

    monkeypatch.setattr(notify.smtplib, "SMTP", refuse)
    assert notify.send_run_email("a@example.test", "run", "failed") is False
    assert "do-not-log" not in caplog.text


@pytest.mark.parametrize("algorithm", ["random_search", "genetic_algorithm", "hill_climbing",
                                       "simulated_annealing", "nsga2"])
def test_retry_continues_without_retraining_finished_candidates(client, monkeypatch, algorithm):
    monkeypatch.setattr(worker_module.httpx, "Client", lambda **kw: TestClient(app, headers=kw["headers"]))
    real_train = runner_module.train_model
    trained = []

    def train(*args, **kwargs):
        if len(trained) == stop_after[0]:
            raise KeyboardInterrupt
        trained.append(kwargs["genome"].architecture_id)
        return real_train(*args, **kwargs)

    monkeypatch.setattr(runner_module, "train_model", train)
    stop_after = [2]
    ident = make_experiment(client, algorithm=algorithm)
    worker_module.run_worker(token="worker-test-token", worker_id="w1", once=True)
    stopped = status(client, ident)
    assert stopped["status"] == "cancelled" and stopped["resumable_evaluations"] == 2
    first = list(trained)

    retry = client.post(f"/api/v1/experiments/{ident}/retry", headers=USER).json()
    assert retry["config"]["resume_from"] == ident
    trained.clear()
    stop_after = [99]
    worker_module.run_worker(token="worker-test-token", worker_id="w1", once=True)
    finished = status(client, retry["id"])
    assert finished["status"] == "completed", finished["error"]
    result = finished["result"]
    assert result["resumed_from"] == ident and result["resumed_evaluation_count"] == 2
    assert not set(trained) & set(first)
    assert len(trained) <= 4 - 2
    assert set(first) <= {item["architecture_id"] for item in result["evaluations"]}
    scored = {item["architecture_id"]: item["metrics"]["validation_accuracy"] for item in result["evaluations"]
              if item["status"] == "completed"}
    assert result["best_architecture_id"] in scored
    if algorithm != "nsga2":
        assert scored[result["best_architecture_id"]] == max(scored.values())


def test_worker_waits_for_an_api_that_is_down(monkeypatch):
    calls = []

    class Down:
        def post(self, *args, **kwargs):
            calls.append(1)
            if len(calls) < 3:
                raise worker_module.httpx.ConnectError("refused")
            raise KeyboardInterrupt

    monkeypatch.setattr(worker_module.httpx, "Client", lambda **kwargs: Down())
    with pytest.raises(KeyboardInterrupt):
        worker_module.run_worker(token="worker-test-token", poll_seconds=.01)
    assert len(calls) == 3
