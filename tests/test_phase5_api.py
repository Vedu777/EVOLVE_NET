from datetime import timedelta
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.api.app import app
from backend.app.database import Base, SessionLocal, engine
from backend.app.db_models import DatasetRecord, ExperimentRecord, utcnow


def test_authenticated_dataset_experiment_worker_lifecycle(tmp_path, monkeypatch):
    Base.metadata.create_all(bind=engine)
    monkeypatch.setenv("EVOLVE_API_TOKEN", "user-test-token")
    monkeypatch.setenv("EVOLVE_WORKER_TOKEN", "worker-test-token")
    artifact_root=tmp_path/"artifacts";run_artifacts=artifact_root/"api-runs"/"pending"
    monkeypatch.setenv("EVOLVE_ARTIFACT_DIR",str(artifact_root))
    monkeypatch.setenv("EVOLVE_DATASET_ROOT", str(tmp_path))
    data = tmp_path / "tiny-disaster"
    for label, color in (("flood", (10, 20, 200)), ("normal", (20, 180, 30))):
        folder = data / label
        folder.mkdir(parents=True)
        for i in range(3):
            Image.new("RGB", (24, 24), color).save(folder / f"{i}.png")
    client = TestClient(app)
    user_headers = {"Authorization": "Bearer user-test-token"}
    worker_headers = {"X-Worker-Token": "worker-test-token"}
    dataset_id = experiment_id = None
    try:
        inspected = client.post("/api/v1/datasets/inspect", headers=user_headers, json={"name": "tiny", "path": "tiny-disaster"})
        assert inspected.status_code == 200
        assert inspected.json()["num_samples"] == 6
        registered = client.post("/api/v1/datasets", headers=user_headers, json={"name": "Tiny disaster", "path": "tiny-disaster"})
        assert registered.status_code == 201, registered.text
        dataset_id = registered.json()["id"]
        created = client.post("/api/v1/experiments", headers=user_headers, json={"name": "API lifecycle", "dataset_id": dataset_id, "evaluation_budget": 2, "population_size": 2})
        assert created.status_code == 202, created.text
        experiment_id = created.json()["id"]
        run_artifacts=artifact_root/"api-runs"/experiment_id;run_artifacts.mkdir(parents=True)
        (run_artifacts/"best.pt").write_bytes(b"test checkpoint")
        (run_artifacts/"best_architecture.json").write_text('{"layers":[]}',encoding="utf-8")
        claim = client.post("/api/v1/worker/jobs/claim", headers=worker_headers, json={"worker_id": "test-worker", "capabilities": ["cpu"]})
        assert claim.status_code == 200
        assert claim.json()["job_id"] == experiment_id
        assert client.post(f"/api/v1/worker/jobs/{experiment_id}/progress", headers=worker_headers, json={"progress": {"evaluations_completed": 1}}).status_code == 200
        assert client.get(f"/api/v1/experiments/{experiment_id}",headers=user_headers).json()["progress"]["events"][-1]["evaluations_completed"]==1
        complete = client.post(f"/api/v1/worker/jobs/{experiment_id}/complete", headers=worker_headers, json={"result": {"evaluations": [{"architecture_id": "a1", "genome": {"layers": []}, "metrics": {"accuracy": 0.75}, "status": "completed"},{"architecture_id": "a1", "genome": {"layers": []}, "metrics": {"accuracy": 0.72}, "status": "completed"}], "observed_pareto_front": ["a1"],"best_architecture_id":"a1","dataset":{"classes":["flood","normal"],"preprocessing":{"color_mode":"RGB"}},"artifacts":{"best_checkpoint":str(run_artifacts/"best.pt"),"best_architecture":str(run_artifacts/"best_architecture.json")}}})
        assert complete.status_code == 200, complete.text
        import io,zipfile
        bundle=client.get(f"/api/v1/experiments/{experiment_id}/export?format=bundle",headers=user_headers)
        assert bundle.status_code==200
        with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
            assert {"model.pt","best_architecture.json","model_metadata.json","README.txt"}<=set(archive.namelist())
            assert str(tmp_path).encode() not in archive.read("model_metadata.json")
        detail = client.get(f"/api/v1/experiments/{experiment_id}", headers=user_headers)
        assert detail.json()["status"] == "completed"
        assert "dataset_path" not in detail.json()["config"]
        summary = client.get("/api/v1/experiments", headers=user_headers).json()["items"][0]["result"]
        assert summary["evaluation_count"] == 2
        assert len(client.get(f"/api/v1/experiments/{experiment_id}/architectures", headers=user_headers).json()["items"]) == 1
        assert len(client.get(f"/api/v1/experiments/{experiment_id}/pareto", headers=user_headers).json()["items"]) == 2
        catalog = client.get("/api/v1/architectures?pareto_only=true", headers=user_headers)
        assert any(item["experiment_id"]==experiment_id and item["architecture_id"]=="a1" for item in catalog.json()["items"])
        assert client.get("/api/v1/experiments", headers={"Authorization": "Bearer someone-else"}).status_code == 401
        failed = ExperimentRecord(owner_id="api-token-user",dataset_id=dataset_id,name="retryable",algorithm="random_search",status="failed",config_json={"evaluation_budget":2},progress_json={})
        with SessionLocal() as session:
            session.add(failed);session.commit();session.refresh(failed);failed_id=failed.id
        retried=client.post(f"/api/v1/experiments/{failed_id}/retry",headers=user_headers)
        assert retried.status_code==202
        assert retried.json()["config"]["retry_of"]==failed_id
        assert retried.json()["status"]=="queued"
    finally:
        with SessionLocal() as session:
            if experiment_id:
                session.query(ExperimentRecord).filter_by(id=experiment_id).delete()
            if "failed_id" in locals():
                session.query(ExperimentRecord).filter(ExperimentRecord.id.in_([failed_id])).delete(synchronize_session=False)
            if "retried" in locals() and retried.status_code==202:
                session.query(ExperimentRecord).filter_by(id=retried.json()["id"]).delete()
            if dataset_id:
                session.query(DatasetRecord).filter_by(id=dataset_id).delete()
            session.commit()


def test_stale_worker_job_is_failed_and_can_be_retried(monkeypatch):
    Base.metadata.create_all(bind=engine)
    monkeypatch.setenv("EVOLVE_API_TOKEN","lease-test-user")
    monkeypatch.setenv("EVOLVE_WORKER_TOKEN","lease-test-worker")
    monkeypatch.setenv("EVOLVE_WORKER_LEASE_SECONDS","60")
    dataset=DatasetRecord(owner_id="api-token-user",name="lease-test",path=".",metadata_json={})
    stale=ExperimentRecord(owner_id="api-token-user",dataset_id="",name="stale job",algorithm="random_search",
        status="running",config_json={"device":"cpu","evaluation_budget":2},progress_json={},heartbeat_at=utcnow()-timedelta(hours=1))
    with SessionLocal() as session:
        session.add(dataset);session.flush();stale.dataset_id=dataset.id;session.add(stale);session.commit();stale_id=stale.id;dataset_id=dataset.id
    client=TestClient(app)
    try:
        claimed=client.post("/api/v1/worker/jobs/claim",headers={"X-Worker-Token":"lease-test-worker"},json={"worker_id":"lease-worker","capabilities":["cpu"]})
        assert claimed.status_code==204
        detail=client.get(f"/api/v1/experiments/{stale_id}",headers={"Authorization":"Bearer lease-test-user"})
        assert detail.json()["status"]=="failed"
        assert "lease expired" in detail.json()["error"]
        retry=client.post(f"/api/v1/experiments/{stale_id}/retry",headers={"Authorization":"Bearer lease-test-user"})
        assert retry.status_code==202
    finally:
        with SessionLocal() as session:
            if "retry" in locals() and retry.status_code==202:
                session.query(ExperimentRecord).filter_by(id=retry.json()["id"]).delete()
            session.query(ExperimentRecord).filter_by(id=stale_id).delete()
            session.query(DatasetRecord).filter_by(id=dataset_id).delete()
            session.commit()
