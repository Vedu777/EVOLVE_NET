from fastapi.testclient import TestClient

from backend.app.api.app import app
from backend.app.database import Base, SessionLocal, engine
from backend.app.db_models import DatasetRecord, ExperimentRecord


def test_timing_is_measured_and_owner_scoped(monkeypatch):
    Base.metadata.create_all(bind=engine)
    monkeypatch.setenv("EVOLVE_API_TOKEN", "timing-token")
    client = TestClient(app)
    headers = {"Authorization": "Bearer timing-token"}
    with SessionLocal() as session:
        mine = DatasetRecord(owner_id="api-token-user", name="timing", path="x", metadata_json={})
        other = DatasetRecord(owner_id="someone-else", name="timing", path="x", metadata_json={})
        session.add_all([mine, other])
        session.commit()
        evaluation = {"status": "completed", "metrics": {"evaluation_duration_seconds": 8.0, "device": "cuda", "training_history": [{}, {}]}}
        run = ExperimentRecord(owner_id="api-token-user", dataset_id=mine.id, name="run", algorithm="random_search", status="completed",
                               config_json={"input_height": 10, "input_width": 10, "batch_size": 4, "epochs": 2, "max_batches": None},
                               result_json={"dataset": {"split": {"train": 30, "validation": 10, "test": 10}}, "evaluations": [evaluation]})
        session.add(run)
        session.commit()
        ids = mine.id, other.id, run.id
    try:
        body = client.get(f"/api/v1/analytics/timing?dataset_id={ids[0]}&device=cuda", headers=headers).json()
        assert body["scope"] == "dataset" and body["based_on_runs"] == 1
        assert body["seconds_per_pixel_image_epoch"] == 8.0 / (2 * 40 * 100)
        cpu = client.get(f"/api/v1/analytics/timing?dataset_id={ids[0]}&device=cpu", headers=headers).json()
        assert cpu["scope"] != "dataset"
        assert client.get(f"/api/v1/analytics/timing?dataset_id={ids[1]}", headers=headers).status_code == 404
    finally:
        with SessionLocal() as session:
            session.delete(session.get(ExperimentRecord, ids[2]))
            for ident in ids[:2]:
                session.delete(session.get(DatasetRecord, ident))
            session.commit()
