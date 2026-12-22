from fastapi.testclient import TestClient

from backend.app.api.app import app, review_thresholds, usable_temperature
from backend.app.database import Base, SessionLocal, engine
from backend.app.db_models import DatasetRecord, ExperimentRecord


def test_low_confidence_rule():
    assert review_thresholds([.9, .05, .05])["needs_review"] is False
    assert review_thresholds([.55, .25, .2])["needs_review"] is True
    result = review_thresholds([.3, .7])
    assert result["top_confidence"] == .7 and round(result["margin"], 6) == .4


def test_temperature_is_applied_only_when_trustworthy():
    fit = lambda temperature, status="fitted_on_validation_fit_partition": {"calibration_fit": {"temperature": temperature, "status": status}}
    assert usable_temperature(fit(1.7)) == 1.7
    assert usable_temperature(fit(.05)) is None and usable_temperature(fit(20)) is None
    assert usable_temperature(fit(1.0, "insufficient_calibration_samples")) is None
    assert usable_temperature(None) is None


def test_review_artifacts_are_owner_scoped_and_path_safe(monkeypatch, tmp_path):
    Base.metadata.create_all(bind=engine)
    monkeypatch.setenv("EVOLVE_API_TOKEN", "review-token")
    monkeypatch.setenv("EVOLVE_ARTIFACT_DIR", str(tmp_path))
    client = TestClient(app)
    headers = {"Authorization": "Bearer review-token"}
    ids = []
    with SessionLocal() as session:
        dataset = DatasetRecord(owner_id="api-token-user", name="review", path="x", metadata_json={})
        session.add(dataset)
        session.commit()
        for owner in ("api-token-user", "someone-else"):
            row = ExperimentRecord(owner_id=owner, dataset_id=dataset.id, name="run", algorithm="random_search", status="completed",
                                   config_json={}, result_json={"review": {"files": ["wrong_0.png", "../secret.png", "model.pt"]}})
            session.add(row)
            session.commit()
            ids.append(row.id)
            folder = tmp_path / "api-runs" / row.id
            folder.mkdir(parents=True)
            for name in ("wrong_0.png", "unlisted.png", "model.pt"):
                (folder / name).write_bytes(b"data")
        dataset_id = dataset.id
    (tmp_path / "api-runs" / "secret.png").write_bytes(b"secret")
    try:
        get = lambda experiment, name, **kw: client.get(f"/api/v1/experiments/{experiment}/artifacts/{name}", **kw).status_code
        assert get(ids[0], "wrong_0.png", headers=headers) == 200
        assert get(ids[0], "wrong_0.png") in (401, 404)  # anonymous callers never see it
        assert get(ids[1], "wrong_0.png", headers=headers) == 404
        for name in ("unlisted.png", "model.pt", "..%2Fsecret.png", "%2E%2E%5Csecret.png"):
            assert get(ids[0], name, headers=headers) == 404, name
    finally:
        with SessionLocal() as session:
            for ident in ids:
                session.delete(session.get(ExperimentRecord, ident))
            session.delete(session.get(DatasetRecord, dataset_id))
            session.commit()
