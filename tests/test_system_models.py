import hashlib
import json

from fastapi.testclient import TestClient

from backend.app.api.app import app
from backend.app.nas.system_report import leave_one_group_out, ranking_quality


def test_report_route_requires_login_redacts_paths_and_flags_stale(monkeypatch, tmp_path):
    monkeypatch.setenv("EVOLVE_API_TOKEN", "report-token")
    report = tmp_path / "report.json"
    monkeypatch.setenv("EVOLVE_MODEL_REPORT_PATH", str(report))
    client = TestClient(app)
    headers = {"Authorization": "Bearer report-token"}
    missing = client.get("/api/v1/system-models", headers=headers)
    assert missing.status_code == 404 and "evaluate_system_models" in missing.json()["detail"]
    model = tmp_path / "controller.joblib"
    model.write_bytes(b"one")
    report.write_text(json.dumps({"controller": {"artifact_path": model.as_posix(), "sha256": hashlib.sha256(b"one").hexdigest()}}))
    body = client.get("/api/v1/system-models", headers=headers).json()
    assert body["stale"] is False and "artifact_path" not in body["controller"]
    model.write_bytes(b"two")
    assert client.get("/api/v1/system-models", headers=headers).json()["stale"] is True
    assert client.get("/api/v1/system-models", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_leave_one_group_out_counts_ties_only_for_regret():
    from sklearn.dummy import DummyClassifier
    from sklearn.pipeline import Pipeline

    def row(group, targets, outcomes, stage="initial"):
        return {"problem_group": group, "target_strategies": targets, "strategy_outcomes": outcomes,
                "decision_stage": stage, "features": {"size": 1}}

    rows = [row("a", ["x"], {"x": .9, "random_search": .8}), row("b", ["random_search"], {"x": .5, "random_search": .7}),
            row("c", ["x", "random_search"], {"x": .6, "random_search": .6}),
            row("a", ["x"], {}, "dynamic_switching"), row("b", ["random_search"], {}, "dynamic_switching"),
            row("c", ["x"], {}, "dynamic_switching"),
            # a group without an initial decision only adds training rows
            row("d", ["x"], {}, "dynamic_switching"), row("d", ["random_search"], {}, "dynamic_switching")]
    from sklearn.feature_extraction import DictVectorizer
    result = leave_one_group_out(rows, Pipeline([("features", DictVectorizer()), ("model", DummyClassifier())]))
    assert (result["problem_count"], result["classified_count"], result["tied_count"]) == (3, 2, 1)
    assert set(result["mean_regret"]) == {"controller", "random_search", "random_guess"}
    # A label that exists only in the held-out group can never be predicted for it.
    only_there = rows + [row("z", ["secret"], {"secret": 1.0, "x": .1})]
    leaked = leave_one_group_out(only_there, Pipeline([("features", DictVectorizer()), ("model", DummyClassifier())]))
    matrix = leaked["confusion_matrix"]
    assert sum(line[matrix["labels"].index("secret")] for line in matrix["matrix"]) == 0


def test_ranking_quality_is_measured_inside_each_task():
    rows = [{"task_signature": "t", "architecture_id": str(i), "value": i / 10} for i in range(10)]
    perfect = ranking_quality(rows, [r["value"] for r in rows], "max")
    assert round(perfect["spearman"], 6) == 1 and perfect["top_k_hit_rate"] == 1.0
    reverse = ranking_quality(rows, [-r["value"] for r in rows], "max")
    assert round(reverse["spearman"], 6) == -1 and reverse["top_k_hit_rate"] == 0.0
