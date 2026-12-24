"""Interval arithmetic, matching rules and the strategy comparison route."""
import pytest
from fastapi.testclient import TestClient

from backend.app.api.app import app
from backend.app.api.evidence import NO_DIFFERENCE, compare_strategies, interval
from backend.app.database import Base, SessionLocal, engine
from backend.app.db_models import DatasetRecord, ExperimentRecord


def run(algorithm, seed, accuracy, **config):
    settings = {"algorithm": algorithm, "evaluation_budget": 8, "epochs": 2, "split_seed": 1, "seed": seed, **config}
    return {"id": f"{algorithm}-{seed}-{accuracy}", "algorithm": algorithm, "config": settings, "seed": seed,
            "test_accuracy": accuracy}


def test_interval_matches_known_values():
    result = interval([1, 2, 3, 4, 5])
    assert result["mean"] == 3 and result["std"] == pytest.approx(1.5811, abs=1e-4)
    # t(0.975, 4) = 2.776, standard error 0.7071
    assert (result["ci_low"], result["ci_high"]) == (pytest.approx(1.037, abs=1e-3), pytest.approx(4.963, abs=1e-3))
    assert interval([.5, .6])["ci_low"] is None and interval([])["mean"] is None


def test_a_winner_needs_five_matched_seeds_and_separate_intervals():
    def verdict(seeds, gap):
        runs = [run("random_search", s, .5 + s / 1000) for s in range(seeds)]
        runs += [run("genetic_algorithm", s, .5 + gap + s / 1000) for s in range(seeds)]
        return compare_strategies(runs)["pairs"][0]["verdict"]

    assert verdict(5, .2) == "genetic algorithm scored higher than random search"
    assert verdict(4, .2) == NO_DIFFERENCE
    assert verdict(5, .001) == NO_DIFFERENCE


def test_only_matching_settings_are_compared():
    runs = [run("random_search", 1, .5), run("genetic_algorithm", 1, .6), run("nsga2", 1, .9, epochs=50),
            run("hill_climbing", 1, .9, resume_from="x")]
    result = compare_strategies(runs)
    assert [item["strategy"] for item in result["strategies"]] == ["genetic_algorithm", "random_search"]
    reasons = " | ".join(item["reason"] for item in result["unmatched"])
    assert "epochs is 50, not 2" in reasons and "Continued from an earlier run" in reasons


def test_repeated_seed_counts_once_and_newest_wins():
    result = compare_strategies([run("random_search", 1, .9), run("random_search", 1, .1)])
    assert result["strategies"][0]["n"] == 1 and result["strategies"][0]["mean"] == .9
    assert compare_strategies([])["matched_settings"] is None


def test_route_is_owner_scoped(monkeypatch):
    Base.metadata.create_all(bind=engine)
    monkeypatch.setenv("EVOLVE_API_TOKEN", "user-test-token")
    with SessionLocal() as session:
        dataset = DatasetRecord(owner_id="api-token-user", name="evidence", path=".")
        other = DatasetRecord(owner_id="someone-else", name="private", path=".")
        session.add_all([dataset, other])
        session.commit()
        session.add(ExperimentRecord(owner_id="api-token-user", dataset_id=dataset.id, name="r", algorithm="random_search",
            status="completed", config_json={"algorithm": "random_search", "seed": 3}, result_json={"final_test_metrics": {"accuracy": .7}}))
        session.commit()
        mine, theirs = dataset.id, other.id
    client = TestClient(app)
    headers = {"Authorization": "Bearer user-test-token"}
    body = client.get(f"/api/v1/analytics/strategy-comparison?dataset_id={mine}", headers=headers).json()
    assert body["run_count"] == 1 and body["strategies"][0]["mean"] == .7
    assert client.get(f"/api/v1/analytics/strategy-comparison?dataset_id={theirs}", headers=headers).status_code == 404
