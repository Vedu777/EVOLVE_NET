"""Rebuild a Phase 3 matrix manifest from its immutable experiment records."""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.nas.phase3_benchmark import (
    MATRIX_SCHEMA_VERSION,
    _entry_summary,
    _run_key,
    problem_fingerprint,
)


def recover(config_path: str, output: str) -> dict:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    root = Path(output).resolve()
    defaults = config.get("defaults", {})
    problems = config["problems"]
    algorithms = tuple(defaults.get("algorithms", ()))
    seeds = tuple(int(seed) for seed in defaults.get("seeds", ()))
    schedule = {"config": config, "selected_problem_ids": sorted(p["problem_id"] for p in problems),
                "algorithms": algorithms, "seeds": seeds, "evaluation_budget_override": None}
    import hashlib
    fingerprint = hashlib.sha256(json.dumps(schedule, sort_keys=True, default=str).encode()).hexdigest()
    manifest = {"schema_version": MATRIX_SCHEMA_VERSION, "status": "recovered",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "config_fingerprint": fingerprint, "benchmark_configuration": config,
                "problem_fingerprints": {p["problem_id"]: problem_fingerprint(p, defaults) for p in problems},
                "configured_problem_count": len(problems), "runs": {}}
    records_root = root / "run_records"
    pattern = re.compile(r"^phase3_(.+)_(random_search|genetic_algorithm|hill_climbing|simulated_annealing|nsga2)_seed(\d+)_segment(\d+)$")
    for path in records_root.rglob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        experiment_name = record.get("config", {}).get("experiment_name", "")
        match = pattern.match(experiment_name)
        if not match:
            continue
        problem_id, algorithm, _, segment_number = match.groups()
        seed = int(record.get("config", {}).get("seed_protocol", {}).get("split_seed", record.get("seed", 0)))
        key = _run_key(problem_id, algorithm, seed)
        entry = manifest["runs"].setdefault(key, {"problem_id": problem_id, "algorithm": algorithm,
            "seed": seed, "evaluation_budget": int(defaults.get("evaluation_budget", 8)),
            "status": "incomplete", "segments": []})
        entry["segments"].append({"experiment_id": record["experiment_id"],
            "record_path": str(path.resolve()), "status": record.get("status"), "seed": record.get("seed"),
            "evaluation_count": int(record.get("evaluation_count", len(record.get("evaluations", [])))),
            "search_duration_seconds": record.get("search_duration_seconds"),
            "best_architecture_id": record.get("best_architecture_id"),
            "segment_index": int(segment_number)})
    definitions = {p["problem_id"]: p for p in problems}
    for key, entry in manifest["runs"].items():
        entry["segments"].sort(key=lambda part: part["segment_index"])
        budget = int(definitions[entry["problem_id"]].get("evaluation_budget", defaults.get("evaluation_budget", 8)))
        entry["evaluation_budget"] = budget
        count = sum(segment["evaluation_count"] for segment in entry["segments"])
        entry["budget_overrun_evaluations"] = max(0, count-budget)
        entry["status"] = "completed" if count >= budget and any(s["status"] == "completed" for s in entry["segments"]) else "incomplete"
    manifest["runs"] = dict(sorted(manifest["runs"].items()))
    manifest["run_summaries"] = []
    for entry in manifest["runs"].values():
        summary = _entry_summary(entry)
        definition = definitions[entry["problem_id"]]
        summary.update({"problem_group": manifest["problem_fingerprints"][entry["problem_id"]],
            "problem_configuration": definition, "objectives": definition.get("objectives", [definition.get("objective", "validation_accuracy")]),
            "dataset": definition.get("dataset"), "evaluation_budget": entry["evaluation_budget"],
            "budget_overrun_evaluations":entry["budget_overrun_evaluations"]})
        manifest["run_summaries"].append(summary)
    expected = len(problems) * len(algorithms) * len(seeds)
    manifest["recovery"] = {"source": "run_records", "expected_run_count": expected,
                            "found_run_count": len(manifest["runs"])}
    manifest["status"] = "completed" if len(manifest["runs"]) == expected and all(r["status"] == "completed" for r in manifest["runs"].values()) else "incomplete"
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    target = root / "phase3_benchmark.json"
    target.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return {"status": manifest["status"], "runs": len(manifest["runs"]), "expected": expected, "path": str(target)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase3/benchmark_problems.json")
    parser.add_argument("--output", default="experiments/phase3-full")
    args = parser.parse_args()
    print(json.dumps(recover(args.config, args.output), indent=2))
