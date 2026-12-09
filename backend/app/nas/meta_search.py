"""Build labeled meta-search rows only from recorded, real benchmark outcomes."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics

from .phase3_features import extract_search_space_features


DATASET_VERSION = "1.0"


def _problem_key(record):
    material = {key: record.get(key) for key in
                ("dataset", "dataset_path", "training", "search_space_features",
                 "search_space", "objectives", "constraints", "evaluation_budget")}
    # Config identity is useful when benchmark runner stores it; omit random seed and outputs.
    if not any(material.values()):
        config = record.get("config", {})
        material = {key: config.get(key) for key in ("dataset", "architecture", "training", "search")}
        if isinstance(material.get("search"), dict):
            material["search"] = {k:v for k,v in material["search"].items()
                                   if k not in ("seed", "algorithm")}
    return hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode()).hexdigest()


def build_meta_search_dataset(records, *, output_path=None, near_tie_fraction=0.01):
    """Create one labeled example per problem, winner based on recorded accuracy.

    Requires actual run records from controlled experiments. Problems with no successful,
    comparable accuracy outcomes are retained in failure metadata but not labeled.
    """
    groups = defaultdict(list)
    failures=[]
    for record in records:
        if isinstance(record.get("run_summaries"),list): runs=record["run_summaries"]
        elif isinstance(record.get("runs"),list): runs=record["runs"]
        else: runs=[record]
        for run in runs:
            algorithm = run.get("algorithm") or run.get("search_algorithm")
            # Current phase 2 pilot supports explicit scalar accuracy labels only.
            # Multi-objective results need a separately defined Pareto target protocol.
            objectives=run.get("objectives",record.get("objectives",[]))
            if len(objectives)>1:
                continue
            problem_group=run.get("problem_group") or _problem_key(record)
            observed_count=run.get("evaluation_count")
            configured_budget=run.get("evaluation_budget")
            if (isinstance(observed_count,(int,float)) and isinstance(configured_budget,(int,float))
                    and observed_count>configured_budget):
                failures.append({"problem_group":problem_group,"algorithm":algorithm,
                    "seed":run.get("seed"),"reason":"evaluation_budget_overrun",
                    "evaluation_count":observed_count,"evaluation_budget":configured_budget})
                continue
            candidates = run.get("evaluations", [])
            best_id = run.get("best_architecture_id")
            best = next((item for item in candidates if item.get("architecture_id") == best_id), None)
            metrics = (best or {}).get("metrics") or run.get("best_result") or {}
            score = metrics.get("validation_accuracy", metrics.get("accuracy"))
            if algorithm and isinstance(score, (int, float)) and run.get("status","completed")=="completed":
                groups[problem_group].append((algorithm, float(score), record, run))
            elif algorithm:
                failures.append({"problem_group":problem_group,"algorithm":algorithm,
                    "seed":run.get("seed"),"reason":run.get("error",run.get("status","missing_validation_score"))})
    rows=[]; problem_histories={}
    for key, outcomes in groups.items():
        if len({item[0] for item in outcomes}) < 2:
            failures.append({"problem_group": key, "reason": "fewer_than_two_strategies"})
            continue
        seed_coverage=defaultdict(set)
        for algorithm, _, _, run in outcomes:
            seed_coverage[algorithm].add(run.get("seed"))
        if len({tuple(sorted(values,key=str)) for values in seed_coverage.values()}) > 1:
            failures.append({"problem_group":key,"reason":"unequal_random_seed_coverage",
                "strategy_seed_coverage":{name:sorted(values,key=str) for name,values in seed_coverage.items()}})
            continue
        per_strategy = defaultdict(list)
        for algorithm, score, _, _ in outcomes: per_strategy[algorithm].append(score)
        means = {algorithm: statistics.mean(values) for algorithm, values in per_strategy.items()}
        best_score = max(means.values())
        tied = sorted(algorithm for algorithm, score in means.items()
                      if best_score-score <= near_tie_fraction)
        source = outcomes[0][2]
        config = source.get("config", {})
        # Benchmark metadata may provide direct feature inputs; otherwise extract from run config.
        features = outcomes[0][3].get("search_space_features") or source.get("search_space_features")
        if not features:
            features = extract_search_space_features(config, source.get("dataset")).to_dict()
        histories=[{"algorithm":algorithm,"seed":run.get("seed"),
                    "best_validation_accuracy":score,
                    "evaluation_cost_seconds":run.get("total_evaluation_duration_seconds"),
                    "training_cost_seconds":run.get("total_training_seconds"),
                    "evaluation_count":run.get("evaluation_count"),
                    "evaluation_failures":run.get("evaluation_failures"),
                    "architecture_diversity":run.get("unique_architecture_ratio"),
                    "search_state_snapshots":run.get("search_state_snapshots",[]),
                    "convergence_history":run.get("algorithm_history",[])}
                    for algorithm,score,_,run in outcomes]
        problem_histories[key]={"search_space_features":features,
                "strategy_outcomes":dict(sorted(means.items())),
                "random_seeds":[run.get("seed",source.get("seed")) for _,_,_,run in outcomes],
                "algorithm_performance_history":histories}
        common={"problem_group":key,"target_strategies":tied,"target_score":best_score,
                "strategy_outcomes":dict(sorted(means.items())),
                "dataset_version":DATASET_VERSION}
        # Initial decisions use only problem features. Checkpoint decisions add only the
        # snapshot recorded up to that evaluation and the active strategy identifier.
        rows.append({**common,"decision_context_id":f"{key}:initial","decision_stage":"initial",
                     "features":features})
        for history in histories:
            for snapshot in history["search_state_snapshots"]:
                state=snapshot.get("state_features") or {}
                if not state: continue
                context_features={**features,"live_search_state":state,
                                  "current_strategy":history["algorithm"]}
                rows.append({**common,"decision_context_id":
                    f"{key}:{history['algorithm']}:{history.get('seed')}:{snapshot.get('evaluation_count')}",
                    "decision_stage":"dynamic_switching","features":context_features,
                    "current_strategy":history["algorithm"],
                    "evaluation_count":snapshot.get("evaluation_count")})
    result = {"dataset_version": DATASET_VERSION,
              "created_at": datetime.now(timezone.utc).isoformat(),
              "label_protocol": "mean validation accuracy across seeds per strategy; all strategies within tolerance are tied",
              "model_feature_protocol":"Initial examples use problem features; dynamic examples use problem features plus the state snapshot recorded at that checkpoint and current strategy. Final outcomes are labels/history only, never input features.",
              "split_protocol": "group by problem_group before model fitting; no group crosses partitions",
              "rows": rows, "problem_histories":problem_histories,"excluded": failures}
    if output_path:
        path = Path(output_path); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def split_by_problem(dataset, *, test_fraction=0.2, seed=0):
    groups = sorted({row["problem_group"] for row in dataset.get("rows", [])})
    if len(groups) < 2: raise ValueError("At least two distinct search problems are required for leakage-safe splitting")
    import random
    random.Random(seed).shuffle(groups)
    count = max(1, min(len(groups)-1, round(len(groups)*test_fraction)))
    heldout = set(groups[:count])
    train = [row for row in dataset["rows"] if row["problem_group"] not in heldout]
    test = [row for row in dataset["rows"] if row["problem_group"] in heldout]
    return train, test


def split_train_validation_test_by_problem(dataset, *, test_fraction=0.2,
                                          validation_fraction=0.2, seed=0):
    """Deterministic three-way split where a search problem belongs to one partition."""
    groups = sorted({row["problem_group"] for row in dataset.get("rows", [])})
    if len(groups) < 3:
        raise ValueError("At least three distinct search problems are required for train/validation/test splitting")
    if test_fraction <= 0 or validation_fraction <= 0 or test_fraction+validation_fraction >= 1:
        raise ValueError("Test and validation fractions must be positive and sum to less than one")
    import random
    random.Random(seed).shuffle(groups)
    test_count = max(1, round(len(groups)*test_fraction))
    validation_count = max(1, round(len(groups)*validation_fraction))
    if test_count+validation_count >= len(groups):
        test_count, validation_count = 1, 1
    test_groups, validation_groups = set(groups[:test_count]), set(groups[test_count:test_count+validation_count])
    train_groups = set(groups) - test_groups - validation_groups
    partitions = []
    for selected in (train_groups, validation_groups, test_groups):
        partitions.append([row for row in dataset["rows"] if row["problem_group"] in selected])
    return tuple(partitions)
