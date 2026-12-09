"""Algorithm-independent search snapshots and architecture diversity metrics."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
import statistics

from .genome import Genome


@dataclass
class SearchStateFeatureVector:
    schema_version: str
    algorithm: str
    evaluation_count: int
    budget_remaining: int
    budget_utilization: float
    best_fitness: float | None
    average_fitness: float | None
    median_fitness: float | None
    fitness_variance: float | None
    recent_improvement: float | None
    long_window_improvement: float | None
    evaluations_since_improvement: int
    unique_genome_ratio: float
    average_pairwise_distance: float
    failure_rate: float
    average_evaluation_cost_seconds: float | None
    total_evaluation_cost_seconds: float
    pareto_front_size: int
    objective_names: list[str]
    objective_directions: list[str]
    best_objective_values: dict
    pareto_objective_ranges: dict
    best_candidate_id: str | None
    best_candidate_genome: dict | None
    best_candidate_metrics: dict | None
    best_candidate_evaluation_cost_seconds: float | None
    invalid_candidate_count: int
    population_average_fitness: float | None
    algorithm_state: dict

    def to_dict(self): return asdict(self)


def _distance(left, right):
    """Normalized edit distance over layer types and gene parameters."""
    a, b = left.get("layers", []), right.get("layers", [])
    width = max(len(a), len(b), 1)
    mismatch = abs(len(a) - len(b))
    for index in range(min(len(a), len(b))):
        la, lb = a[index], b[index]
        keys = set(la) | set(lb)
        mismatch += sum(la.get(key) != lb.get(key) for key in keys) / max(1, len(keys))
    return min(1.0, mismatch / width)


def architecture_diversity(candidates):
    genomes = [item.get("genome") for item in candidates if isinstance(item.get("genome"), dict)]
    if not genomes: return 0.0, 0.0
    unique = {Genome.from_dict(genome).architecture_id for genome in genomes}
    distances = [_distance(genomes[i], genomes[j]) for i in range(len(genomes))
                 for j in range(i + 1, len(genomes))]
    return len(unique) / len(genomes), statistics.mean(distances) if distances else 0.0


def _objective_metric(metrics, name):
    aliases={"validation_accuracy":"accuracy","validation_loss":"loss"}
    value=metrics.get(name)
    return metrics.get(aliases[name]) if value is None and name in aliases else value


def build_search_state(evaluations, *, algorithm, budget, history=None, window=5,
                       pareto_front_size=0, algorithm_state=None,
                       objectives=("validation_accuracy",)):
    from .objectives import resolve_objectives, pareto_front
    resolved=resolve_objectives(objectives)
    objective_names=[item.name for item in resolved]
    directions=[item.direction for item in resolved]
    primary=resolved[0]
    rows = list(evaluations or [])
    successful = [r for r in rows if r.get("status") == "completed"]
    costs=[float((r.get("metrics") or {}).get("evaluation_duration_seconds",
                    (r.get("metrics") or {}).get("training_seconds",0.0))) for r in successful]
    valid_values=[]
    for row in successful:
        metrics=row.get("metrics") or {}
        value=_objective_metric(metrics,primary.name)
        if isinstance(value,(int,float)) and math.isfinite(float(value)):
            valid_values.append((float(value),row))
    best_pair=(max(valid_values,key=lambda pair:pair[0]) if primary.direction=="max" else
               min(valid_values,key=lambda pair:pair[0])) if valid_values else None
    objective_values={}
    pareto_ranges={}
    for objective in resolved:
        values=[float(_objective_metric(row.get("metrics") or {},objective.name)) for row in successful
            if isinstance(_objective_metric(row.get("metrics") or {},objective.name),(int,float)) and
            math.isfinite(float(_objective_metric(row.get("metrics") or {},objective.name)))]
        if values:
            objective_values[objective.name]={"best":max(values) if objective.direction=="max" else min(values),
                "mean":statistics.mean(values),"minimum":min(values),"maximum":max(values),
                "direction":objective.direction}
            pareto_ranges[objective.name]={"minimum":min(values),"maximum":max(values)}
    best_series = []
    best_so_far = None
    for row in rows:
        metrics = row.get("metrics") or {}
        val=_objective_metric(metrics,primary.name)
        if row.get("status")=="completed" and isinstance(val,(int,float)) and math.isfinite(float(val)):
            val=float(val)
            if best_so_far is None or (val>best_so_far if primary.direction=="max" else val<best_so_far):
                best_so_far=val
        best_series.append(best_so_far)
    improvements=[i for i,val in enumerate(best_series) if val is not None and
        (i==0 or best_series[i-1] is None or (val>best_series[i-1] if primary.direction=="max" else val<best_series[i-1]))]
    last_improvement = improvements[-1] if improvements else -1
    recent = [v for v in best_series[-window:] if v is not None]
    longer = [v for v in best_series[-2*window:] if v is not None]
    unique_ratio, distance = architecture_diversity(rows)
    count = len(rows); budget = max(1, int(budget))
    values=[value for value,_ in valid_values]
    front=pareto_front([row.get("metrics",{}) for row in successful],resolved) if len(resolved)>1 else []
    actual_front_size=len(front) if len(resolved)>1 else int(pareto_front_size)
    state_history=list(history or [])
    latest_history=state_history[-1] if state_history else {}
    algorithm_state=dict(algorithm_state or {})
    algorithm_state.setdefault("latest_history",latest_history)
    population_values=algorithm_state.get("population_fitness")
    population_average=(statistics.mean(population_values) if population_values else None)
    best_row=None if best_pair is None or len(resolved)>1 else best_pair[1]
    sign=1 if primary.direction=="max" else -1
    recent_gain=(sign*(recent[-1]-recent[0]) if len(recent)>1 else 0.0 if recent else None)
    long_gain=(sign*(longer[-1]-longer[0]) if len(longer)>1 else 0.0 if longer else None)
    return SearchStateFeatureVector(
        schema_version="1.0", algorithm=str(algorithm), evaluation_count=count,
        budget_remaining=max(0, budget-count), budget_utilization=min(1.0, count/budget),
        best_fitness=(best_pair[0] if best_pair and len(resolved)==1 else None),
        average_fitness=statistics.mean(values) if values and len(resolved)==1 else None,
        median_fitness=statistics.median(values) if values and len(resolved)==1 else None,
        fitness_variance=statistics.pvariance(values) if len(values)>1 and len(resolved)==1 else (0.0 if values and len(resolved)==1 else None),
        recent_improvement=recent_gain,long_window_improvement=long_gain,
        evaluations_since_improvement=count-1-last_improvement if last_improvement >= 0 else count,
        unique_genome_ratio=unique_ratio, average_pairwise_distance=distance,
        failure_rate=sum(r.get("status") in ("failed", "invalid") for r in rows)/max(1,count),
        average_evaluation_cost_seconds=statistics.mean(costs) if costs else None,
        total_evaluation_cost_seconds=sum(costs), pareto_front_size=actual_front_size,
        objective_names=objective_names,objective_directions=directions,
        best_objective_values=objective_values,pareto_objective_ranges=pareto_ranges,
        best_candidate_id=(None if best_row is None else best_row.get("architecture_id")),
        best_candidate_genome=(None if best_row is None else best_row.get("genome")),
        best_candidate_metrics=(None if best_row is None else best_row.get("metrics")),
        best_candidate_evaluation_cost_seconds=(None if best_row is None else
            float((best_row.get("metrics") or {}).get("evaluation_duration_seconds",0.0))),
        invalid_candidate_count=sum(row.get("status") in ("invalid","infeasible") for row in rows),
        population_average_fitness=population_average,algorithm_state=algorithm_state)


def monitoring_snapshot(experiment_id, search_space_features, state, *, best_candidate=None):
    return {"experiment_id": experiment_id,
            "search_space_features": search_space_features,
            "algorithm": state.algorithm, "evaluation_count": state.evaluation_count,
            "state_features": state.to_dict(), "best_candidate": best_candidate,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "budget_remaining": state.budget_remaining,
            "best_fitness": state.best_fitness}
