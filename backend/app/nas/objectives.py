"""Objective definitions, constraint checks, scalar fitness, and Pareto utilities."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Objective:
    name: str
    direction: str = "min"

    def __post_init__(self):
        if self.direction not in ("min", "max"):
            raise ValueError("Objective direction must be 'min' or 'max'")


DEFAULT_OBJECTIVES = {
    "accuracy": Objective("validation_accuracy", "max"),
    "validation_accuracy": Objective("validation_accuracy", "max"),
    "robustness": Objective("robustness_accuracy", "max"),
    "robustness_accuracy": Objective("robustness_accuracy", "max"),
    "loss": Objective("validation_loss", "min"),
    "validation_loss": Objective("validation_loss", "min"),
    "latency": Objective("latency_median_seconds", "min"),
    "latency_median_seconds": Objective("latency_median_seconds", "min"),
    "model_size": Objective("model_size_bytes", "min"),
    "model_size_bytes": Objective("model_size_bytes", "min"),
    "memory": Objective("peak_cuda_memory_allocated_bytes", "min"),
    "flops": Objective("flops", "min"),
    "macs": Objective("macs", "min"),
}


def resolve_objectives(names):
    if not names:
        raise ValueError("At least one objective is required")
    result = []
    for name in names:
        if isinstance(name, Objective):
            objective = name
        else:
            try:
                objective = DEFAULT_OBJECTIVES[name]
            except KeyError as exc:
                raise ValueError(f"Unknown objective: {name}") from exc
        if objective in result:
            raise ValueError(f"Duplicate objective: {objective.name}")
        result.append(objective)
    return result


def objective_values(metrics, objectives):
    values = []
    for objective in objectives:
        value = metrics.get(objective.name)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f"Candidate is missing finite objective metric {objective.name!r}")
        values.append(float(value))
    return tuple(values)


def dominates(left, right, objectives):
    """Return whether left Pareto-dominates right; missing/invalid values never dominate."""
    try:
        a, b = objective_values(left, objectives), objective_values(right, objectives)
    except (ValueError, AttributeError):
        return False
    no_worse = all(x <= y if obj.direction == "min" else x >= y
                   for x, y, obj in zip(a, b, objectives))
    strictly_better = any(x < y if obj.direction == "min" else x > y
                          for x, y, obj in zip(a, b, objectives))
    return no_worse and strictly_better


def pareto_front(candidates, objectives):
    """Return the non-dominated subset, preserving input order."""
    front = []
    for index, candidate in enumerate(candidates):
        if any(dominates(other, candidate, objectives)
               for other_index, other in enumerate(candidates) if other_index != index):
            continue
        front.append(candidate)
    return front


def scalar_fitness(metrics, objectives, weights=None, normalization=None):
    """Weighted scalarization; weights are explicit, metrics are optionally scaled by positive ranges."""
    weights = weights or {}
    normalization = normalization or {}
    if len(objectives) > 1 and any(objective.name not in normalization for objective in objectives):
        raise ValueError("Multi-objective scalar fitness requires a normalization scale for every objective")
    values = objective_values(metrics, objectives)
    total = 0.0
    for value, objective in zip(values, objectives):
        weight = float(weights.get(objective.name, 1.0))
        scale = float(normalization.get(objective.name, 1.0))
        if not math.isfinite(weight) or weight < 0 or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Objective weights must be nonnegative and normalization scales positive")
        oriented = value if objective.direction == "min" else -value
        total += weight * oriented / scale
    return -total


def constraint_violations(metrics, constraints):
    """Constraints are hard upper bounds keyed by metric; None-valued metrics are infeasible."""
    violations = {}
    for key, maximum in (constraints or {}).items():
        value = metrics.get(key)
        if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
            violations[key] = "unavailable"
        elif value > maximum:
            violations[key] = {"value": value, "maximum": maximum}
    return violations


def feasible(metrics, constraints=None):
    return not constraint_violations(metrics, constraints)


def zdt1(vector):
    """Evaluate the standard ZDT1 minimization benchmark for NSGA-II validation."""
    if len(vector) < 2 or any(not isinstance(x, (int, float)) or not 0 <= x <= 1
                              or not math.isfinite(x) for x in vector):
        raise ValueError("ZDT1 expects at least two finite decision values in [0,1]")
    f1 = float(vector[0])
    g = 1 + 9 * sum(vector[1:]) / (len(vector)-1)
    f2 = g * (1 - math.sqrt(f1/g))
    return f1, f2


def non_dominated_sort(population, objectives):
    """Return fronts as lists of population indexes and per-index ranks."""
    dominated = [[] for _ in population]
    counts = [0] * len(population)
    first = []
    for p in range(len(population)):
        for q in range(len(population)):
            if p == q:
                continue
            if dominates(population[p], population[q], objectives):
                dominated[p].append(q)
            elif dominates(population[q], population[p], objectives):
                counts[p] += 1
        if counts[p] == 0:
            first.append(p)
    fronts = [first]
    rank = {}
    level = 0
    while level < len(fronts) and fronts[level]:
        following = []
        for p in fronts[level]:
            rank[p] = level
            for q in dominated[p]:
                counts[q] -= 1
                if counts[q] == 0:
                    following.append(q)
        if following:
            fronts.append(following)
        level += 1
    return fronts, rank


def crowding_distance(population, indexes, objectives):
    """Compute NSGA-II crowding distance in normalized per-objective coordinates."""
    distance = {index: 0.0 for index in indexes}
    if len(indexes) <= 2:
        return {index: math.inf for index in indexes}
    for objective in objectives:
        ordered = sorted(indexes, key=lambda i: objective_values(population[i], [objective])[0])
        low = objective_values(population[ordered[0]], [objective])[0]
        high = objective_values(population[ordered[-1]], [objective])[0]
        distance[ordered[0]] = distance[ordered[-1]] = math.inf
        if high == low:
            continue
        for pos in range(1, len(ordered) - 1):
            index = ordered[pos]
            if math.isfinite(distance[index]):
                before = objective_values(population[ordered[pos - 1]], [objective])[0]
                after = objective_values(population[ordered[pos + 1]], [objective])[0]
                distance[index] += abs(after - before) / abs(high - low)
    return distance
