"""Shared search contract and budgeted architecture-search strategies."""
from abc import ABC, abstractmethod
import math
import random
import time

from .generator import mutate, crossover, generator_operator_options
from .genome import validate_genome
from .objectives import (constraint_violations, crowding_distance, dominates,
                         non_dominated_sort, pareto_front, resolve_objectives,
                         scalar_fitness)
from .selection import ScalarSelection, ParetoSelection


class SearchAlgorithm(ABC):
    """Common contract: algorithms ask one evaluator to score validated genomes."""
    def __init__(self, generator, evaluator, *, budget, seed=0, objectives=("accuracy",),
                 weights=None, normalization=None, constraints=None):
        if budget < 1:
            raise ValueError("budget must be positive")
        self.generator, self.evaluator = generator, evaluator
        self.budget, self.seed = int(budget), int(seed)
        self.objectives = resolve_objectives(objectives)
        self.weights, self.normalization = weights or {}, normalization or {}
        self.constraints = constraints or {}
        self.scalar_selector = ScalarSelection("best")
        self.pareto_selector = ParetoSelection()
        self.rng = random.Random(seed)
        self.evaluations, self.failures, self.history = [], 0, []
        self.started = None
        self._reused = {}

    def seed_evaluations(self, records):
        """Count candidates measured by an earlier run toward the budget without training them."""
        for record in records[:max(0, self.budget - 1)]:
            metrics = record["metrics"]
            violation = constraint_violations(metrics, self.constraints)
            candidate = {"architecture_id": record["architecture_id"], "genome": record["genome"],
                         "status": "infeasible" if violation else "completed", "metrics": metrics,
                         "constraint_violations": violation, "error": None,
                         "objective_values": None if violation else [metrics[o.name] for o in self.objectives],
                         "evaluation_index": self.evaluations_count + 1, "reused": True}
            self.evaluations.append(candidate)
            self._reused[record["architecture_id"]] = candidate

    @abstractmethod
    def run(self):
        raise NotImplementedError

    def _evaluate(self, genome):
        if self.evaluations_count >= self.budget:
            return None
        if genome.architecture_id in self._reused:
            candidate = {**self._reused[genome.architecture_id], "evaluation_index": self.evaluations_count + 1}
            self.evaluations.append(candidate)
            return candidate
        candidate = {"architecture_id": genome.architecture_id, "genome": genome.to_dict(),
                     "status": "failed", "metrics": None, "objective_values": None,
                     "error": None, "evaluation_index": self.evaluations_count + 1}
        try:
            validate_genome(genome, max_channels=self.generator.max_channels,
                            max_width=self.generator.max_width, max_depth=self.generator.max_depth)
        except Exception as exc:
            candidate["status"] = "invalid"
            candidate["error"] = f"{type(exc).__name__}: {exc}"
            self.failures += 1
            self.evaluations.append(candidate)
            return candidate
        try:
            metrics = self.evaluator(genome)
            if not isinstance(metrics, dict) or metrics.get("status", "completed") != "completed":
                raise ValueError("Evaluator did not return a completed metrics mapping")
            violation = constraint_violations(metrics, self.constraints)
            candidate["metrics"] = metrics
            candidate["constraint_violations"] = violation
            if violation:
                candidate["status"] = "infeasible"
            else:
                candidate["objective_values"] = list(
                    metrics[o.name] for o in self.objectives)
                candidate["status"] = "completed"
        except Exception as exc:
            candidate["error"] = f"{type(exc).__name__}: {exc}"
            self.failures += 1
        self.evaluations.append(candidate)
        return candidate

    @property
    def evaluations_count(self):
        return len(self.evaluations)

    def _fitness(self, candidate):
        if not candidate or candidate["status"] != "completed":
            return -math.inf
        if len(self.objectives) > 1:
            primary = self.objectives[0]
            value = candidate["metrics"][primary.name]
            return float(value) if primary.direction == "max" else -float(value)
        return scalar_fitness(candidate["metrics"], self.objectives,
                              self.weights, self.normalization)

    def _result(self, *, best=None, termination="evaluation_budget", extra=None):
        elapsed = time.monotonic() - self.started
        successful = [item for item in self.evaluations if item["status"] == "completed"]
        if successful and (best is None or self._reused):
            best = max(successful, key=self._fitness)
        front = pareto_front([item["metrics"] for item in successful], self.objectives)
        front_metric_ids = {id(candidate) for candidate in front}
        front_records = [candidate for candidate in successful
                         if id(candidate["metrics"]) in front_metric_ids]
        state = {"algorithm": self.name, "iteration": len(self.history),
                 "evaluated_candidates": self.evaluations_count,
                 "evaluation_budget": self.budget,
                 "budget_remaining": max(0, self.budget - self.evaluations_count),
                 "search_duration_seconds": elapsed, "candidate_failures": self.failures,
                 "termination_status": termination,
                 "best_candidate": best["architecture_id"] if best else None,
                 "pareto_front": [item["architecture_id"] for item in front_records]}
        result = {"algorithm": self.name, "best_candidate": best,
                 "best_genome": None if best is None else best["genome"],
                 "best_result": None if best is None else best["metrics"],
                 "evaluations": list(self.evaluations), "history": list(self.history),
                 "search_state": state, "termination_reason": termination,
                 "evaluation_count": self.evaluations_count,
                 "search_duration_seconds": elapsed, "pareto_front": front_records}
        if extra:
            result.update(extra)
        return result

    def get_search_state(self):
        successful = [item for item in self.evaluations if item["status"] == "completed"]
        best = max(successful, key=self._fitness) if successful else None
        return {"algorithm": self.name, "iteration": len(self.history),
                "evaluated_candidates": self.evaluations_count,
                "evaluation_budget": self.budget,
                "budget_remaining": self.budget-self.evaluations_count,
                "search_duration_seconds": 0 if self.started is None else time.monotonic()-self.started,
                "candidate_failures": self.failures,
                "best_candidate": None if best is None else best["architecture_id"],
                "candidate_pool": [item["architecture_id"] for item in self.evaluations]}


class RandomSearch(SearchAlgorithm):
    name = "random_search"

    def run(self):
        self.started = time.monotonic()
        while self.evaluations_count < self.budget:
            genome = self.generator.generate()
            candidate = self._evaluate(genome)
            self.history.append({"iteration": self.evaluations_count,
                                 "candidate": candidate["architecture_id"],
                                 "fitness": self._fitness(candidate),
                                 "status": candidate["status"]})
        return self._result()


class HillClimbing(SearchAlgorithm):
    name = "hill_climbing"

    def __init__(self, *args, neighborhood_size=4, max_restarts=2,
                 unsuccessful_iterations=5, **kwargs):
        super().__init__(*args, **kwargs)
        if neighborhood_size < 1 or max_restarts < 0 or unsuccessful_iterations < 1:
            raise ValueError("Invalid hill-climbing neighborhood or restart settings")
        self.neighborhood_size = neighborhood_size
        self.max_restarts = max_restarts
        self.max_unsuccessful = unsuccessful_iterations
        self._validate_scalar_objectives()

    def _validate_scalar_objectives(self):
        if len(self.objectives) > 1 and any(o.name not in self.normalization for o in self.objectives):
            raise ValueError("Multi-objective Hill Climbing needs normalization scales for every objective")

    def _fitness(self, candidate):
        if len(self.objectives) > 1 and candidate and candidate["status"] == "completed":
            return scalar_fitness(candidate["metrics"], self.objectives,
                                  self.weights, self.normalization)
        return super()._fitness(candidate)

    def run(self):
        self.started = time.monotonic()
        current = self._evaluate(self.generator.generate())
        best = current if current and current["status"] == "completed" else None
        stale = restarts = 0
        while self.evaluations_count < self.budget:
            if current is None or current["status"] != "completed":
                stale = self.max_unsuccessful
            if stale >= self.max_unsuccessful and restarts < self.max_restarts and self.evaluations_count < self.budget:
                current = self._evaluate(self.generator.generate())
                restarts += 1
                stale = 0
            elif stale >= self.max_unsuccessful and restarts >= self.max_restarts:
                break
            if current is None or current["status"] != "completed":
                if restarts >= self.max_restarts:
                    break
                continue
            neighbors = []
            for _ in range(self.neighborhood_size):
                if self.evaluations_count >= self.budget:
                    break
                genome = mutate(current_genome(current), self.rng,
                                max_channels=self.generator.max_channels,
                                max_width=self.generator.max_width,
                                max_depth=self.generator.max_depth,
                                **generator_operator_options(self.generator))
                if genome.architecture_id == current["architecture_id"]:
                    continue
                item = self._evaluate(genome)
                if item:
                    neighbors.append(item)
            candidates = [item for item in neighbors if item["status"] == "completed"]
            improved = (self.scalar_selector.select(candidates,1,rng=self.rng,
                        fitness=self._fitness)[0] if candidates else None)
            if improved and self._fitness(improved) > self._fitness(current):
                current = improved
                stale = 0
                if best is None or self._fitness(current) > self._fitness(best):
                    best = current
            else:
                stale += 1
            self.history.append({"iteration": len(self.history), "current": current["architecture_id"],
                                 "best": None if best is None else best["architecture_id"],
                                 "neighborhood_evaluations": len(neighbors),
                                 "unsuccessful_iterations": stale, "restarts": restarts})
        return self._result(best=best, extra={"restart_count": restarts})


def current_genome(candidate):
    from .genome import Genome
    return Genome.from_dict(candidate["genome"])


class SimulatedAnnealing(SearchAlgorithm):
    name = "simulated_annealing"

    def __init__(self, *args, initial_temperature=1.0, final_temperature=0.01,
                 cooling_rate=0.95, neighborhood_size=1, **kwargs):
        super().__init__(*args, **kwargs)
        if initial_temperature <= final_temperature or final_temperature <= 0:
            raise ValueError("Require initial_temperature > final_temperature > 0")
        if not 0 < cooling_rate < 1 or neighborhood_size < 1:
            raise ValueError("cooling_rate must be in (0,1) and neighborhood_size positive")
        self.initial_temperature, self.final_temperature = initial_temperature, final_temperature
        self.cooling_rate, self.neighborhood_size = cooling_rate, neighborhood_size
        if len(self.objectives) > 1 and any(o.name not in self.normalization for o in self.objectives):
            raise ValueError("Multi-objective Simulated Annealing needs normalization scales for every objective")

    def _fitness(self, candidate):
        if len(self.objectives) > 1 and candidate and candidate["status"] == "completed":
            return scalar_fitness(candidate["metrics"], self.objectives,
                                  self.weights, self.normalization)
        return super()._fitness(candidate)

    def _accept_delta(self, delta, temperature):
        """Delta is new cost minus current cost; positive deltas are accepted probabilistically."""
        if delta <= 0:
            return True
        probability = math.exp(-delta / temperature)
        return self.rng.random() < probability

    def run(self):
        self.started = time.monotonic()
        current = self._evaluate(self.generator.generate())
        best = current if current and current["status"] == "completed" else None
        temperature, accepted_worse, rejected = self.initial_temperature, 0, 0
        while (self.evaluations_count < self.budget and
               temperature > self.final_temperature):
            candidates = []
            for _ in range(self.neighborhood_size):
                if self.evaluations_count >= self.budget:
                    break
                parent = current if current and current["status"] == "completed" else None
                genome = self.generator.generate() if parent is None else mutate(
                    current_genome(parent), self.rng,
                    max_channels=self.generator.max_channels,
                    max_width=self.generator.max_width,
                    max_depth=self.generator.max_depth,
                    **generator_operator_options(self.generator))
                if parent and genome.architecture_id == parent["architecture_id"]:
                    continue
                item = self._evaluate(genome)
                if item:
                    candidates.append(item)
            choices=[x for x in candidates if x["status"] == "completed"]
            candidate=(self.scalar_selector.select(choices,1,rng=self.rng,
                        fitness=self._fitness)[0] if choices else None)
            accepted = False
            if candidate is not None:
                if current is None or current["status"] != "completed":
                    accepted = True
                else:
                    delta = self._fitness(current) - self._fitness(candidate)
                    accepted = self._accept_delta(delta, temperature)
                    if delta > 0 and accepted:
                        accepted_worse += 1
                if accepted:
                    current = candidate
                    if best is None or self._fitness(current) > self._fitness(best):
                        best = current
                else:
                    rejected += 1
            self.history.append({"iteration": len(self.history), "temperature": temperature,
                                 "current": None if current is None else current["architecture_id"],
                                 "best": None if best is None else best["architecture_id"],
                                 "accepted": accepted, "accepted_worse": accepted_worse,
                                 "rejected": rejected})
            temperature *= self.cooling_rate
        reason = "evaluation_budget" if self.evaluations_count >= self.budget else "temperature_floor"
        return self._result(best=best, termination=reason,
                            extra={"accepted_worse_candidates": accepted_worse,
                                   "rejected_candidates": rejected})


class NSGA2(SearchAlgorithm):
    name = "nsga2"

    def __init__(self, *args, population_size=8, generations=5,
                 crossover_probability=.8, mutation_probability=.3, **kwargs):
        super().__init__(*args, **kwargs)
        if population_size < 2 or generations < 1:
            raise ValueError("NSGA-II requires population_size >= 2 and generations >= 1")
        if not 0 <= crossover_probability <= 1 or not 0 <= mutation_probability <= 1:
            raise ValueError("NSGA-II probabilities must be in [0,1]")
        self.population_size, self.generations = population_size, generations
        self.crossover_probability, self.mutation_probability = crossover_probability, mutation_probability

    def _survivors(self, candidates, size):
        metrics = [x["metrics"] for x in candidates]
        fronts, ranks = non_dominated_sort(metrics, self.objectives)
        selected, rank_by_id, distance_by_id = [], {}, {}
        for rank, front in enumerate(fronts):
            distances = crowding_distance(metrics, front, self.objectives)
            ordered_candidates=self.pareto_selector.select([candidates[i] for i in front],
                len(front),rng=self.rng,objectives=self.objectives,replacement=False)
            candidate_indexes={id(candidates[i]):i for i in front}
            ordered=[candidate_indexes[id(candidate)] for candidate in ordered_candidates]
            for i in front:
                rank_by_id[candidates[i]["architecture_id"]] = rank
                distance_by_id[candidates[i]["architecture_id"]] = distances[i]
            selected.extend(candidates[i] for i in ordered[:max(0, size-len(selected))])
            if len(selected) >= size:
                break
        return selected, rank_by_id, distance_by_id

    def run(self):
        self.started = time.monotonic()
        population = []
        seen = set()
        attempts = 0
        while len(population) < self.population_size and self.evaluations_count < self.budget and attempts < self.population_size*30:
            attempts += 1
            genome = self.generator.generate()
            if genome.architecture_id in seen:
                continue
            seen.add(genome.architecture_id)
            candidate = self._evaluate(genome)
            if candidate and candidate["status"] == "completed":
                population.append(candidate)
        if not population:
            return self._result(termination="no_feasible_candidate")
        for generation in range(self.generations):
            if generation and (self.evaluations_count >= self.budget or len(population) < 2):
                break
            offspring = []
            attempts = 0
            while (len(offspring) < self.population_size and self.evaluations_count < self.budget
                   and attempts < self.population_size * 50):
                attempts += 1
                left, right = self.rng.choices(population, k=2)
                left_g, right_g = current_genome(left), current_genome(right)
                child = (crossover(left_g, right_g, self.rng,
                                   max_channels=self.generator.max_channels,
                                   max_width=self.generator.max_width,
                                   max_depth=self.generator.max_depth)
                         if self.rng.random() < self.crossover_probability else left_g)
                if self.rng.random() < self.mutation_probability:
                    child = mutate(child, self.rng,
                                   max_channels=self.generator.max_channels,
                                   max_width=self.generator.max_width,
                                   max_depth=self.generator.max_depth,
                                   **generator_operator_options(self.generator))
                if child.architecture_id in seen:
                    continue
                seen.add(child.architecture_id)
                candidate = self._evaluate(child)
                if candidate and candidate["status"] == "completed":
                    offspring.append(candidate)
            combined = population + offspring
            if len(combined) >= 2:
                population, ranks, distances = self._survivors(combined, self.population_size)
            else:
                ranks, distances = {}, {}
            generation_front = pareto_front([x["metrics"] for x in population], self.objectives)
            front_metric_ids = {id(x) for x in generation_front}
            self.history.append({"generation": generation,
                                 "evaluations": self.evaluations_count,
                                 "population": [{"architecture_id": x["architecture_id"],
                                     "objectives": x["objective_values"],
                                     "rank": ranks.get(x["architecture_id"]),
                                     "crowding_distance": distances.get(x["architecture_id"])}
                                     for x in population],
                                 "pareto_front": [x["architecture_id"] for x in population
                                                  if id(x["metrics"]) in front_metric_ids]})
            if not offspring:
                break
        front_candidates = pareto_front([x["metrics"] for x in population], self.objectives)
        front_metrics = {id(x) for x in front_candidates}
        front_records = [x for x in population if id(x["metrics"]) in front_metrics]
        best = max(population, key=self._fitness) if population else None
        return self._result(best=best,
                            termination="evaluation_budget" if self.evaluations_count >= self.budget else "max_generations",
                            extra={"population": population, "pareto_front": front_records})
