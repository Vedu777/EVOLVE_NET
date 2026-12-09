"""Reusable selection-policy contract used by scalar and Pareto search."""
from abc import ABC, abstractmethod
import random

from .objectives import crowding_distance, non_dominated_sort


class SelectionPolicy(ABC):
    @abstractmethod
    def select(self, candidates, count, *, rng, fitness=None, objectives=None,
               replacement=False):
        """Choose candidates; replacement=True permits repeated choices (parent sampling)."""


class ScalarSelection(SelectionPolicy):
    """Best-first survivor selection and tournament/rank parent selection."""
    def __init__(self, mode="tournament", tournament_size=3):
        if mode not in ("tournament", "rank", "best"):
            raise ValueError("selection mode must be tournament, rank, or best")
        if tournament_size < 2:
            raise ValueError("tournament_size must be at least 2")
        self.mode, self.tournament_size = mode, tournament_size

    def select(self, candidates, count, *, rng, fitness=None, objectives=None,
               replacement=False):
        if count < 0 or (not replacement and count > len(candidates)):
            raise ValueError("Invalid selection count")
        if count == 0:
            return []
        if not candidates:
            raise ValueError("Cannot select from an empty candidate set")
        score = fitness or (lambda candidate: candidate.get("fitness", float("-inf")))
        ranked = sorted(candidates, key=score, reverse=True)
        if not replacement:
            return ranked[:count]
        if self.mode == "best":
            return [ranked[0] for _ in range(count)]
        if self.mode == "rank":
            pool = ranked[:max(1, (len(ranked)+1)//2)]
            return [rng.choice(pool) for _ in range(count)]
        selected = []
        for _ in range(count):
            contenders = rng.choices(ranked, k=min(self.tournament_size, len(ranked)))
            selected.append(max(contenders, key=score))
        return selected


class ParetoSelection(SelectionPolicy):
    """NSGA-II rank/crowding tournament and survivor replacement policy."""
    def _rank_and_distance(self, candidates, objectives):
        metrics = [candidate["metrics"] if "metrics" in candidate else candidate
                   for candidate in candidates]
        fronts, ranks = non_dominated_sort(metrics, objectives)
        rank_for = {index: rank for rank, front in enumerate(fronts) for index in front}
        distance_for = {}
        for front in fronts:
            distance_for.update(crowding_distance(metrics, front, objectives))
        return rank_for, distance_for

    def select(self, candidates, count, *, rng, fitness=None, objectives=None,
               replacement=False):
        if objectives is None or not candidates:
            raise ValueError("Pareto selection needs candidates and objectives")
        if count < 0 or (not replacement and count > len(candidates)):
            raise ValueError("Invalid selection count")
        ranks, distances = self._rank_and_distance(candidates, objectives)
        if replacement:
            selected = []
            for _ in range(count):
                a, b = rng.sample(range(len(candidates)), k=2) if len(candidates) > 1 else (0, 0)
                winner = a if (ranks[a], -distances[a]) < (ranks[b], -distances[b]) else b
                selected.append(candidates[winner])
            return selected
        ordered = sorted(range(len(candidates)), key=lambda i: (ranks[i], -distances[i]))
        return [candidates[i] for i in ordered[:count]]


def default_rng(seed=None):
    return random.Random(seed)
