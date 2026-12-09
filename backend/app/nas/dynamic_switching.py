"""Switch checkpoints and explicit candidate transfer helpers for adaptive runs."""
from dataclasses import dataclass

from .genome import Genome, validate_genome


@dataclass
class SwitchingConfig:
    evaluation_interval: int = 5
    minimum_evaluations: int = 10
    cooldown_evaluations: int = 10
    maximum_switches: int = 2
    minimum_remaining_budget: int = 5
    minimum_confidence: float = 0.65

    def __post_init__(self):
        if min(self.evaluation_interval, self.minimum_evaluations,
               self.cooldown_evaluations, self.minimum_remaining_budget) < 1:
            raise ValueError("Switch intervals and budget thresholds must be positive")
        if self.maximum_switches < 0 or not 0 <= self.minimum_confidence <= 1:
            raise ValueError("Invalid switch limit or confidence threshold")


class SwitchingPolicy:
    def __init__(self, config=None):
        self.config = config or SwitchingConfig()
        self.transitions = []

    def checkpoint_due(self, evaluation_count, budget_remaining):
        cfg = self.config
        if evaluation_count < cfg.minimum_evaluations or budget_remaining < cfg.minimum_remaining_budget:
            return False
        if not self.transitions:
            return evaluation_count % cfg.evaluation_interval == 0
        last = self.transitions[-1]["evaluation_count"]
        return evaluation_count-last >= max(cfg.cooldown_evaluations, cfg.evaluation_interval)

    def decide(self, *, current_strategy, controller_decision, evaluation_count,
               budget_remaining, search_state, reason="scheduled_controller_checkpoint"):
        if not self.checkpoint_due(evaluation_count, budget_remaining):
            return {"switch": False, "reason": "checkpoint_or_budget_guard"}
        if len(self.transitions) >= self.config.maximum_switches:
            return {"switch": False, "reason": "maximum_switches_reached"}
        target = controller_decision.get("selected_strategy")
        confidence = controller_decision.get("confidence")
        if not target or target == current_strategy:
            return {"switch": False, "reason": "no_alternative_recommended"}
        if confidence is None or confidence < self.config.minimum_confidence:
            return {"switch": False, "reason": "controller_uncertainty", "confidence": confidence}
        transition = {"previous_strategy": current_strategy, "new_strategy": target,
                      "evaluation_count": int(evaluation_count),
                      "best_fitness": search_state.get("best_fitness"),
                      "improvement_rate": search_state.get("recent_improvement"),
                      "diversity": search_state.get("unique_genome_ratio"),
                      "budget_remaining": int(budget_remaining),
                      "controller_prediction": controller_decision,
                      "confidence": confidence, "reason": reason,
                      "transition_success": None, "transferred_candidates": 0}
        return {"switch": True, "transition": transition}

    def record_transition(self, transition):
        self.transitions.append(dict(transition))


def transfer_candidates(evaluations, *, max_channels=512, max_width=2048, max_depth=24,
                        limit=None, source_evaluation_fingerprint=None,
                        destination_evaluation_fingerprint=None):
    """Preserve valid unique evaluated candidates across algorithm boundaries."""
    seen, transferred = set(), []
    ordered = sorted(evaluations or [], key=lambda row: row.get("evaluation_index", 0))
    # Keep the best scored records first, then preserve the best candidate explicitly.
    ordered.sort(key=lambda row: (row.get("status") == "completed",
                                  float((row.get("metrics") or {}).get("validation_accuracy", -1))),
                 reverse=True)
    for row in ordered:
        raw = row.get("genome")
        if not isinstance(raw, dict): continue
        try:
            genome = Genome.from_dict(raw)
            validate_genome(genome, max_channels=max_channels, max_width=max_width, max_depth=max_depth)
        except (KeyError, TypeError, ValueError):
            continue
        if genome.architecture_id in seen: continue
        seen.add(genome.architecture_id)
        transferred.append({"genome": genome.to_dict(), "architecture_id": genome.architecture_id,
                            "metrics": (row.get("metrics") if row.get("status") == "completed" and
                                source_evaluation_fingerprint is not None and
                                source_evaluation_fingerprint == destination_evaluation_fingerprint else None),
                            "source_status": row.get("status")})
        if limit is not None and len(transferred) >= limit: break
    return transferred
