"""Phase 1 scalar fitness; kept separate for future objective extensions."""
import math


def validation_accuracy_fitness(evaluation):
    if isinstance(evaluation, dict):
        if evaluation.get("status", "completed") != "completed": return float("-inf")
        value=evaluation.get("validation_accuracy", evaluation.get("accuracy"))
    else:
        value=evaluation
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Fitness requires a finite validation accuracy")
    return float(value)
