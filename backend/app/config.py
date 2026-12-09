"""Load and validate EVOLVE-NET YAML experiment configuration."""
from pathlib import Path
from typing import Any
import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "experiment": {"name": "phase1_nas_demo", "seed": 42, "output": "experiments"},
    "dataset": {"name": "synthetic-smoke", "path": None, "input_shape": [3, 32, 32],
                "num_classes": 3, "batch_size": 32, "num_workers": 0,
                "validation_fraction": .15, "test_fraction": .15,
                "augmentation": {"horizontal_flip": False}},
    "architecture": {"min_conv": 1, "max_conv": 3, "max_genome_layers": 24,
                     "max_channels": 128, "max_hidden_width": 256},
    "training": {"epochs": 1, "learning_rate": .001, "weight_decay": 0.0,
                 "optimizer": "adam", "early_stopping_patience": 3,
                 "min_delta": 0.0, "monitor": "validation_loss", "max_batches": None},
    "search": {"algorithm": "genetic_algorithm", "population_size": 4, "generations": 2, "mutation_rate": .3,
               "crossover_rate": .7, "elite_count": 1, "evaluation_budget": None,
               "target_accuracy": None, "time_budget_seconds": None, "selection": "tournament"},
    "hardware": {"device": "auto"},
}


def _merge(base, override):
    result = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path=None, overrides=None):
    data = {}
    if path:
        config_path = Path(path)
        if not config_path.is_file(): raise FileNotFoundError(f"Configuration file not found: {config_path}")
        with config_path.open("r", encoding="utf-8") as stream:
            data = yaml.safe_load(stream) or {}
        if not isinstance(data, dict): raise ValueError("Configuration root must be a YAML mapping")
    config = _merge(_merge(DEFAULT_CONFIG, data), overrides or {})
    required_sections = ("experiment", "dataset", "architecture", "training", "search", "hardware")
    missing = [section for section in required_sections if not isinstance(config.get(section), dict)]
    if missing: raise ValueError(f"Missing configuration sections: {', '.join(missing)}")
    algorithm=config["search"].get("algorithm","genetic_algorithm")
    supported=("genetic_algorithm","genetic-algorithm","genetic","random","random_search",
               "hill_climbing","simulated_annealing","nsga2")
    if algorithm not in supported:
        raise ValueError(f"Unsupported search algorithm {algorithm!r}; choose from {', '.join(supported)}")
    objectives=config["search"].get("objectives",["accuracy"])
    if not isinstance(objectives,list) or not objectives:
        raise ValueError("search.objectives must be a non-empty list")
    from .nas.objectives import resolve_objectives
    resolve_objectives(objectives)
    split=config["dataset"]
    val=float(split.get("validation_fraction",.15)); test=float(split.get("test_fraction",.15))
    if val < 0 or test < 0 or val+test >= 1:
        raise ValueError("Dataset validation/test fractions must be nonnegative and sum to less than one")
    return config
