"""Extra measurements made after the architecture has been chosen.

Nothing in this module can change which architecture was selected.
"""
from dataclasses import replace
from pathlib import Path

from ..core import seed_everything
from .builder import build_model, parameter_count
from .evaluation import evaluate_model
from .genome import Genome, LayerGene, validate_genome
from .training import train_model


def _conv(out, **extra):
    return [LayerGene("conv", {"out_channels": out, "kernel_size": 3, "padding": 1, **extra}), LayerGene("relu", {})]


def _residual(out):
    return LayerGene("residual", {"out_channels": out, "kernel_size": 3, "stride": 1})


def _head(classes):
    return [LayerGene("global_avg_pool", {}), LayerGene("flatten", {}), LayerGene("classifier", {"out_features": classes})]


def _pool():
    return LayerGene("max_pool", {"kernel_size": 2})


def baseline_genomes(input_shape, num_classes, *, max_channels, max_width, max_depth):
    """Fixed reference designs as (name, genome or None, reason it was skipped)."""
    shape = tuple(input_shape)
    designs = [
        ("Plain CNN", [
            [*_conv(16), _pool(), *_conv(32), _pool(), *_conv(64), *_head(num_classes)],
            [*_conv(16), _pool(), *_conv(32), *_head(num_classes)],
        ]),
        ("Small residual network", [
            [_residual(16), _pool(), _residual(32), *_head(num_classes)],
        ]),
    ]
    result = []
    for name, variants in designs:
        reason = None
        for layers in variants:
            genome = Genome(shape, num_classes, layers)
            try:
                validate_genome(genome, max_depth=max_depth, max_channels=max_channels, max_width=max_width)
            except ValueError as exc:
                reason = str(exc)
                continue
            convolutions = sum(layer.type in ("conv", "residual") for layer in layers)
            result.append((f"{name} ({convolutions} {'blocks' if name.startswith('Small') else 'convolutions'})", genome, None))
            break
        else:
            result.append((name, None, f"Does not fit this run's limits: {reason}"))
    return result


def _fit(genome, train_loader, validation_loader, test_loader, config, checkpoint=None):
    seed_everything(config.seed)
    model = build_model(genome)
    training = train_model(model, train_loader, validation_loader, config, checkpoint_path=checkpoint, genome=genome)
    validation = evaluate_model(model, validation_loader, config.device)
    test = evaluate_model(model, test_loader, config.device)
    return model, training, validation, test


def compare_baselines(loaders, config, *, input_shape, num_classes, max_channels, max_width, max_depth):
    """Train every baseline with the same data, settings and seed the search used."""
    rows = []
    for name, genome, reason in baseline_genomes(input_shape, num_classes, max_channels=max_channels,
                                                 max_width=max_width, max_depth=max_depth):
        if genome is None:
            rows.append({"name": name, "skipped": reason})
            continue
        try:
            model, training, validation, test = _fit(genome, *loaders, config)
        except Exception as exc:
            rows.append({"name": name, "skipped": f"Training failed: {type(exc).__name__}: {exc}"})
            continue
        rows.append({"name": name, "parameter_count": parameter_count(model),
                     "model_size_bytes": test["model_size_bytes"],
                     "latency_median_seconds": test["latency_median_seconds"],
                     "validation_accuracy": validation["accuracy"], "test_accuracy": test["accuracy"],
                     "training_seconds": training["training_seconds"]})
    return rows


def final_retrain(genome, loaders, config, epochs, *, search_validation_accuracy, artifact_dir):
    """Retrain the chosen design from scratch; export it only if validation accuracy improved."""
    checkpoint = Path(artifact_dir) / f"{genome.architecture_id}_retrained.pt"
    model, training, validation, test = _fit(genome, *loaders, replace(config, epochs=epochs), checkpoint)
    improved = search_validation_accuracy is None or validation["accuracy"] > search_validation_accuracy
    return model, {"epochs": epochs, "epochs_run": len(training["history"]), "best_epoch": training["best_epoch"],
                   "validation_metrics": validation, "test_metrics": test,
                   "search_validation_accuracy": search_validation_accuracy,
                   "checkpoint_file": checkpoint.name, "exported": bool(improved)}
