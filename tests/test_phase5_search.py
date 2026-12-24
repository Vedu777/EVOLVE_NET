"""Phase 5: training options, median stopping and the richer search space."""
import random

import pytest
import torch

from backend.app.api.schemas import ExperimentCreate
from backend.app.nas.builder import DepthwiseSeparableBlock, build_model
from backend.app.nas.data import make_loaders, tensor_dataset
from backend.app.nas.evaluation import evaluate_model
from backend.app.nas.generator import RandomGenerator, generator_operator_options, mutate
from backend.app.nas.genome import Genome, LayerGene, validate_genome
from backend.app.nas.phase4_memory import build_architecture_record
from backend.app.nas.pruning import should_prune
from backend.app.nas.runner import run_experiment
from backend.app.nas.training import TrainingConfig, train_model
from backend.app.worker import _engine_options

SMALL = dict(input_shape=(3, 16, 16), num_classes=3, seed=11, population_size=3, generations=2, batch_size=8,
             device="cpu", max_channels=32, channel_options=(8, 16), max_width=64, hidden_width_options=(16, 32))


def _data(count=24):
    generator = torch.Generator().manual_seed(1)
    return tensor_dataset(torch.rand((count, 3, 16, 16), generator=generator), torch.arange(count) % 3)


# Recorded from the engine before Phase 5: default settings must keep producing these.
def test_default_search_space_is_unchanged():
    generator = RandomGenerator(seed=5)
    population = generator.population(8)
    assert [g.architecture_id for g in population] == [
        "0e1a92941c33b541", "209c8f60689153b2", "05003d3225cdada5", "acdb63ca891fe088",
        "484fc02c5db54fa6", "f6c9dd3294c85bb1", "6c6755fa2cb8a4ab", "897499b83edf4d80"]
    rng = random.Random(3)
    assert [mutate(g, rng).architecture_id for g in population] == [
        "1e4138334a72e68f", "e840f62dba172c54", "484fc02c5db54fa6", "8ff8cc0fec43f26a",
        "c3f58b5b2e4cf8f3", "ba7ffb135d8a210c", "85c03978fa5b20e3", "fd276594966f5182"]


def test_default_run_reproduces_earlier_numbers(tmp_path):
    result = run_experiment(dataset_name="synthetic-smoke", epochs=2, evaluation_budget=4,
                            algorithm="genetic_algorithm", output=tmp_path, explain=False, **SMALL)
    rows = [(e["architecture_id"], e["metrics"]["validation_loss"]) for e in result["evaluations"] if e.get("metrics")]
    assert [name for name, _ in rows] == ["39c1a9985ecef4d5", "a26127b83f8be542", "9ee0eea2dd04a1a4", "dacf78e9c94a86bd"]
    assert [loss for _, loss in rows] == pytest.approx([1.0977, 1.1068, 1.1081, 1.0858], abs=.002)


def test_schema_defaults_and_limits():
    config = ExperimentCreate(dataset_id="d")
    assert (config.optimizer, config.learning_rate, config.patience, config.kernel_options) == ("adam", .001, 3, [3])
    for bad in (dict(kernel_options=[1]), dict(kernel_options=[]), dict(color_jitter=.9),
                dict(random_crop_padding=99), dict(learning_rate=0), dict(optimizer="rmsprop")):
        with pytest.raises(ValueError):
            ExperimentCreate(dataset_id="d", **bad)
    old_job = _engine_options({})
    assert old_job["patience"] == 3 and old_job["kernel_options"] == (3,) and "layer_types" not in old_job
    assert "depthwise_separable" in _engine_options({"depthwise_separable": True})["layer_types"]


@pytest.mark.parametrize("schedule, expected", [("cosine", [1e-2, 8.5355e-3, 5e-3, 1.4645e-3]),
                                               ("step", [1e-2, 1e-3, 1e-4, 1e-5])])
def test_scheduler_changes_learning_rate(schedule, expected):
    loaders, _ = make_loaders(_data(), batch_size=8)
    model = build_model(RandomGenerator((3, 16, 16), 3, seed=1).generate())
    trained = train_model(model, loaders[0], loaders[1], TrainingConfig(epochs=4, learning_rate=.01, patience=0,
                                                                        device="cpu", lr_scheduler=schedule))
    assert [row["learning_rate"] for row in trained["history"]] == pytest.approx(expected, rel=1e-3)


def test_augmentation_changes_training_images_only():
    dataset = _data()
    plain, _ = make_loaders(dataset, batch_size=64, seed=2)
    changed, _ = make_loaders(dataset, batch_size=64, seed=2, horizontal_flip=True, random_crop_padding=3, color_jitter=.3)
    torch.manual_seed(0)
    before, after = next(iter(plain[0]))[0], next(iter(changed[0]))[0]
    assert before.shape == after.shape and not torch.equal(before, after)
    assert 0 <= after.min() and after.max() <= 1
    for index in (1, 2):
        assert torch.equal(next(iter(plain[index]))[0], next(iter(changed[index]))[0])


def test_median_stopping_rule():
    curves = [[.2, .5, .6], [.3, .6, .7], [.4, .7, .8]]
    assert should_prune(2, .55, curves)
    assert not should_prune(2, .6, curves)          # equal to the median is kept
    assert not should_prune(1, 0.0, curves)         # never after the first epoch
    assert not should_prune(2, 0.0, curves[:2])     # not enough history
    assert not should_prune(3, 0.0, [[.5], [.5], [.5]])


def test_pruned_candidates_are_flagged_and_kept_out_of_memory(tmp_path, monkeypatch):
    calls = []
    def always_after_third(epoch, accuracy, curves, **_):
        calls.append(len(curves))
        return len(curves) >= 3 and epoch >= 2
    monkeypatch.setattr("backend.app.nas.runner.should_prune", always_after_third)
    result = run_experiment(dataset_name="synthetic-smoke", epochs=4, patience=0, evaluation_budget=5,
                            algorithm="random_search", output=tmp_path, explain=False, early_pruning=True, **SMALL)
    metrics = [item["metrics"] for item in result["evaluations"]]
    assert [bool(m.get("pruned")) for m in metrics] == [False, False, False, True, True]
    assert metrics[3]["pruned_at_epoch"] == 2 and len(metrics[3]["history"]) == 2
    assert result["pruned_candidate_count"] == 2 and result["search_seconds_saved_estimate"] > 0
    with pytest.raises(ValueError, match="partly trained"):
        build_architecture_record(result, result["evaluations"][3])


def _separable(kernel=3, stride=2):
    return Genome((3, 16, 16), 4, [
        LayerGene("depthwise_separable", {"out_channels": 8, "kernel_size": kernel, "stride": stride}),
        LayerGene("global_avg_pool"), LayerGene("flatten"), LayerGene("classifier", {"out_features": 4})])


def test_depthwise_block_round_trip_shape_and_macs():
    genome = _separable()
    validate_genome(genome)
    assert Genome.from_dict(genome.to_dict()).architecture_id == genome.architecture_id
    model = build_model(genome)
    assert isinstance(model.network[0], DepthwiseSeparableBlock)
    assert model(torch.zeros(2, 3, 16, 16)).shape == (2, 4)
    loader, _ = make_loaders(tensor_dataset(torch.rand(12, 3, 16, 16), torch.arange(12) % 4), batch_size=4)
    measured = evaluate_model(model, loader[1], "cpu")
    # 8x8 output: depthwise 3x3x3, pointwise 3x8, then the 8x4 classifier.
    assert measured["macs"] == 8 * 8 * (3 * 9) + 8 * 8 * (3 * 8) + 8 * 4
    with pytest.raises(ValueError):
        validate_genome(_separable(kernel=1))


def test_generation_and_mutation_stay_valid_with_new_layers():
    generator = RandomGenerator((3, 32, 32), 4, seed=3, kernel_options=(3, 5, 7), depthwise=True)
    options = generator_operator_options(generator)
    rng = random.Random(9)
    genome, seen = generator.generate(), set()
    for index in range(1000):
        genome = mutate(genome, rng, max_depth=24, **options) if index % 25 else generator.generate()
        validate_genome(genome)
        seen.update(layer.type for layer in genome.layers)
    assert "depthwise_separable" in seen
    build_model(genome)


def test_run_with_new_options(tmp_path):
    options = _engine_options({"optimizer": "sgd", "learning_rate": .05, "lr_scheduler": "cosine", "color_jitter": .2,
                               "horizontal_flip": True, "kernel_options": [3, 5], "depthwise_separable": True})
    result = run_experiment(dataset_name="synthetic-smoke", epochs=2, evaluation_budget=3, algorithm="random_search",
                            output=tmp_path, explain=False, **SMALL, **options)
    config = result["config"] if "config" in result else result
    assert result["status"] == "completed"
    assert config["training"]["optimizer"] == "sgd" and config["training"]["lr_scheduler"] == "cosine"
    assert config["augmentation"]["horizontal_flip"] is True
    assert "depthwise_separable" in config["architecture"]["layer_types"]
