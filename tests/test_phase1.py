import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import TensorDataset

from backend.app.config import load_config
from backend.app.nas.builder import build_model, model_summary, parameter_count
from backend.app.nas.data import image_folder_dataset, make_loaders, split_indices, tensor_dataset
from backend.app.nas.evaluation import evaluate_model, profile_macs
from backend.app.nas.generator import RandomGenerator, crossover, mutate
from backend.app.nas.genetic_algorithm import GeneticAlgorithm
from backend.app.nas.genome import Genome, LayerGene, validate_genome
from backend.app.nas.runner import run_experiment
from backend.app.nas.storage import ExperimentStore
from backend.app.nas.training import TrainingConfig, train_model


def tiny_genome():
    return Genome((3, 16, 16), 2, [
        LayerGene("conv", {"out_channels": 4, "kernel_size": 3, "padding": 1}),
        LayerGene("relu"), LayerGene("global_avg_pool"), LayerGene("flatten"),
        LayerGene("classifier", {"out_features": 2}),
    ])


def tiny_dataset(n_per_class=6):
    generator = torch.Generator().manual_seed(7)
    images = torch.rand((n_per_class * 2, 3, 16, 16), generator=generator)
    labels = torch.tensor([0] * n_per_class + [1] * n_per_class)
    return TensorDataset(images, labels)


def test_genome_validation_generation_and_genetic_operators():
    generator = RandomGenerator(seed=41)
    genome = generator.generate()
    validate_genome(Genome.from_dict(genome.to_dict()))
    assert genome.architecture_id == Genome.from_dict(genome.to_dict()).architecture_id
    other = RandomGenerator(seed=42).generate()
    for seed in range(30):
        validate_genome(mutate(genome, __import__("random").Random(seed)))
        validate_genome(crossover(genome, other, __import__("random").Random(seed)))
    invalid = genome.clone()
    invalid.layers[-1].params["out_features"] = 99
    with pytest.raises(ValueError, match="match num_classes"):
        validate_genome(invalid)


def test_generator_constraints_and_population_diversity():
    generator = RandomGenerator(seed=101, min_conv=1, max_conv=3,
                                max_channels=64, max_width=128, max_depth=20)
    population = generator.population(30)
    assert len({genome.architecture_id for genome in population}) == 30
    assert len({tuple(gene.type for gene in genome.layers) for genome in population}) > 1
    assert any(gene.type == "residual" for genome in population for gene in genome.layers)
    for genome in population:
        validate_genome(genome, max_depth=20, max_channels=64, max_width=128)
    repeat = RandomGenerator(seed=101, min_conv=1, max_conv=3,
                             max_channels=64, max_width=128, max_depth=20).population(30)
    assert [g.architecture_id for g in repeat] == [g.architecture_id for g in population]


def test_mutation_reaches_the_supported_architecture_changes():
    base = Genome((3, 32, 32), 2, [
        LayerGene("conv", {"out_channels": 16, "kernel_size": 3, "padding": 1}),
        LayerGene("batch_norm"), LayerGene("relu"),
        LayerGene("conv", {"out_channels": 32, "kernel_size": 3, "padding": 1}),
        LayerGene("batch_norm"), LayerGene("gelu"),
        LayerGene("max_pool", {"kernel_size": 2}), LayerGene("global_avg_pool"),
        LayerGene("flatten"), LayerGene("classifier", {"out_features": 2}),
    ])
    signatures = set()
    for seed in range(120):
        child = mutate(base, __import__("random").Random(seed))
        validate_genome(child)
        signatures.add((sum(g.type == "conv" for g in child.layers),
                        tuple(g.params.get("kernel_size") for g in child.layers if g.type == "conv"),
                        tuple(g.params.get("out_channels") for g in child.layers if g.type == "conv"),
                        tuple(g.type for g in child.layers if g.type in ("relu", "leaky_relu", "gelu")),
                        sum(g.type == "linear" for g in child.layers)))
    assert {signature[0] for signature in signatures} >= {1, 2, 3}
    assert any(1 in signature[1] or 5 in signature[1] for signature in signatures)
    assert any(signature[4] == 1 for signature in signatures)
    assert len({signature[2] for signature in signatures}) > 1
    assert len({signature[3] for signature in signatures}) > 1

    dense = base.clone()
    dense.layers[-1:-1] = [LayerGene("linear", {"out_features": 32}), LayerGene("relu"), LayerGene("dropout", {"rate": .1})]
    dropout_rates = {mutate(dense, __import__("random").Random(seed)).layers[-2].params.get("rate")
                     for seed in range(80)
                     if mutate(dense, __import__("random").Random(seed)).layers[-2].type == "dropout"}
    assert len(dropout_rates) > 1
    dense_widths = {gene.params["out_features"]
                    for seed in range(120)
                    for gene in mutate(dense, __import__("random").Random(seed)).layers
                    if gene.type == "linear"}
    assert len(dense_widths) > 1


def test_stratified_split_is_reproducible_disjoint_and_proportional():
    dataset = tiny_dataset(50)
    a = split_indices(dataset, .2, .2, 123)
    b = split_indices(dataset, .2, .2, 123)
    assert a == b
    assert len(set(a[0]) | set(a[1]) | set(a[2])) == len(dataset)
    assert not set(a[0]) & set(a[1])
    assert not set(a[0]) & set(a[2])
    assert not set(a[1]) & set(a[2])
    labels = dataset.tensors[1]
    for split in a:
        assert abs(sum(int(labels[i] == 0) for i in split) / len(split) - .5) <= .03


def test_stratified_split_rejects_insufficient_classes_and_bad_fractions():
    with pytest.raises(ValueError, match="at least 3 samples"):
        split_indices(tiny_dataset(1))
    with pytest.raises(ValueError, match="fractions"):
        split_indices(tiny_dataset(), .6, .5)


def test_missing_or_misaligned_labels_are_rejected():
    class BadLabels:
        targets = [0, 1]
        def __len__(self): return 4
    with pytest.raises(ValueError, match="but 2 labels"):
        split_indices(BadLabels())
    with pytest.raises(ValueError, match="counts differ"):
        tensor_dataset(torch.rand(4, 3, 8, 8), torch.tensor([0, 1]))


def test_image_folder_loading_resizes_and_handles_errors(tmp_path):
    root = tmp_path / "images"
    for label, size in (("cat", (9, 13)), ("dog", (20, 12))):
        folder = root / label
        folder.mkdir(parents=True)
        Image.new("RGB", size, color=(120, 20, 200)).save(folder / "sample.png")
    dataset, metadata = image_folder_dataset(root, (16, 18))
    assert len(dataset) == 2
    assert dataset.tensors[0].shape == (2, 3, 16, 18)
    assert metadata["classes"] == ["cat", "dog"]
    with pytest.raises(ValueError, match="does not exist"):
        image_folder_dataset(tmp_path / "missing")
    (root / "cat" / "broken.png").write_bytes(b"not an image")
    with pytest.raises(ValueError, match="Invalid image"):
        image_folder_dataset(root)


def test_image_folder_rejects_empty_class(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="empty"):
        image_folder_dataset(tmp_path)


def test_image_folder_supports_common_formats(tmp_path):
    folder = tmp_path / "digits"
    folder.mkdir()
    for suffix in ("png", "jpg", "jpeg", "bmp", "webp"):
        Image.new("RGB", (9, 12), color=(3, 200, 70)).save(folder / f"sample.{suffix}")
    dataset, _ = image_folder_dataset(tmp_path)
    assert len(dataset) == 5
    assert dataset.tensors[0].shape == (5, 3, 32, 32)


def test_model_training_evaluation_profile_and_cpu_memory(tmp_path):
    genome = tiny_genome()
    model = build_model(genome)
    output = model(torch.rand(2, 3, 16, 16))
    assert output.shape == (2, 2)
    dataset = tiny_dataset()
    (train, validation, test), split = make_loaders(dataset, batch_size=4, seed=9)
    checkpoint = tmp_path / "model.pt"
    trained = train_model(model, train, validation,
                          TrainingConfig(epochs=1, device="cpu", max_batches=1, optimizer="adamw"), checkpoint,
                          genome=genome)
    assert trained["history"]
    assert checkpoint.exists()
    metrics = evaluate_model(model, validation, device="cpu")
    assert metrics["parameter_count"] > 0
    assert metrics["macs"] > 0
    assert metrics["flops"] == metrics["macs"] * 2
    assert metrics["profiling_status"] == "estimated"
    assert metrics["peak_cuda_memory_allocated_bytes"] is None
    assert metrics["peak_cuda_memory_reserved_bytes"] is None
    assert metrics["cuda_memory_status"] == "unavailable_on_cpu"
    assert metrics["latency_average_seconds"] >= 0
    assert metrics["latency_median_seconds"] >= 0
    summary = model_summary(model)
    assert summary["architecture_id"] == genome.architecture_id
    assert summary["trainable_parameters"] == parameter_count(model)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved["architecture_genome"] == genome.to_dict()
    assert saved["optimizer_state_dict"] is not None
    assert saved["best_epoch"] == trained["best_epoch"]
    assert len(set(split_indices(dataset, seed=9)[0] + split_indices(dataset, seed=9)[1] + split_indices(dataset, seed=9)[2])) == len(dataset)
    assert profile_macs(model, (3, 16, 16))["flops_convention"].startswith("2 FLOPs per MAC")
    json.dumps(metrics)


def test_residual_skip_block_builds_projection_and_preserves_output_shape():
    genome = Genome((3, 16, 16), 2, [
        LayerGene("residual", {"out_channels": 8, "kernel_size": 3, "stride": 2}),
        LayerGene("global_avg_pool"), LayerGene("flatten"),
        LayerGene("classifier", {"out_features": 2}),
    ])
    model = build_model(genome)
    assert model(torch.rand(4, 3, 16, 16)).shape == (4, 2)
    assert isinstance(model.network[0].shortcut, torch.nn.Sequential)
    assert any("ResidualBlock" in row["type"] for row in model_summary(model)["layers"])


def test_training_early_stopping_and_best_epoch(monkeypatch):
    import backend.app.nas.training as training
    validation_losses = iter([1.0, .95, .7])

    def fake_pass(model, loader, loss_fn, device, optimizer=None, max_batches=None):
        if optimizer is not None: return {"loss": .5, "accuracy": .5, "sample_count": 4}
        return {"loss": next(validation_losses), "accuracy": .5, "sample_count": 2}

    monkeypatch.setattr(training, "_pass", fake_pass)
    model = torch.nn.Linear(2, 2)
    loader = [(torch.zeros(2, 2), torch.zeros(2, dtype=torch.long))]
    result = training.train_model(model, loader, loader,
        TrainingConfig(epochs=5, patience=1, min_delta=.1, device="cpu"))
    assert len(result["history"]) == 2
    assert result["best_epoch"] == 1


def test_cuda_memory_metrics_when_cuda_is_available():
    if not torch.cuda.is_available(): pytest.skip("CUDA is unavailable in this environment")
    _, validation, _ = make_loaders(tiny_dataset(), batch_size=4, seed=3)[0]
    metrics = evaluate_model(build_model(tiny_genome()), validation, device="cuda")
    assert metrics["peak_cuda_memory_allocated_bytes"] > 0
    assert metrics["peak_cuda_memory_reserved_bytes"] >= metrics["peak_cuda_memory_allocated_bytes"]


def test_genetic_algorithm_continues_after_candidate_failure():
    generator = RandomGenerator(seed=10)
    population = generator.population(3)
    failing_id = population[0].architecture_id
    called = []

    def evaluator(genome):
        called.append(genome.architecture_id)
        if genome.architecture_id == failing_id:
            raise RuntimeError("candidate broke")
        return {"validation_accuracy": .5}

    result = GeneticAlgorithm(generator, evaluator, population_size=3, seed=3).run(2, population)
    assert len(called) >= 3
    assert result["best_fitness"] == .5


def test_genetic_algorithm_stops_cleanly_when_all_candidates_fail():
    with pytest.raises(RuntimeError, match="All .* candidate evaluations failed"):
        GeneticAlgorithm(RandomGenerator(seed=2), lambda _: (_ for _ in ()).throw(ValueError("bad")),
                         population_size=2).run(1)


def test_genetic_algorithm_budgets_target_and_generation_tracking():
    generator = RandomGenerator(seed=22)
    result = GeneticAlgorithm(generator, lambda _: .5, population_size=2,
                              evaluation_budget=2, seed=2).run(5)
    assert result["evaluation_count"] == 2
    assert result["termination_reason"] == "evaluation_budget"
    assert result["history"][0]["valid_candidates"] == 2
    assert result["history"][0]["failed_candidates"] == 0
    assert result["history"][0]["generation_seconds"] >= 0
    assert len(result["history"][0]["population"]) == 2

    target = GeneticAlgorithm(RandomGenerator(seed=23), lambda _: .8, population_size=2,
                              target_accuracy=.7, seed=2).run(4)
    assert target["termination_reason"] == "target_accuracy"
    assert len(target["history"]) == 1
    import time
    def slow_evaluator(_):
        time.sleep(.02)
        return .5
    timed = GeneticAlgorithm(RandomGenerator(seed=24), slow_evaluator, population_size=2,
                             time_budget_seconds=.01).run(3)
    assert timed["termination_reason"] == "time_budget"
    assert timed["evaluation_count"] == 1


def test_elitism_preserves_best_candidate_across_generations():
    generator = RandomGenerator(seed=221)
    population = generator.population(4)
    best_id = population[2].architecture_id
    scores = {genome.architecture_id: .9 if genome.architecture_id == best_id else .2
              for genome in population}
    result = GeneticAlgorithm(generator, lambda genome: scores.get(genome.architecture_id, .1),
        population_size=4, mutation_rate=0, crossover_rate=0, elite_size=1, seed=1).run(3,population)
    assert result["best_genome"].architecture_id == best_id
    assert result["best_fitness"] == .9


def test_genetic_algorithm_evaluates_offspring_in_later_generations():
    result = GeneticAlgorithm(RandomGenerator(seed=510), lambda genome: len(genome.layers),
        population_size=2, mutation_rate=1, crossover_rate=0, seed=4).run(2)
    assert result["evaluation_count"] > 2
    assert result["history"][1]["evaluations"] > result["history"][0]["evaluations"]


def test_runner_records_failures_and_never_loads_missing_checkpoint(tmp_path, monkeypatch):
    import backend.app.nas.runner as runner
    monkeypatch.setattr(runner, "build_model", lambda _: (_ for _ in ()).throw(ValueError("invalid architecture")))
    with pytest.raises(RuntimeError, match="All .* candidate evaluations failed"):
        runner.run_experiment(output=tmp_path / "failed-runs", population_size=2,
                              generations=1, device="cpu", max_batches=1)
    records = list((tmp_path / "failed-runs").glob("*.json"))
    assert len(records) == 1
    record = json.loads(records[0].read_text())
    assert record["status"] == "failed"
    assert len(record["evaluations"]) == 2
    assert all(entry["status"] == "failed" and "invalid architecture" in entry["error"]
               for entry in record["evaluations"])


def test_experiment_store_roundtrip(tmp_path):
    store = ExperimentStore(tmp_path)
    record = store.create({"seed": 2}, {"name": "tiny"}, seed=2)
    store.append(record["experiment_id"], "evaluations", {"status": "failed"})
    restored = store.get(record["experiment_id"])
    assert restored["evaluations"][0]["status"] == "failed"
    assert (tmp_path / record["experiment_id"]).is_dir()
    store.update(record["experiment_id"], status="completed", best_architecture_id="arch")
    assert len(store.list_experiments(status="completed")) == 1


def test_synthetic_end_to_end_experiment(tmp_path):
    record = run_experiment(output=tmp_path / "runs", seed=5, population_size=2,
                            generations=1, epochs=1, batch_size=32, device="cpu", max_batches=1)
    assert record["status"] == "completed"
    assert record["evaluation_count"] == 2
    assert record["evaluations"]
    assert record["best_architecture_id"]
    assert record["search_space_features"]["schema_version"] == "1.0"
    assert len(record["search_state_snapshots"]) == record["evaluation_count"]
    assert isinstance(record["search_doctor_diagnostics"], list)
    best_eval = next(item for item in record["evaluations"] if item["architecture_id"] == record["best_architecture_id"])
    assert Path(best_eval["metrics"]["checkpoint_path"]).exists()
    assert (tmp_path / "runs" / record["experiment_id"] / "best_architecture.json").exists()
    assert record["final_test_metrics"]["accuracy"] >= 0
    assert (tmp_path / "runs" / record["experiment_id"] / "generation_0000_best.json").exists()
    stored = ExperimentStore(tmp_path / "runs").get_best_architecture(record["experiment_id"])
    assert stored["genome"].architecture_id == record["best_architecture_id"]
    disk_record = json.loads((tmp_path / "runs" / f"{record['experiment_id']}.json").read_text())
    assert len(disk_record["evaluations"]) == 2


def test_yaml_config_loading_and_overrides(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("experiment:\n  seed: 19\nsearch:\n  population_size: 3\n", encoding="utf-8")
    config = load_config(path, {"experiment": {"output": "runs"}, "search": {"generations": 5}})
    assert config["experiment"]["seed"] == 19
    assert config["experiment"]["output"] == "runs"
    assert config["search"]["population_size"] == 3
    assert config["search"]["generations"] == 5


def test_yaml_config_accepts_phase2_algorithm_and_rejects_unknown(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("search:\n  algorithm: nsga2\n", encoding="utf-8")
    assert load_config(path)["search"]["algorithm"] == "nsga2"
    path.write_text("search:\n  algorithm: unknown\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported search algorithm"):
        load_config(path)


@pytest.mark.parametrize("batch_cap", [None, 0])
def test_runner_uses_all_image_folder_batches_by_default(tmp_path, batch_cap):
    root = tmp_path / "labeled-images"
    for label, color in (("class_a", (240, 30, 30)), ("class_b", (30, 30, 240))):
        folder = root / label
        folder.mkdir(parents=True)
        for i in range(6):
            Image.new("RGB", (20 + i, 18), color=color).save(folder / f"{i}.png")
    record = run_experiment(dataset_path=root, output=tmp_path / "full-run", seed=8,
                            population_size=2, generations=1, epochs=1,
                            batch_size=2, device="cpu", max_batches=batch_cap)
    split = record["dataset"]["split"]
    best = next(row for row in record["evaluations"] if row["architecture_id"] == record["best_architecture_id"])
    assert best["metrics"]["history"][0]["train"]["sample_count"] == split["train"]
    assert best["metrics"]["history"][0]["validation"]["sample_count"] == split["validation"]
    assert record["final_test_metrics"]["sample_count"] == split["test"]
