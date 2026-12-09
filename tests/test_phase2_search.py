import math

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from backend.app.nas.generator import RandomGenerator
from backend.app.nas.objectives import (Objective, crowding_distance, dominates,
    non_dominated_sort, pareto_front, scalar_fitness, zdt1)
from backend.app.nas.selection import ParetoSelection, ScalarSelection
from backend.app.nas.zdt_validation import run_zdt1_nsga2
from backend.app.nas.benchmark import aggregate_benchmark, write_visualizations
from backend.app.nas.search import (HillClimbing, NSGA2, RandomSearch,
                                    SimulatedAnnealing, SearchAlgorithm)
from backend.app.nas.evaluation import evaluate_model, evaluate_gaussian_noise_robustness
from backend.app.nas.objectives import constraint_violations


def metrics(genome):
    # Deterministic measurable trade-off for strategy mechanics, not a model-quality claim.
    score = int(genome.architecture_id[:4], 16) / 65535
    return {"status": "completed", "validation_accuracy": score,
            "model_size_bytes": 1000 + int(score * 1000),
            "latency_median_seconds": .001 + score / 1000,
            "macs": 1000 + int(score * 1000)}


def generator(seed):
    return RandomGenerator((1, 16, 16), 2, seed=seed, min_conv=1,
                           max_conv=2, max_channels=32, max_width=32)


@pytest.mark.parametrize("strategy,kwargs", [
    (RandomSearch, {}),
    (HillClimbing, {"neighborhood_size": 2, "max_restarts": 1, "unsuccessful_iterations": 2,
                   "normalization": {"validation_accuracy": 1, "model_size_bytes": 1000}}),
    (SimulatedAnnealing, {"initial_temperature": 1., "final_temperature": .2,
                          "cooling_rate": .5,
                          "normalization": {"validation_accuracy": 1, "model_size_bytes": 1000}}),
    (NSGA2, {"population_size": 3, "generations": 2}),
])
def test_phase2_strategies_obey_budget_and_report_search_state(strategy, kwargs):
    instance = strategy(generator(5), metrics, budget=5, seed=13,
                        objectives=("accuracy", "model_size"), **kwargs)
    assert isinstance(instance, SearchAlgorithm)
    result = instance.run()
    assert result["evaluation_count"] <= 5
    assert result["search_state"]["algorithm"] == instance.name
    assert result["search_state"]["evaluated_candidates"] == result["evaluation_count"]
    assert all(item["status"] == "completed" for item in result["evaluations"])


def test_random_search_reproducible_architecture_sequence():
    def run():
        result = RandomSearch(generator(3), metrics, budget=4, seed=9).run()
        return [item["architecture_id"] for item in result["evaluations"]]
    assert run() == run()


def test_simulated_annealing_improvement_and_probabilistic_worse_acceptance():
    instance = SimulatedAnnealing(generator(2), metrics, budget=2, seed=1,
        initial_temperature=2., final_temperature=.1, cooling_rate=.5)
    assert instance._accept_delta(-.1, .01)
    instance.rng.random = lambda: 0.0
    assert instance._accept_delta(.1, 1.)
    instance.rng.random = lambda: .99
    assert not instance._accept_delta(2., 1.)


def test_pareto_dominance_and_front():
    objectives = [Objective("accuracy", "max"), Objective("latency", "min")]
    a = {"accuracy": .9, "latency": 2}
    b = {"accuracy": .8, "latency": 3}
    tradeoff = {"accuracy": .95, "latency": 5}
    assert dominates(a, b, objectives)
    assert not dominates(a, tradeoff, objectives)
    assert pareto_front([a, b, tradeoff], objectives) == [a, tradeoff]


def test_nsga_sort_crowding_and_directions():
    objectives = [Objective("x", "min"), Objective("y", "min")]
    points = [{"x": 0., "y": 3.}, {"x": 1., "y": 2.},
              {"x": 2., "y": 1.}, {"x": 3., "y": 3.}]
    fronts, ranks = non_dominated_sort(points, objectives)
    assert set(fronts[0]) == {0, 1, 2}
    assert ranks[3] == 1
    distance = crowding_distance(points, fronts[0], objectives)
    assert distance[0] == math.inf and distance[2] == math.inf
    assert distance[1] > 0


def test_zdt1_known_pareto_front_sorting():
    objectives = [Objective("f1", "min"), Objective("f2", "min")]
    front = [dict(zip(("f1", "f2"), zdt1([x, 0., 0.])))
             for x in (0., .25, 1.)]
    dominated = {"f1": .25, "f2": .8}
    points = front + [dominated]
    fronts, ranks = non_dominated_sort(points, objectives)
    assert set(fronts[0]) == {0, 1, 2}
    assert ranks[3] == 1
    with pytest.raises(ValueError, match="ZDT1"):
        zdt1([-.1, .5])


def test_nsga2_converges_on_zdt1_reference_function():
    result=run_zdt1_nsga2(population_size=40,generations=60,variables=10,seed=7)
    assert result["hypervolume"] > .80
    assert result["hypervolume"] > result["history"][0]["hypervolume"]
    assert result["history"][-1]["mean_g"] < 1.1


def test_hard_constraint_reports_infeasible_metric_and_missing_metric():
    assert constraint_violations({"latency_median_seconds": .2},
                                 {"latency_median_seconds": .1})
    assert constraint_violations({}, {"latency_median_seconds": .1})[
        "latency_median_seconds"] == "unavailable"


def test_shared_selection_contract_supports_scalar_and_pareto_replacement():
    import random
    scalar=[{"fitness":float(value)} for value in range(4)]
    policy=ScalarSelection("best",2)
    assert [item["fitness"] for item in policy.select(scalar,2,rng=random.Random(1))]==[3.,2.]
    assert len(policy.select(scalar,6,rng=random.Random(1),replacement=True))==6
    objectives=[Objective("accuracy","max"),Objective("size","min")]
    pareto=[{"metrics":{"accuracy":.9,"size":3}},
            {"metrics":{"accuracy":.8,"size":2}},
            {"metrics":{"accuracy":.5,"size":5}}]
    selected=ParetoSelection().select(pareto,2,rng=random.Random(3),objectives=objectives)
    assert {id(item) for item in selected}=={id(pareto[0]),id(pareto[1])}
    assert len(ParetoSelection().select(pareto,4,rng=random.Random(3),
        objectives=objectives,replacement=True))==4


def test_cpu_hardware_and_repeated_latency_metadata():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(16, 2))
    data = torch.rand(6, 1, 4, 4)
    labels = torch.tensor([0, 1, 0, 1, 0, 1])
    loader = DataLoader(TensorDataset(data, labels), batch_size=2)
    result = evaluate_model(model, loader, device="cpu", latency_batches=4,
                            warmup_iterations=1)
    assert result["device"] == "cpu"
    assert result["latency_measurement_runs"] == 4
    assert result["latency_warmup_iterations"] == 1
    assert result["latency_min_seconds"] <= result["latency_median_seconds"]
    assert result["latency_median_seconds"] <= result["latency_max_seconds"]
    assert result["latency_p95_seconds"] >= result["latency_min_seconds"]
    assert result["hardware"]["pytorch_version"]
    assert result["peak_cuda_memory_allocated_bytes"] is None
    robustness=evaluate_gaussian_noise_robustness(model,loader,device="cpu",noise_std=.1,seed=10)
    assert 0 <= robustness["robustness_accuracy"] <= 1
    assert robustness["robustness_sample_count"] == 6
    assert robustness==evaluate_gaussian_noise_robustness(model,loader,device="cpu",noise_std=.1,seed=10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime unavailable")
def test_cuda_inference_memory_when_available():
    model=torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(16,2))
    loader=DataLoader(TensorDataset(torch.rand(4,1,4,4),torch.tensor([0,1,0,1])),batch_size=2)
    result=evaluate_model(model,loader,device="cuda",latency_batches=3)
    assert result["peak_cuda_memory_allocated_bytes"] > 0
    assert result["peak_cuda_memory_reserved_bytes"] >= result["peak_cuda_memory_allocated_bytes"]
    assert result["hardware"]["gpu_model"]


def test_benchmark_aggregation_and_exportable_svg_plots(tmp_path):
    record={"algorithms":["random_search"],"evaluation_budget":2,
      "runs":[{"algorithm":"random_search","seed":1,"status":"completed",
        "best_architecture_id":"a","evaluation_count":2,"search_duration_seconds":2.,
        "pareto_front":["a"],"evaluations":[
          {"architecture_id":"a","metrics":{"validation_accuracy":.8,"validation_loss":.4,"model_size_bytes":100}},
          {"architecture_id":"b","metrics":{"validation_accuracy":.7,"validation_loss":.5,"model_size_bytes":90}}],
        "final_test_metrics":{"accuracy":.75}}]}
    aggregate=aggregate_benchmark(record)
    assert aggregate["random_search"]["best_validation_accuracy"]["mean"]==.8
    paths=write_visualizations({**record,"aggregate":aggregate},tmp_path)
    assert all((tmp_path/name).is_file() for name in ("validation_accuracy.svg","convergence.svg","pareto.svg","benchmark_report.html"))
    assert "<svg" in (tmp_path/"validation_accuracy.svg").read_text(encoding="utf-8")


def test_benchmark_dispatches_all_algorithms_with_shared_budget_seed_and_dataset(tmp_path,monkeypatch):
    import backend.app.nas.benchmark as benchmark_module
    common_dataset=object(); common_metadata={"input_shape":[3,32,32],"num_classes":10}
    monkeypatch.setattr(benchmark_module,"image_folder_dataset",
        lambda path,image_size:(common_dataset,common_metadata))
    calls=[]
    def fake_run(**kwargs):
        calls.append(kwargs)
        return {"status":"completed","search_algorithm":kwargs["algorithm"],
            "evaluations":[{"architecture_id":"candidate","metrics":
                {"validation_accuracy":.5,"validation_loss":1.,"model_size_bytes":1000}}],
            "best_architecture_id":"candidate","evaluation_count":kwargs.get("evaluation_budget") or kwargs["algorithm_options"]["budget"],
            "search_duration_seconds":1.,"final_test_metrics":{"accuracy":.4},
            "pareto_front":["candidate"],"observed_pareto_front":["candidate"]}
    monkeypatch.setattr(benchmark_module,"run_experiment",fake_run)
    result=benchmark_module.run_benchmark(dataset_path=tmp_path,seeds=[77],evaluation_budget=4,
        output=tmp_path/"out",objectives=("accuracy","model_size"))
    assert [call["algorithm"] for call in calls]==list(benchmark_module.ALGORITHMS)
    assert all(call["seed"]==77 for call in calls)
    assert all(call["dataset_object"] is common_dataset for call in calls)
    assert all(call["algorithm_options"]["budget"]==4 for call in calls)
    assert all(call["objective_normalization"]["model_size_bytes"]==1_000_000 for call in calls)
    assert result["status"]=="completed"


def test_scalar_fitness_orients_objectives_and_requires_explicit_valid_metrics():
    objectives = [Objective("accuracy", "max"), Objective("latency", "min")]
    scales = {"accuracy": 1, "latency": 3}
    assert scalar_fitness({"accuracy": .9, "latency": 2}, objectives,
                          normalization=scales) > scalar_fitness(
        {"accuracy": .8, "latency": 3}, objectives, normalization=scales)
    with pytest.raises(ValueError, match="normalization scale"):
        scalar_fitness({"accuracy": .9, "latency": 2}, objectives)
    with pytest.raises(ValueError, match="missing finite"):
        scalar_fitness({"accuracy": .9}, objectives, normalization=scales)


def test_phase2_random_search_uses_runner_storage_and_shared_evaluator(tmp_path):
    from backend.app.nas.runner import run_experiment
    result = run_experiment(output=tmp_path / "records", artifact_root=tmp_path / "artifacts",
        dataset_name="synthetic-smoke", input_shape=(1, 16, 16), num_classes=2,
        population_size=2, generations=1, epochs=1, batch_size=8, device="cpu",
        algorithm="random_search", objectives=("accuracy","robustness"), algorithm_options={"budget": 2},
        seed=21)
    assert result["status"] == "completed"
    assert result["search_algorithm"] == "random_search"
    assert result["evaluation_count"] == 2
    assert len([x for x in result["evaluations"] if x.get("metrics")]) == 2
    assert result["best_architecture_id"]
    assert result["search_state"]["algorithm"] == "random_search"
    assert result["final_test_metrics"]["robustness_accuracy"] is not None


@pytest.mark.parametrize("algorithm,options", [
    ("hill_climbing", {"budget": 2, "neighborhood_size": 1, "max_restarts": 0}),
    ("simulated_annealing", {"budget": 2, "initial_temperature": 1.,
                              "final_temperature": .1, "cooling_rate": .5}),
    ("nsga2", {"budget": 2, "population_size": 2, "generations": 1}),
])
def test_phase2_strategies_runner_share_storage_and_evaluator(tmp_path, algorithm, options):
    from backend.app.nas.runner import run_experiment
    result = run_experiment(output=tmp_path / algorithm, artifact_root=tmp_path / "artifacts",
        dataset_name="synthetic-smoke", input_shape=(1, 16, 16), num_classes=2,
        population_size=2, generations=1, epochs=1, batch_size=8, device="cpu",
        algorithm=algorithm, objectives=("accuracy",), algorithm_options=options, seed=31)
    assert result["status"] == "completed"
    assert result["search_algorithm"] == algorithm
    assert result["evaluation_count"] == 2
    assert result["search_state"]["algorithm"] == algorithm
    assert len([x for x in result["evaluations"] if x.get("metrics")]) == 2
