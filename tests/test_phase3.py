import pytest
from types import SimpleNamespace

from backend.app.nas.phase3_features import FEATURE_SCHEMA_VERSION, extract_search_space_features
from backend.app.nas.phase3_monitoring import architecture_diversity, build_search_state
from backend.app.nas.search_doctor import DoctorConfig, SearchDoctor
from backend.app.nas.meta_search import (build_meta_search_dataset, split_by_problem,
                                        split_train_validation_test_by_problem)
from backend.app.nas.dynamic_switching import SwitchingConfig, SwitchingPolicy, transfer_candidates
from backend.app.nas.search import RandomSearch
from backend.app.nas.genome import Genome
from backend.app.nas.phase3_benchmark import validate_problem_set
from backend.app.nas.data import image_folder_dataset
from backend.app.nas.generator import RandomGenerator
from backend.app.nas.adaptive_selection import select_initial_strategy
from backend.app.nas import phase3_adaptive


def _genome(depth=1):
    return {"version": 1, "input_shape": [1, 8, 8], "num_classes": 2,
            "layers": [{"type": "conv", "out_channels": 4, "kernel_size": 3},
                       *([{"type": "relu"}] * depth), {"type": "global_avg_pool"},
                       {"type": "flatten"}, {"type": "classifier", "out_features": 2}]}


def test_features_are_versioned_typed_and_handle_unknowns():
    vector = extract_search_space_features({"dataset": {"input_shape": [1, 8, 8]},
        "search": {"objectives": ["accuracy"]}, "architecture": {}, "hardware": {}})
    assert vector.schema_version == FEATURE_SCHEMA_VERSION
    assert vector.objective_directions == ["max"]
    assert vector.dataset_size_samples is None
    assert vector.configuration_count_estimate is None
    assert vector.input_channels == 1


def test_monitor_tracks_failures_cost_improvement_and_genome_diversity():
    rows = [
        {"status": "completed", "genome": _genome(), "metrics": {"accuracy": .4, "training_seconds": 2}},
        {"status": "completed", "genome": _genome(2), "metrics": {"accuracy": .6, "training_seconds": 4}},
        {"status": "failed", "genome": _genome(), "error": "boom"},
    ]
    state = build_search_state(rows, algorithm="random_search", budget=6)
    assert state.evaluation_count == 3
    assert state.budget_remaining == 3
    assert state.best_fitness == .6
    assert state.failure_rate == pytest.approx(1/3)
    assert state.average_evaluation_cost_seconds == 3
    assert state.unique_genome_ratio == pytest.approx(2/3)
    assert architecture_diversity(rows)[1] > 0


def test_search_doctor_reports_evidence_and_keeps_controller_separate():
    doctor = SearchDoctor(DoctorConfig(stagnation_evaluations=2, low_diversity_threshold=.5,
                                      failure_ratio_threshold=.4))
    rows = [{"status": "failed", "genome": _genome()}] * 3
    state = {"algorithm": "random_search", "evaluations_since_improvement": 3,
             "unique_genome_ratio": 1/3}
    reports = doctor.diagnose(state, rows, experiment_id="exp-test")
    assert {item.issue for item in reports} == {"stagnation", "low_diversity", "evaluation_failures"}
    assert all(item.evidence for item in reports)
    with pytest.raises(RuntimeError, match="disabled"):
        doctor.apply_intervention(reports[1], action="diversity_injection")


def test_meta_split_is_problem_level_and_requires_multiple_problems():
    rows = [{"problem_group": f"problem-{i}", "target_strategies": ["random_search"], "features": {}}
            for i in range(5)]
    train, heldout = split_by_problem({"rows": rows}, test_fraction=.4, seed=3)
    assert not ({row["problem_group"] for row in train} & {row["problem_group"] for row in heldout})
    with pytest.raises(ValueError, match="two distinct"):
        split_by_problem({"rows": rows[:1]})
    train, validation, test = split_train_validation_test_by_problem({"rows": rows}, seed=7)
    groups = [{row["problem_group"] for row in partition}
              for partition in (train, validation, test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    with pytest.raises(ValueError, match="three distinct"):
        split_train_validation_test_by_problem({"rows": rows[:2]})


def test_switch_policy_enforces_budget_cooldown_and_confidence():
    policy = SwitchingPolicy(SwitchingConfig(evaluation_interval=2, minimum_evaluations=4,
        cooldown_evaluations=3, maximum_switches=1, minimum_remaining_budget=2,
        minimum_confidence=.7))
    state = {"best_fitness": .5, "recent_improvement": 0, "unique_genome_ratio": .8}
    assert not policy.decide(current_strategy="random_search", controller_decision={
        "selected_strategy":"hill_climbing", "confidence":.9}, evaluation_count=2,
        budget_remaining=10, search_state=state)["switch"]
    low = policy.decide(current_strategy="random_search", controller_decision={
        "selected_strategy":"hill_climbing", "confidence":.5}, evaluation_count=4,
        budget_remaining=10, search_state=state)
    assert low["reason"] == "controller_uncertainty"
    decision = policy.decide(current_strategy="random_search", controller_decision={
        "selected_strategy":"hill_climbing", "confidence":.9}, evaluation_count=4,
        budget_remaining=10, search_state=state)
    assert decision["switch"] is True
    policy.record_transition(decision["transition"])
    assert not policy.decide(current_strategy="hill_climbing", controller_decision={
        "selected_strategy":"simulated_annealing", "confidence":.9}, evaluation_count=5,
        budget_remaining=9, search_state=state)["switch"]


def test_transition_adapter_preserves_genomes_but_only_reuses_compatible_scores():
    rows = [{"status":"completed", "evaluation_index":1, "genome":_genome(),
             "metrics":{"accuracy":.9}}, {"status":"failed", "evaluation_index":2,
             "genome":_genome(), "error":"bad"}]
    transfer = transfer_candidates(rows, source_evaluation_fingerprint="a",
                                   destination_evaluation_fingerprint="b")
    assert len(transfer) == 1
    assert transfer[0]["metrics"] is None
    compatible = transfer_candidates(rows, source_evaluation_fingerprint="a",
                                     destination_evaluation_fingerprint="a")
    assert compatible[0]["metrics"] == {"accuracy":.9}


def test_adaptive_runner_switches_transfers_candidates_and_uses_equal_budget(tmp_path, monkeypatch):
    problem = {"problem_id":"toy", "dataset":{"path":"unused","name":"toy",
        "class_names":["a","b"],"samples_per_class":10,"input_shape":[1,8,8]},
        "search_space":{"min_conv":1,"max_conv":1,"max_depth":8,"max_channels":8,
            "max_width":16,"min_depth":4,"channel_options":[4],"hidden_width_options":[8],
            "layer_types":["conv","global_avg_pool","flatten","classifier"]},
        "algorithms":["random_search","genetic_algorithm"],"objective":"validation_accuracy",
        "_defaults":{"training":{"epochs":1,"batch_size":2,"max_batches":1},
            "split":{"validation_fraction":.15,"test_fraction":.15},"hardware":{"device":"cpu"}}}
    monkeypatch.setattr(phase3_adaptive,"image_folder_dataset",
        lambda *args,**kwargs: (object(),{"input_shape":[1,8,8],"num_classes":2,"num_samples":20}))
    monkeypatch.setattr(phase3_adaptive,"make_loaders",
        lambda *args,**kwargs: ((None,None,None),SimpleNamespace(train=14,validation=3,test=3)))
    monkeypatch.setattr(phase3_adaptive,"extract_search_space_features",
        lambda *args,**kwargs: SimpleNamespace(to_dict=lambda:{"schema_version":FEATURE_SCHEMA_VERSION,
                                                               "is_multi_objective":False}))
    calls=[]
    def fake_run_experiment(**kwargs):
        calls.append(kwargs)
        budget=kwargs.get("evaluation_budget") or kwargs["algorithm_options"]["budget"]
        genome=_genome()
        rows=[{"status":"completed","architecture_id":"toy-architecture","genome":genome,
            "metrics":{"accuracy":.5,"validation_accuracy":.5,"evaluation_duration_seconds":.1}}
            for _ in range(budget)]
        return {"experiment_id":f"segment-{len(calls)}","status":"completed",
            "search_algorithm":kwargs["algorithm"],"evaluation_count":budget,
            "evaluations":rows,"search_history":[]}
    monkeypatch.setattr(phase3_adaptive,"run_experiment",fake_run_experiment)

    class ChangingController:
        def recommend(self, features, *, available_strategies, search_state=None):
            strategy="genetic_algorithm" if search_state is not None else "random_search"
            return {"selected_strategy":strategy,"confidence":.99,"prediction_scores":{strategy:.99}}

    result=phase3_adaptive.run_adaptive_experiment(problem,ChangingController(),
        output=tmp_path,seed=7,evaluation_budget=15)
    assert result["status"]=="completed"
    assert result["evaluation_count"]==15
    assert [segment["algorithm"] for segment in result["segments"]]==["random_search","genetic_algorithm"]
    assert len(result["transitions"])==1
    assert result["transitions"][0]["transition_success"] is True
    assert result["transitions"][0]["transferred_candidates"]==1
    assert len(calls[1]["initial_candidate_genomes"])==1


def test_meta_dataset_labels_mean_strategy_outcomes_from_recorded_runs():
    record = {"dataset_path":"data/problem-a", "objectives":["accuracy"],
        "evaluation_budget":4, "training":{"epochs":1},
        "runs":[
            {"algorithm":"random_search", "seed":1, "search_space_features":{"schema_version":"1.0"},
             "best_architecture_id":"r1", "evaluations":[{"architecture_id":"r1", "metrics":{"validation_accuracy":.7}}]},
            {"algorithm":"random_search", "seed":2, "search_space_features":{"schema_version":"1.0"},
             "best_architecture_id":"r2", "evaluations":[{"architecture_id":"r2", "metrics":{"validation_accuracy":.8}}]},
            {"algorithm":"hill_climbing", "seed":1, "search_space_features":{"schema_version":"1.0"},
             "best_architecture_id":"h1", "evaluations":[{"architecture_id":"h1", "metrics":{"validation_accuracy":.75}}]},
            {"algorithm":"hill_climbing", "seed":2, "search_space_features":{"schema_version":"1.0"},
             "best_architecture_id":"h2", "evaluations":[{"architecture_id":"h2", "metrics":{"validation_accuracy":.75}}]},
        ]}
    result = build_meta_search_dataset([record])
    assert result["rows"][0]["strategy_outcomes"] == {"hill_climbing":.75,"random_search":.75}
    assert result["rows"][0]["target_strategies"] == ["hill_climbing","random_search"]


def test_invalid_genome_is_classified_before_evaluator_runs():
    class Generator:
        max_channels=16
        max_width=32
        max_depth=12
    search = RandomSearch(Generator(), lambda genome: pytest.fail("invalid genome reached evaluator"),
                          budget=2, seed=0)
    candidate = search._evaluate(Genome((1,8,8), 2, []))
    assert candidate["status"] == "invalid"
    assert "Genome must contain" in candidate["error"]
    assert search.failures == 1


def test_phase3_problem_matrix_has_ten_unique_valid_definitions():
    import json
    from pathlib import Path
    config=json.loads(Path("configs/phase3/benchmark_problems.json").read_text(encoding="utf-8-sig"))
    assert len(validate_problem_set(config)) == 10


def test_image_folder_problem_sampling_is_balanced_filtered_and_seeded(tmp_path):
    from PIL import Image
    root=tmp_path/"images"
    for label in ("a","b","c"):
        (root/label).mkdir(parents=True)
        for index in range(4):
            Image.new("RGB",(8,8),(index*20,0,0)).save(root/label/f"{index}.png")
    first,meta=image_folder_dataset(root,image_size=(8,8),class_names=["a","b"],
                                    max_samples_per_class=2,seed=44)
    again,_=image_folder_dataset(root,image_size=(8,8),class_names=["a","b"],
                                 max_samples_per_class=2,seed=44)
    assert len(first)==4
    assert meta["class_counts"]=={"a":2,"b":2}
    assert meta["sampling_seed"]==44
    assert [first[i][1].item() for i in range(len(first))]==[again[i][1].item() for i in range(len(again))]


def test_configured_generator_respects_benchmark_width_kernel_activation_choices():
    generator=RandomGenerator(input_shape=(3,32,32),num_classes=2,seed=7,
        min_conv=1,max_conv=1,max_channels=16,max_width=32,max_depth=10,
        channel_options=(16,),hidden_width_options=(32,),kernel_options=(5,),
        activation_options=("gelu",),dropout_rates=(.4,))
    genome=generator.generate()
    assert all(gene.params.get("out_channels",16)==16 for gene in genome.layers if gene.type in ("conv","residual"))
    assert all(gene.params.get("kernel_size",5)==5 for gene in genome.layers if gene.type in ("conv","residual"))
    assert all(gene.type=="gelu" for gene in genome.layers if gene.type in ("relu","leaky_relu","gelu"))
    assert all(gene.params["rate"]==.4 for gene in genome.layers if gene.type=="dropout")


def test_initial_strategy_selection_preserves_manual_choice_and_logs_fallback():
    class BrokenController:
        def recommend(self,*args,**kwargs): raise RuntimeError("bad model")
    features={"schema_version":"1.0","is_multi_objective":False}
    manual=select_initial_strategy(features,available_strategies=("random_search","hill_climbing"),
        controller=BrokenController(),manual_strategy="hill_climbing")
    assert manual["selected_strategy"]=="hill_climbing"
    assert manual["selector"]=="manual"
    fallback=select_initial_strategy(features,available_strategies=("random_search","hill_climbing"),
        controller=BrokenController())
    assert fallback["selected_strategy"]=="random_search"
    assert fallback["selector"]=="manual_baseline_fallback"
    assert "bad model" in fallback["fallback_reason"]
