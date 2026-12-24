"""Segmented adaptive runs with real controller checkpoints and candidate transfer."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

from .data import image_folder_dataset, make_loaders
from .dynamic_switching import SwitchingConfig, SwitchingPolicy, transfer_candidates
from .phase3_features import extract_search_space_features
from .phase3_monitoring import build_search_state
from .runner import run_experiment


def run_adaptive_experiment(problem, controller, *, output, seed=42, evaluation_budget=15,
                            switching_config=None, doctor_config=None, dataset_object=None,
                            dataset_metadata=None, dataset_split_indices=None,
                            runner_options=None, progress_callback=None, cancellation_check=None):
    """Run an initial phase, query the learned controller, then continue after a guarded switch.

    A strategy transition starts a fresh algorithm segment with the same dataset split.
    Valid unique genomes are transferred as candidate seeds; scores are reevaluated so
    every strategy consumes the same counted evaluation budget.
    """
    policy = SwitchingPolicy(switching_config or SwitchingConfig())
    if evaluation_budget < (policy.config.minimum_evaluations + policy.config.minimum_remaining_budget):
        raise ValueError("Adaptive budget must satisfy the configured checkpoint and remaining-budget guards")
    cfg = problem
    ds_cfg, arch = cfg["dataset"], cfg["search_space"]
    defaults = problem.get("_defaults", {})
    training = {**defaults.get("training", {}), **cfg.get("training", {})}
    split_cfg = {**defaults.get("split", {}), **cfg.get("split", {})}
    hardware = {**defaults.get("hardware", {}), **cfg.get("hardware", {})}
    if dataset_object is None:
        dataset, metadata = image_folder_dataset(ds_cfg["path"],
            image_size=tuple(ds_cfg.get("input_shape", [3, 32, 32])[-2:]),
            class_names=ds_cfg["class_names"], max_samples_per_class=ds_cfg.get("samples_per_class"), seed=seed)
    else:
        dataset, metadata = dataset_object, dict(dataset_metadata or {})
        if not metadata:raise ValueError("dataset_metadata is required when dataset_object is supplied")
    _, split = make_loaders(dataset, batch_size=int(training.get("batch_size", 64)),
        validation_fraction=float(split_cfg.get("validation_fraction", .15)),
        test_fraction=float(split_cfg.get("test_fraction", .15)), seed=seed,
        split_indices_override=dataset_split_indices)
    feature_arch = {**arch, "max_hidden_width": arch.get("max_width", 256),
                    "max_genome_layers": arch.get("max_depth", 24),
                    "min_depth_layers": arch.get("min_depth", 4)}
    feature_config = {"dataset": metadata, "architecture": feature_arch,
        "search": {"objectives": cfg.get("objectives", [cfg.get("objective", "validation_accuracy")]),
                   "constraints": cfg.get("constraints", {})}, "hardware": hardware}
    features = extract_search_space_features(feature_config, metadata, split).to_dict()
    available = tuple(cfg.get("algorithms", defaults.get("algorithms",
        ("random_search", "genetic_algorithm", "hill_climbing", "simulated_annealing"))))
    initial = controller.recommend(features, available_strategies=available)
    current = initial["selected_strategy"]
    switch_at = max(policy.config.minimum_evaluations,
                    (evaluation_budget // policy.config.evaluation_interval) * policy.config.evaluation_interval)
    switch_at = min(switch_at, evaluation_budget-policy.config.minimum_remaining_budget)
    segments = []
    remaining = evaluation_budget
    transferred = []
    transition = None
    out = Path(output).resolve()
    record_root = out / "run_records" / cfg["problem_id"]
    root = out / "artifacts" / cfg["problem_id"]

    def execute(strategy, budget, index, candidates=()):
        pop = max(2, min(4, budget))
        options = {"budget": budget}
        completed_before=sum(int(segment.get("evaluation_count",len(segment.get("evaluations",[])))) for segment in segments)
        def segment_progress(value):
            if progress_callback is None:return
            if value.get("kind")=="epoch":
                progress_callback({**value,"segment_index":index,"active_strategy":strategy});return
            progress_callback({**value,"evaluations_completed":completed_before+int(value.get("evaluations_completed",0)),
                "evaluation_budget":evaluation_budget,"segment_index":index,"active_strategy":strategy})
        kwargs=dict(dataset_object=dataset, dataset_metadata=metadata,
            dataset_split_indices=dataset_split_indices,
            problem_id=cfg["problem_id"], dataset_name=ds_cfg["name"],
            experiment_name=f"phase3_adaptive_{cfg['problem_id']}_{seed}_segment{index}_{strategy}",
            output=record_root, artifact_root=root, seed=seed + index * 1000003,
            split_seed=seed, search_seed=seed + index * 1000003, training_seed=seed,
            population_size=pop, generations=max(2, budget + 1),
            epochs=int(training.get("epochs", 1)), batch_size=int(training.get("batch_size", 64)),
            device=hardware.get("device", "auto"), max_batches=training.get("max_batches"),
            validation_fraction=float(split_cfg.get("validation_fraction", .15)),
            test_fraction=float(split_cfg.get("test_fraction", .15)),
            learning_rate=float(training.get("learning_rate", .001)),
            optimizer=training.get("optimizer", "adam"), patience=int(training.get("patience", 1)),
            min_conv=int(arch.get("min_conv", 1)), max_conv=int(arch.get("max_conv", 3)),
            max_channels=int(arch.get("max_channels", 128)), max_width=int(arch.get("max_width", 256)),
            max_depth=int(arch.get("max_depth", 24)), channel_options=tuple(arch["channel_options"]),
            layer_types=tuple(arch["layer_types"]), min_depth_layers=int(arch.get("min_depth", 4)),
            hidden_width_options=tuple(arch.get("hidden_width_options", (32, 64, 128, 256))),
            kernel_options=tuple(arch.get("kernel_options", (3,))),
            activation_options=tuple(arch.get("activation_options", ("relu", "gelu"))),
            dropout_rates=tuple(arch.get("dropout_rates", (.2,))),
            evaluation_budget=budget if strategy == "genetic_algorithm" else None,
            algorithm=strategy, objectives=cfg.get("objectives", [cfg.get("objective", "validation_accuracy")]),
            constraints=cfg.get("constraints", {}), algorithm_options=options,
            search_doctor_config=doctor_config or {}, initial_candidate_genomes=candidates,
            progress_callback=segment_progress,cancellation_check=cancellation_check)
        kwargs.update(runner_options or {})
        return run_experiment(**kwargs)

    first_budget = switch_at if switch_at >= 1 else evaluation_budget
    first = execute(current, first_budget, 0)
    segments.append(first)
    first_count=int(first.get("evaluation_count",sum(item.get("status") in
        ("completed","failed","invalid","infeasible") for item in first.get("evaluations",[]))))
    remaining -= first_count
    if remaining > 0:
        evaluations = first.get("evaluations", [])
        evaluated=[item for item in evaluations if item.get("status") in
                   ("completed","failed","invalid","infeasible")]
        state = build_search_state(evaluated, algorithm=current, budget=evaluation_budget,
            history=first.get("search_history", []), objectives=cfg.get("objectives", [cfg.get("objective", "validation_accuracy")]))
        decision = controller.recommend(features, available_strategies=available, search_state=state)
        proposed = policy.decide(current_strategy=current, controller_decision=decision,
            evaluation_count=first_count, budget_remaining=remaining, search_state=state.to_dict())
        if proposed.get("switch"):
            transition = proposed["transition"]
            transferred = transfer_candidates(evaluated,
                max_channels=int(arch.get("max_channels", 128)),
                max_width=int(arch.get("max_width", 256)), max_depth=int(arch.get("max_depth", 24)),
                limit=min(2, remaining))
            transition["transferred_candidates"] = len(transferred)
            next_strategy = transition["new_strategy"]
            second = execute(next_strategy, remaining, 1,
                             [candidate["genome"] for candidate in transferred])
            segments.append(second)
            transition["transition_success"] = second.get("status") == "completed"
            policy.record_transition(transition)
            current = next_strategy
        else:
            transition = {"switch": False, "reason": proposed.get("reason"),
                          "controller_decision": decision}
            # A declined switch is not permission to stop early: continue the same
            # strategy with the same candidate-transfer protocol and remaining budget.
            continuation_candidates=transfer_candidates(evaluated,
                max_channels=int(arch.get("max_channels",128)),
                max_width=int(arch.get("max_width",256)),max_depth=int(arch.get("max_depth",24)),
                limit=min(2,remaining))
            transition["continuation_transferred_candidates"]=len(continuation_candidates)
            continuation = execute(current, remaining, 1,
                [candidate["genome"] for candidate in continuation_candidates])
            segments.append(continuation)
    else:
        transition = {"switch": False, "reason": "budget_exhausted_before_checkpoint"}
    successful = [item for seg in segments for item in seg.get("evaluations", [])
                  if item.get("status") == "completed" and item.get("metrics")]
    all_evaluations=[item for seg in segments for item in seg.get("evaluations", [])]
    durations=[float((item.get("metrics") or {}).get("evaluation_duration_seconds",0.0))
               for item in successful]
    training_durations=[float((item.get("metrics") or {}).get("training_seconds",0.0))
                        for item in successful]
    architecture_ids=[item.get("architecture_id") for item in successful]
    convergence=[{"segment":index,"algorithm":seg.get("search_algorithm"),
                  "history":seg.get("search_history",seg.get("generations",[]))}
                 for index,seg in enumerate(segments)]
    best = max(successful, key=lambda row: row["metrics"].get("validation_accuracy", -1), default=None)
    best_segment=next((seg for seg in segments if best and seg.get("best_architecture_id")==best.get("architecture_id")),{})
    best_test=best_segment.get("final_test_metrics")
    from .objectives import pareto_front,resolve_objectives
    objective_specs=resolve_objectives(cfg.get("objectives",[cfg.get("objective","validation_accuracy")]))
    front_rows=pareto_front([{**item["metrics"],"architecture_id":item.get("architecture_id")}
        for item in successful],objective_specs)
    all_fronts=[item["architecture_id"] for item in front_rows]
    result = {"schema_version": "1.0", "problem_id": cfg["problem_id"], "seed": seed,
        "evaluation_budget": evaluation_budget,
        "evaluation_count": sum(int(seg.get("evaluation_count", len(seg.get("evaluations", [])))) for seg in segments),
        "status": "completed" if all(seg.get("status") == "completed" for seg in segments) else "incomplete",
        "initial_strategy_decision": initial, "segments": [{"experiment_id": seg.get("experiment_id"),
            "algorithm": seg.get("search_algorithm"), "evaluation_count": seg.get("evaluation_count"),
            "status": seg.get("status")} for seg in segments],
        "transition": transition, "transitions": policy.transitions,
        "transferred_architecture_ids": [row["architecture_id"] for row in transferred],
        "best_validation_accuracy": None if best is None else best["metrics"].get("validation_accuracy"),
        "best_architecture_id": None if best is None else best.get("architecture_id"),
        "evaluation_failures":sum(item.get("status") in ("failed","invalid","infeasible")
                                   for item in all_evaluations),
        "evaluations":all_evaluations,"final_test_metrics":best_test,
        "review":best_segment.get("review"),
        "search_algorithm":"adaptive","result_schema_version":"evolve-result-1.1","search_history":convergence,
        "observed_pareto_front":all_fronts,
        "artifact_dir":best_segment.get("artifact_dir"),
        "strategy_history":[{"evaluation_count":0,"strategy":initial["selected_strategy"]},
            *[{"evaluation_count":row.get("evaluation_count"),"strategy":row.get("new_strategy"),
               "previous_strategy":row.get("previous_strategy"),"transition_success":row.get("transition_success")}
              for row in policy.transitions]],
        "total_evaluation_duration_seconds":sum(durations),
        "total_training_seconds":sum(training_durations),
        "mean_evaluation_duration_seconds":statistics.mean(durations) if durations else None,
        "unique_architecture_ratio":len(set(architecture_ids))/max(1,len(architecture_ids)),
        "convergence_history":convergence,
        "search_doctor_diagnostics": [row for seg in segments for row in seg.get("search_doctor_diagnostics", [])],
        "search_doctor_interventions": [row for seg in segments for row in seg.get("search_doctor_interventions", [])],
        "created_at": datetime.now(timezone.utc).isoformat()}
    target = out / "adaptive_runs" / f"{cfg['problem_id']}_seed{seed}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    result["record_path"] = str(target)
    return result


def run_phase3_adaptive_comparison(problem, controller, *, output, seeds=(42, 100),
                                   evaluation_budget=15, switching_config=None):
    """Compare adaptive switching with every fixed strategy at equal budgets."""
    # This routine intentionally delegates each actual evaluation to the shared runner.
    summaries = []
    for seed in seeds:
        adaptive = run_adaptive_experiment(problem, controller, output=output, seed=int(seed),
            evaluation_budget=evaluation_budget, switching_config=switching_config)
        summaries.append({"mode": "adaptive", "strategy": "adaptive", "seed": int(seed),
                          "best_validation_accuracy": adaptive["best_validation_accuracy"],
                          "evaluation_count": adaptive["evaluation_count"],
                          "total_evaluation_duration_seconds":adaptive["total_evaluation_duration_seconds"],
                          "total_training_seconds":adaptive["total_training_seconds"],
                          "mean_evaluation_duration_seconds":adaptive["mean_evaluation_duration_seconds"],
                          "unique_architecture_ratio":adaptive["unique_architecture_ratio"],
                          "evaluation_failures":adaptive["evaluation_failures"],
                          "record": adaptive})
        # Fixed controls use the same checkpoint, restart, candidate-transfer,
        # split, seed sequence, and budget as the adaptive runs.
        cfg = problem
        ds_cfg, arch = cfg["dataset"], cfg["search_space"]
        defaults = cfg.get("_defaults", {})
        training = {**defaults.get("training", {}), **cfg.get("training", {})}
        split_cfg = {**defaults.get("split", {}), **cfg.get("split", {})}
        hardware = {**defaults.get("hardware", {}), **cfg.get("hardware", {})}
        dataset, metadata = image_folder_dataset(ds_cfg["path"],
            image_size=tuple(ds_cfg.get("input_shape", [3, 32, 32])[-2:]),
            class_names=ds_cfg["class_names"],
            max_samples_per_class=ds_cfg.get("samples_per_class"), seed=int(seed))
        checkpoint_cfg=switching_config or SwitchingConfig()
        first_budget=max(checkpoint_cfg.minimum_evaluations,
            (evaluation_budget//checkpoint_cfg.evaluation_interval)*checkpoint_cfg.evaluation_interval)
        first_budget=min(first_budget,evaluation_budget-checkpoint_cfg.minimum_remaining_budget)
        for strategy in cfg.get("algorithms", ("random_search", "genetic_algorithm",
                                                  "hill_climbing", "simulated_annealing")):
            fixed_segments=[]
            remaining=evaluation_budget
            for segment_index, segment_budget in enumerate((first_budget,evaluation_budget-first_budget)):
                if segment_budget<1: continue
                candidates=[]
                if fixed_segments:
                    transferred=transfer_candidates(fixed_segments[-1].get("evaluations",[]),
                        max_channels=int(arch.get("max_channels",128)),
                        max_width=int(arch.get("max_width",256)),max_depth=int(arch.get("max_depth",24)),
                        limit=min(2,segment_budget))
                    candidates=[item["genome"] for item in transferred]
                search_seed=int(seed)+segment_index*1000003
                segment=run_experiment(dataset_object=dataset,dataset_metadata=metadata,
                    problem_id=cfg["problem_id"],dataset_name=ds_cfg["name"],
                    experiment_name=f"phase3_fixed_{cfg['problem_id']}_{strategy}_seed{seed}_segment{segment_index}",
                    output=Path(output)/"run_records"/cfg["problem_id"],
                    artifact_root=Path(output)/"artifacts"/cfg["problem_id"],
                    seed=search_seed,split_seed=int(seed),search_seed=search_seed,training_seed=int(seed),
                    population_size=max(2,min(4,segment_budget)),generations=segment_budget+1,
                    epochs=int(training.get("epochs",1)),batch_size=int(training.get("batch_size",64)),
                    device=hardware.get("device","auto"),max_batches=training.get("max_batches"),
                    validation_fraction=float(split_cfg.get("validation_fraction",.15)),
                    test_fraction=float(split_cfg.get("test_fraction",.15)),
                    learning_rate=float(training.get("learning_rate",.001)),
                    optimizer=training.get("optimizer","adam"),patience=int(training.get("patience",1)),
                    min_conv=int(arch.get("min_conv",1)),max_conv=int(arch.get("max_conv",3)),
                    max_channels=int(arch.get("max_channels",128)),max_width=int(arch.get("max_width",256)),
                    max_depth=int(arch.get("max_depth",24)),channel_options=tuple(arch["channel_options"]),
                    layer_types=tuple(arch["layer_types"]),min_depth_layers=int(arch.get("min_depth",4)),
                    hidden_width_options=tuple(arch.get("hidden_width_options",(32,64,128,256))),
                    kernel_options=tuple(arch.get("kernel_options",(3,))),
                    activation_options=tuple(arch.get("activation_options",("relu","gelu"))),
                    dropout_rates=tuple(arch.get("dropout_rates",(.2,))),
                    evaluation_budget=segment_budget if strategy=="genetic_algorithm" else None,
                    algorithm=strategy,objectives=cfg.get("objectives",[cfg.get("objective","validation_accuracy")]),
                    constraints=cfg.get("constraints",{}),algorithm_options={"budget":segment_budget},
                    initial_candidate_genomes=candidates)
                fixed_segments.append(segment)
                remaining-=int(segment.get("evaluation_count",len(segment.get("evaluations",[]))))
            fixed_evaluations=[row for segment in fixed_segments for row in segment.get("evaluations",[])]
            completed=[row for row in fixed_evaluations if row.get("status")=="completed" and row.get("metrics")]
            score=max((row["metrics"].get("validation_accuracy",-1) for row in completed),default=None)
            durations=[float(row["metrics"].get("evaluation_duration_seconds",0.0)) for row in completed]
            training_durations=[float(row["metrics"].get("training_seconds",0.0)) for row in completed]
            architecture_ids=[row.get("architecture_id") for row in completed]
            summaries.append({"mode":"fixed","strategy":strategy,"seed":int(seed),
                "best_validation_accuracy":score,
                "evaluation_count":sum(int(part.get("evaluation_count",len(part.get("evaluations",[])))) for part in fixed_segments),
                "total_evaluation_duration_seconds":sum(durations),"total_training_seconds":sum(training_durations),
                "mean_evaluation_duration_seconds":statistics.mean(durations) if durations else None,
                "unique_architecture_ratio":len(set(architecture_ids))/max(1,len(architecture_ids)),
                "evaluation_failures":sum(row.get("status") in ("failed","invalid","infeasible") for row in fixed_evaluations),
                "segments":[{"experiment_id":part.get("experiment_id"),"status":part.get("status"),
                    "evaluation_count":part.get("evaluation_count")} for part in fixed_segments]})
    strategies = sorted({row["strategy"] for row in summaries})
    aggregate={}
    for strategy in strategies:
        selected=[row for row in summaries if row["strategy"]==strategy]
        metric_names=("best_validation_accuracy","total_evaluation_duration_seconds",
                      "total_training_seconds","mean_evaluation_duration_seconds",
                      "unique_architecture_ratio","evaluation_failures","evaluation_count")
        stats={}
        for metric in metric_names:
            values=[float(row[metric]) for row in selected if row.get(metric) is not None]
            stats[f"mean_{metric}"]=statistics.mean(values) if values else None
            stats[f"stdev_{metric}"]=statistics.stdev(values) if len(values)>1 else 0.0 if values else None
        stats["seed_count"]=sum(row.get("best_validation_accuracy") is not None for row in selected)
        aggregate[strategy]=stats
    result={"schema_version":"1.0","problem_id":problem["problem_id"],
        "evaluation_budget":evaluation_budget,"seeds":[int(seed) for seed in seeds],
        "results":summaries,"aggregate":aggregate,
        "interpretation":"Exploratory held-out comparison. Adaptive and fixed runs share the checkpoint schedule, segment restart behavior, candidate transfer, data split, seed sequence, and total evaluation budget. Segment-local optimizer state is reset in both arms. More held-out problems and seeds are needed for a reliable causal claim."}
    target=Path(output)/"adaptive_comparisons"/f"{problem['problem_id']}.json"
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,indent=2,default=str),encoding="utf-8")
    return result
