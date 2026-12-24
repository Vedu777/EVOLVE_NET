"""End-to-end experiment orchestration; test data is kept out of search fitness."""
from dataclasses import asdict
from datetime import datetime, timezone
import logging
from pathlib import Path
import shutil
import time
import torch
from ..core import configure_logging, seed_everything
from .builder import build_model
from .data import image_folder_dataset, make_loaders, tensor_dataset
from .evaluation import evaluate_model, evaluate_gaussian_noise_robustness
from .review import build_review, classification_report, collect_predictions
from .post_selection import compare_baselines, final_retrain
from .generator import RandomGenerator
from .genetic_algorithm import GeneticAlgorithm
from .search import RandomSearch, HillClimbing, SimulatedAnnealing, NSGA2
from .genome import Genome, validate_genome
from .objectives import constraint_violations, pareto_front, resolve_objectives, scalar_fitness
from .storage import ExperimentStore, save_genome
from .training import TrainingConfig, train_model, resolve_device
from .pruning import should_prune
from .progress import Throttle
from .phase3_features import extract_search_space_features, FEATURE_NORMALIZATION_RULES
from .phase3_monitoring import build_search_state, monitoring_snapshot
from .search_doctor import SearchDoctor, DoctorConfig

logger=logging.getLogger(__name__)

DEFAULT_LAYER_TYPES=("conv","residual","max_pool","avg_pool","global_avg_pool",
    "batch_norm","flatten","linear","relu","leaky_relu","gelu","dropout","classifier")


def run_experiment(*, dataset_path=None, dataset_name=None, experiment_name=None, problem_id=None,
                   input_shape=(3, 32, 32), num_classes=3,
                   dataset_object=None, dataset_metadata=None,
                   dataset_split_indices=None, progress_callback=None, cancellation_check=None,
                   dataset_classes=None, max_samples_per_class=None,
                   output="experiments", artifact_root=None, seed=0, population_size=4, generations=2,
                   epochs=1, batch_size=32, device="auto", max_batches=None,
                   validation_fraction=.15, test_fraction=.15, num_workers=0,
                   stratified_split=True,
                   compare_baseline=False, final_retrain_epochs=0,
                   explain=True, horizontal_flip=False, learning_rate=.001, weight_decay=0.0,
                   optimizer="adam", patience=3, min_delta=0.0,
                   monitor="validation_loss", min_conv=1, max_conv=3,
                   max_channels=128, max_width=256, max_depth=24,
                   channel_options=(16,32,64,128), hidden_width_options=(32,64,128,256),
                   kernel_options=(3,), activation_options=("relu","gelu"),
                   dropout_rates=(.2,),
                   layer_types=DEFAULT_LAYER_TYPES,
                   min_depth_layers=4,
                   mutation_rate=.3, crossover_rate=.7, elite_size=1,
                   selection="tournament", tournament_size=3,
                   evaluation_budget=None, target_accuracy=None,
                   time_budget_seconds=None, algorithm="genetic_algorithm",
                   objectives=("accuracy",), objective_weights=None, objective_normalization=None,
                   constraints=None, robustness_noise_std=.1,
                   algorithm_options=None, strategy_decision=None,
                   split_seed=None, search_seed=None, training_seed=None,
                   search_doctor_config=None, initial_candidate_genomes=None,
                   architecture_memory_path=None,memory_reuse_ratio=0.0,
                   surrogate_model_path=None,surrogate_candidate_pool_size=0,
                   surrogate_exploration_fraction=.25,robustness_config=None,
                   calibration_config=None,cluster_config=None,surrogate_update_frequency=0,
                   memory_reuse_filters=None,lr_scheduler="none",random_crop_padding=0,color_jitter=0.0,
                   early_pruning=False,epoch_callback=None,evaluation_callback=None,resumed_evaluations=None):
    scalar_algorithms=("genetic_algorithm", "genetic-algorithm", "genetic",
                       "hill_climbing", "simulated_annealing")
    if not 0<=memory_reuse_ratio<=1:raise ValueError("memory_reuse_ratio must be in [0,1]")
    if memory_reuse_ratio>0 and not architecture_memory_path:
        raise ValueError("architecture_memory_path is required when memory reuse is enabled")
    if surrogate_candidate_pool_size<0:raise ValueError("surrogate_candidate_pool_size must be nonnegative")
    if surrogate_candidate_pool_size and not surrogate_model_path:
        raise ValueError("surrogate_model_path is required when a surrogate candidate pool is requested")
    if surrogate_model_path and surrogate_candidate_pool_size<1:
        raise ValueError("surrogate candidate pool size must be positive when a surrogate model is selected")
    if surrogate_model_path and not architecture_memory_path:
        raise ValueError("architecture_memory_path is required for surrogate-assisted runs")
    if not 0<=surrogate_exploration_fraction<=1:
        raise ValueError("surrogate_exploration_fraction must be in [0,1]")
    if cluster_config and cluster_config.get("enabled",True) and not architecture_memory_path:
        raise ValueError("architecture_memory_path is required for Phase 4 clustering")
    selected_objectives=resolve_objectives(objectives)
    objective_normalization=objective_normalization or {}
    if (algorithm in scalar_algorithms and len(selected_objectives) > 1 and
            any(item.name not in objective_normalization for item in selected_objectives)):
        raise ValueError("Multi-objective scalar search requires normalization scales for every objective")
    if max_batches is not None and max_batches < 0: raise ValueError("max_batches must be zero or a positive integer")
    if max_batches == 0: max_batches = None
    configure_logging()
    seed_everything(seed)
    if dataset_object is not None:
        dataset=dataset_object; metadata=dict(dataset_metadata or {})
        input_shape=tuple(metadata.get("input_shape",input_shape))
        num_classes=metadata.get("num_classes",num_classes)
        if not metadata:
            raise ValueError("dataset_metadata is required when passing dataset_object")
    elif dataset_path:
        dataset, metadata=image_folder_dataset(dataset_path, image_size=(input_shape[1], input_shape[2]),
            class_names=dataset_classes,max_samples_per_class=max_samples_per_class,
            seed=seed if split_seed is None else split_seed)
        input_shape=tuple(metadata["input_shape"]); num_classes=metadata["num_classes"]
    else:
        if dataset_name not in (None,"synthetic-smoke"):
            raise ValueError(f"Dataset {dataset_name!r} requires a local image-folder path in Phase 1")
        generator=torch.Generator().manual_seed(seed)
        images=torch.rand((60,*input_shape), generator=generator)
        labels=torch.randint(0,num_classes,(60,), generator=generator)
        dataset=tensor_dataset(images,labels)
        metadata={"name":dataset_name or "synthetic-smoke", "source":None,
                  "num_samples":len(dataset), "num_classes":num_classes,
                  "classes":[str(i) for i in range(num_classes)],
                  "input_shape":list(input_shape), "channels":input_shape[0],
                  "note":"Synthetic data validates pipeline mechanics, not model quality."}
    (train_loader, val_loader, test_loader), split=make_loaders(
        dataset,batch_size=batch_size,validation_fraction=validation_fraction,
        test_fraction=test_fraction,seed=seed if split_seed is None else split_seed,num_workers=num_workers,
        horizontal_flip=horizontal_flip,split_indices_override=dataset_split_indices,stratified=stratified_split,
        random_crop_padding=random_crop_padding,color_jitter=color_jitter)
    memory=None; memory_provenance=None
    imported_candidates=list(initial_candidate_genomes or ())
    if architecture_memory_path:
        from .phase4_memory import ArchitectureMemory
        from .phase4_transfer import prepare_memory_initialization
        memory=ArchitectureMemory(architecture_memory_path)
        if memory_reuse_ratio>0:
            memory_query={"dataset":metadata,"input_shape":list(input_shape),"num_classes":num_classes,
                "architecture":{"max_depth":max_depth,"max_channels":max_channels,"max_width":max_width,
                    "layer_types":list(layer_types),"channel_options":list(channel_options),
                    "hidden_width_options":list(hidden_width_options),"kernel_options":list(kernel_options)},
                "constraints":constraints or {},"hardware":{"device":str(resolve_device(device))},
                "objectives":list(objectives)}
            memory_provenance=prepare_memory_initialization(memory,memory_query,
                population_size=population_size,reuse_ratio=memory_reuse_ratio,filters=memory_reuse_filters)
            imported_candidates=memory_provenance["candidate_genomes"]+imported_candidates
    metadata["split"]={"train":split.train,"validation":split.validation,"test":split.test,"seed":seed if split_seed is None else split_seed}
    if dataset_split_indices is not None:
        metadata["split_indices"]={"train":list(dataset_split_indices[0]),
            "validation":list(dataset_split_indices[1]),"test":list(dataset_split_indices[2])}
    metadata["batch_size"]=batch_size; metadata["num_workers"]=num_workers
    training_config=TrainingConfig(epochs=epochs,learning_rate=learning_rate,
        weight_decay=weight_decay,optimizer=optimizer,patience=patience,
        min_delta=min_delta,monitor=monitor,device=device,
        seed=seed if training_seed is None else training_seed,max_batches=max_batches,lr_scheduler=lr_scheduler)
    algorithm_options=algorithm_options or {}
    search_config={"algorithm":algorithm, "population_size":population_size,
        "generations":generations, "mutation_rate":mutation_rate,
        "crossover_rate":crossover_rate,"elite_count":elite_size,
        "selection":selection,"tournament_size":tournament_size,
        "evaluation_budget":evaluation_budget,"target_accuracy":target_accuracy,
        "time_budget_seconds":time_budget_seconds, "objectives":list(objectives),
        "objective_weights":objective_weights or {},
        "objective_normalization":objective_normalization or {}, "constraints":constraints or {},
        "algorithm_options":algorithm_options}
    run_seed_protocol={"experiment_seed":seed,
        "split_seed":seed if split_seed is None else split_seed,
        "search_seed":seed if search_seed is None else search_seed,
        "training_seed":seed if training_seed is None else training_seed}
    run_config={"experiment_name":experiment_name or dataset_name or "phase1_nas",
                "problem_id":problem_id,"dataset":metadata,
                "training":asdict(training_config), "search":search_config,
                "seed_protocol":run_seed_protocol,
                "augmentation":{"horizontal_flip":bool(horizontal_flip),
                    "random_crop_padding":int(random_crop_padding),"color_jitter":float(color_jitter)},
                "early_pruning":bool(early_pruning),
                "search_doctor":dict(search_doctor_config or {}),
                "transferred_candidate_count":len(imported_candidates),
                "phase4":{"architecture_memory_path":str(architecture_memory_path) if architecture_memory_path else None,
                    "memory_reuse_ratio":memory_reuse_ratio,"memory_reuse_filters":memory_reuse_filters,
                    "surrogate_model_path":str(surrogate_model_path) if surrogate_model_path else None,
                    "surrogate_candidate_pool_size":surrogate_candidate_pool_size,
                    "robustness_config":robustness_config,"calibration_config":calibration_config,
                    "cluster_config":cluster_config,"surrogate_update_frequency":surrogate_update_frequency},
                "architecture":{"min_conv":min_conv,"max_conv":max_conv,
                    "max_channels":max_channels,"max_width":max_width,"max_depth":max_depth,
                    "min_depth_layers":min_depth_layers,
                    "layer_types":list(layer_types),
                    "channel_options":list(channel_options),"hidden_width_options":list(hidden_width_options),
                    "kernel_options":list(kernel_options),"activation_options":list(activation_options),
                    "dropout_rates":list(dropout_rates)},
                "hardware":{"device":device},
                "robustness":{"enabled":bool(robustness_config) or "robustness" in objectives or "robustness_accuracy" in objectives,
                    "corruption":"additive_gaussian_pixel_noise",
                    "noise_std":robustness_noise_std,"seed":seed,"phase4_config":robustness_config}}
    store=ExperimentStore(output); record=store.create(run_config, metadata,seed,artifact_root)
    record["problem_id"]=problem_id
    experiment_id=record["experiment_id"]; artifact_dir=Path(record["artifact_dir"])
    phase3_features=extract_search_space_features(run_config, metadata, split).to_dict()
    record["search_space_features"]=phase3_features
    record["search_space_feature_normalization"]=FEATURE_NORMALIZATION_RULES
    record["record_schema_version"]="phase3-experiment-1.0"
    record["result_schema_version"]="evolve-result-1.1"
    record["initial_strategy_decision"]=strategy_decision
    record["search_state_snapshots"]=[]
    record["search_doctor_diagnostics"]=[]
    record["search_doctor_interventions"]=[]
    if memory_provenance:
        from .phase4_transfer import attach_initialization_lineage
        attach_initialization_lineage(record,memory_provenance)
    store.save(record)
    monitor_budget=int(evaluation_budget or population_size*generations)
    doctor_options=dict(search_doctor_config or {})
    search_doctor=SearchDoctor(DoctorConfig(**doctor_options))
    active_search=None
    handled_doctor_issues=set()

    def record_monitoring_snapshot(best_candidate=None):
        current=store.get(experiment_id)
        state=build_search_state(current.get("evaluations", []), algorithm=algorithm,
            budget=monitor_budget, history=current.get("search_history", []),
            pareto_front_size=len(current.get("observed_pareto_front", [])),
            objectives=objectives)
        snapshot=monitoring_snapshot(experiment_id, phase3_features, state,
                                     best_candidate=best_candidate)
        current.setdefault("search_state_snapshots", []).append(snapshot)
        diagnostics=search_doctor.diagnose(state, current.get("evaluations", []),
                                           experiment_id=experiment_id, algorithm=algorithm)
        current.setdefault("search_doctor_diagnostics", []).extend(item.to_dict() for item in diagnostics)
        if search_doctor.config.automatic_mode and active_search is not None:
            for diagnostic in diagnostics:
                if diagnostic.issue in handled_doctor_issues or state.budget_remaining<1: continue
                action=None; parameters={}
                if diagnostic.issue=="low_diversity":
                    action="diversity_injection"; parameters={"count":1,
                        "exclude_ids":[item.get("architecture_id") for item in current.get("evaluations",[])]}
                elif diagnostic.issue in ("stagnation","poor_improvement_per_budget"):
                    action=("partial_restart" if hasattr(active_search,"schedule_partial_restart")
                            else "diversity_injection")
                    parameters={"count":1,"exclude_ids":[item.get("architecture_id")
                        for item in current.get("evaluations",[])]}
                elif diagnostic.issue=="invalid_candidates" and hasattr(active_search,"adjust_mutation_rate"):
                    action="mutation_rate_adjustment"; parameters={"delta":-.05,"minimum":.05,"maximum":.8}
                if action:
                    intervention=search_doctor.apply_intervention(diagnostic,action=action,
                        search=active_search,generator=arch_generator,parameters=parameters,
                        preserve_best=True)
                    intervention["evaluation_count"]=state.evaluation_count
                    intervention["best_fitness_before"]=state.best_fitness
                    current.setdefault("search_doctor_interventions",[]).append(intervention)
                    handled_doctor_issues.add(diagnostic.issue)
        store.save(current)
    arch_generator=RandomGenerator(input_shape,num_classes,
        seed=seed if search_seed is None else search_seed,min_conv=min_conv,
        max_conv=max_conv,max_channels=max_channels,max_width=max_width,max_depth=max_depth,
        channel_options=channel_options,hidden_width_options=hidden_width_options,
        kernel_options=kernel_options,activation_options=activation_options,
        dropout_rates=dropout_rates,depthwise="depthwise_separable" in layer_types)
    surrogate_predictions={}
    earlier_curves=[]
    throttle=Throttle()
    resumed=[item for item in (resumed_evaluations or []) if item.get("status")=="completed" and item.get("genome")
             and item.get("metrics") and Path(item["metrics"].get("checkpoint_path") or "").is_file()]
    resumed=resumed[:max(0,monitor_budget-1)]
    if resumed:
        for item in resumed:
            # Each reused candidate keeps its own checkpoint so this run can still export the winner.
            checkpoint=artifact_dir/f"{item['architecture_id']}.pt"
            shutil.copyfile(item["metrics"]["checkpoint_path"],checkpoint)
            metrics={**item["metrics"],"checkpoint_path":str(checkpoint),"reused_from_earlier_run":True}
            store.append(experiment_id,"evaluations",{"architecture_id":item["architecture_id"],
                "genome":item["genome"],"status":"completed","metrics":metrics})
            item["metrics"]=metrics
        record=store.get(experiment_id); record["resumed_evaluation_count"]=len(resumed); store.save(record)
    for raw in imported_candidates:
        try:
            genome=raw if isinstance(raw,Genome) else Genome.from_dict(raw)
            validate_genome(genome,max_channels=max_channels,max_width=max_width,max_depth=max_depth)
            if hasattr(arch_generator,"_injected_genomes"):
                arch_generator._injected_genomes.append(genome.clone())
        except (KeyError,TypeError,ValueError) as exc:
            raise ValueError(f"Invalid transferred candidate genome: {exc}") from exc

    if surrogate_model_path:
        if not memory or surrogate_candidate_pool_size<1:
            raise ValueError("Surrogate candidate ranking requires architecture_memory_path and a positive candidate pool size")
        from .phase4_surrogate import SurrogateModel
        surrogate=SurrogateModel.load(surrogate_model_path)
        pool=list(imported_candidates)
        while len(pool)<surrogate_candidate_pool_size:
            pool.append(arch_generator.generate())
        context={"dataset":metadata,"search_space":{"architecture":run_config["architecture"],
            "constraints":constraints or {}},"hardware":{"device":device}}
        surrogate_objectives=tuple(item.name for item in selected_objectives)
        try:
            if arch_generator.depthwise:
                raise ValueError("Surrogate not applicable: it was not trained on depthwise separable blocks")
            ranking=surrogate.rank_candidates(pool,context=context,objectives=surrogate_objectives,
                direct_evaluation_count=max(1,min(population_size,evaluation_budget or population_size)),
                exploration_fraction=surrogate_exploration_fraction,seed=seed)
            selected=ranking["selected"]
        except ValueError as exc:
            # A missing/unreliable objective model falls back to real evaluation.
            direct_count=max(1,min(len(pool),evaluation_budget or population_size))
            selected=[{"architecture_id":(item.architecture_id if isinstance(item,Genome) else Genome.from_dict(item).architecture_id),
                "genome":(item.to_dict() if isinstance(item,Genome) else item)} for item in pool[:direct_count]]
            ranking={"policy":{"fallback":"full_direct_evaluation",
                "reason":f"{type(exc).__name__}: {exc}","selected_count":len(selected),
                "predictions_are_not_actual_evaluations":True},"selected":selected,"ranking":[]}
        arch_generator._injected_genomes=[]
        for item in selected:
            genome=Genome.from_dict(item["genome"])
            arch_generator._injected_genomes.append(genome.clone())
            if item.get("predicted_metrics"):
                surrogate_predictions[genome.architecture_id]=item
        record["surrogate_candidate_ranking"]={"policy":ranking["policy"],
            "candidate_pool_count":len(pool),"selected_architecture_ids":[item["architecture_id"] for item in selected],
            "ranking":[{key:item.get(key) for key in ("architecture_id","predicted_metrics",
                "uncertainty_model_disagreement","objective_rank_score","uncertainty_score","ranking_score")}
                for item in ranking["ranking"]]}
        store.save(record)

    def evaluate(genome):
        if cancellation_check is not None and cancellation_check():
            raise KeyboardInterrupt("Experiment cancellation requested by user")
        checkpoint=artifact_dir/f"{genome.architecture_id}.pt"
        evaluation_start=time.perf_counter()
        try:
            model=build_model(genome)
            curve=[]
            def prune(epoch,validation):
                curve.append(validation["accuracy"])
                return should_prune(epoch,validation["accuracy"],earlier_curves)
            def epoch_done(epoch,epochs_total,validation):
                if throttle.ready():
                    epoch_callback({"current_candidate":genome.architecture_id,"epoch":epoch,
                        "epochs_total":epochs_total,"epoch_val_accuracy":validation["accuracy"]})
            training=train_model(model,train_loader,val_loader,training_config,checkpoint,genome=genome,
                prune_callback=prune if early_pruning else None,
                epoch_callback=epoch_done if epoch_callback is not None else None)
            if early_pruning:
                # The callback is not called after the last epoch, so read the curve from the history.
                earlier_curves.append([row["validation"]["accuracy"] for row in training["history"]])
            measured=evaluate_model(model,val_loader,device)
            if robustness_config or "robustness" in objectives or "robustness_accuracy" in objectives:
                if robustness_config:
                    from .phase4_robustness import evaluate_robustness_suite
                    measured.update(evaluate_robustness_suite(model,val_loader,device,
                        corruptions=robustness_config.get("corruptions"),
                        severities=robustness_config.get("severities",(.2,.5)),seed=seed,
                        max_batches=robustness_config.get("max_batches")))
                else:
                    measured.update(evaluate_gaussian_noise_robustness(model,val_loader,device,
                        noise_std=robustness_noise_std,seed=seed))
            prediction=surrogate_predictions.get(genome.architecture_id)
            if prediction:
                from .phase4_surrogate import record_prediction_errors
                result_prediction={"predicted_metrics":prediction.get("predicted_metrics",{}),
                    "uncertainty_model_disagreement":prediction.get("uncertainty_model_disagreement",{}),
                    "uncertainty_interpretation":prediction.get("uncertainty_interpretation")}
            else: result_prediction=None
            result={**measured,"status":"completed","training_seconds":training["training_seconds"],
                    "evaluation_duration_seconds":time.perf_counter()-evaluation_start,
                    "validation_accuracy":measured["accuracy"],"validation_loss":measured["loss"],
                    "history":training["history"],"training_history":training["history"],
                    "best_epoch":training["best_epoch"],
                    "checkpoint_path":str(checkpoint)}
            if training["pruned_at_epoch"]:
                epochs_run=len(training["history"])
                result.update(pruned=True,pruned_at_epoch=training["pruned_at_epoch"],
                    pruned_validation_accuracy=training["history"][-1]["validation"]["accuracy"],
                    # An upper bound: early stopping might also have ended this candidate sooner.
                    seconds_saved_estimate=training["training_seconds"]/epochs_run*(training_config.epochs-epochs_run))
            if result_prediction:
                result["surrogate_prediction"]=result_prediction
                result["surrogate_prediction_errors"]=record_prediction_errors(result_prediction,measured)
            store.append(experiment_id,"evaluations",{"architecture_id":genome.architecture_id,
                "genome":genome.to_dict(),"status":"completed","metrics":result})
            record_monitoring_snapshot(genome.architecture_id)
            if evaluation_callback is not None:
                try:evaluation_callback({"architecture_id":genome.architecture_id,"genome":genome.to_dict(),
                    "status":"completed","metrics":result})
                except Exception:logger.exception("Evaluation callback failed; keeping NAS execution active")
            if progress_callback is not None:
                try:progress_callback({"experiment_id":experiment_id,"evaluations_completed":len(store.get(experiment_id).get("evaluations",[])),
                    "evaluation_budget":monitor_budget,"best_validation_accuracy":max((value for value in ((item.get("metrics") or {}).get("validation_accuracy") for item in store.get(experiment_id).get("evaluations",[])) if value is not None),default=None),"message":"Candidate evaluated"})
                except Exception:logger.exception("Progress callback failed; keeping NAS execution active")
            return result
        except Exception as exc:
            logger.exception("Candidate %s failed", genome.architecture_id)
            store.append(experiment_id,"evaluations",{"architecture_id":genome.architecture_id,
                "genome":genome.to_dict(),"status":"failed",
                "error":f"{type(exc).__name__}: {exc}",
                "evaluation_duration_seconds":time.perf_counter()-evaluation_start,
                "checkpoint_path":str(checkpoint) if checkpoint.exists() else None})
            record_monitoring_snapshot()
            if progress_callback is not None:
                try:progress_callback({"experiment_id":experiment_id,"evaluations_completed":len(store.get(experiment_id).get("evaluations",[])),
                    "evaluation_budget":monitor_budget,"message":"Candidate evaluation failed"})
                except Exception:logger.exception("Progress callback failed; keeping NAS execution active")
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            raise
        except KeyboardInterrupt:
            store.append(experiment_id,"evaluations",{"architecture_id":genome.architecture_id,
                "genome":genome.to_dict(),"status":"interrupted","error":"Interrupted by user"})
            raise
        finally:
            if "model" in locals():
                del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def generation_callback(row, best_genome):
        save_genome(best_genome,artifact_dir/f"generation_{row['generation']:04d}_best.json")
        record=store.get(experiment_id)
        record["generations"].append(row)
        for candidate in row["population"]:
            aid=candidate["architecture_id"]
            record["architecture_lineage"].setdefault(aid,{
                "parents":candidate.get("parents",[]),"operators":candidate.get("operators",[]),
                "generation":row["generation"]})
        store.save(record)

    try:
        if algorithm in ("genetic_algorithm", "genetic-algorithm", "genetic"):
            ga_objectives=resolve_objectives(objectives)
            def ga_fitness(metrics):
                violations=constraint_violations(metrics,constraints)
                if violations:
                    raise ValueError(f"Candidate violates hard constraints: {violations}")
                return scalar_fitness(metrics,ga_objectives,objective_weights,objective_normalization)
            search = GeneticAlgorithm(arch_generator,evaluate,population_size=population_size,
                mutation_rate=mutation_rate,crossover_rate=crossover_rate,elite_size=elite_size,
                seed=seed if search_seed is None else search_seed,selection=selection,tournament_size=tournament_size,
                evaluation_budget=evaluation_budget,target_accuracy=target_accuracy,
                time_budget_seconds=time_budget_seconds,
                constraints={"max_channels":max_channels,"max_width":max_width,"max_depth":max_depth},
                fitness_function=ga_fitness)
            active_search=search
            if resumed:search.seed_evaluations(resumed)
            result=search.run(generations,generation_callback=generation_callback)
            best_genome=result["best_genome"]
        else:
            strategy_types={"random":RandomSearch,"random_search":RandomSearch,
                "hill_climbing":HillClimbing,"simulated_annealing":SimulatedAnnealing,"nsga2":NSGA2}
            if algorithm not in strategy_types:
                raise ValueError(f"Unsupported search algorithm: {algorithm}")
            strategy_options=dict(algorithm_options)
            budget=strategy_options.pop("budget",evaluation_budget or population_size*generations)
            for key in ("max_channels", "max_width", "max_depth"):
                strategy_options.pop(key, None)
            common={"budget":budget,"seed":seed if search_seed is None else search_seed,"objectives":objectives,
                    "weights":objective_weights,"normalization":objective_normalization,
                    "constraints":constraints or {}}
            if algorithm in ("nsga2",):
                search=strategy_types[algorithm](arch_generator,evaluate,**common,
                    population_size=strategy_options.pop("population_size",population_size),
                    generations=strategy_options.pop("generations",generations),**strategy_options)
            else:
                search=strategy_types[algorithm](arch_generator,evaluate,**common,**strategy_options)
            active_search=search
            if resumed:search.seed_evaluations(resumed)
            result=search.run()
            best_genome=(Genome.from_dict(result["best_genome"])
                         if result.get("best_genome") else None)
            if best_genome is None:
                raise RuntimeError("Search completed without a feasible candidate")
            # Normalize strategy outputs to the Phase 1 persisted result shape.
            result["best_genome"] = best_genome
            result["best_fitness"] = search._fitness(result["best_candidate"])
            result["lineage"] = {}
        save_genome(best_genome,artifact_dir/"best_architecture.json")
        stored=store.get(experiment_id)
        existing={candidate["architecture_id"] for candidate in stored["evaluations"]}
        for architecture_id, outcome in result.get("results", {}).items():
            payload=outcome["result"]
            if architecture_id not in existing:
                stored["evaluations"].append({"architecture_id":architecture_id,
                    "genome":result["genomes"].get(architecture_id),
                    "status":payload.get("status","not_evaluated"),
                    "error":payload.get("error"),"fitness":outcome.get("fitness")})
            else:
                candidate=next(item for item in stored["evaluations"]
                               if item["architecture_id"]==architecture_id)
                candidate["status"]=payload.get("status",candidate.get("status","not_evaluated"))
                if payload.get("error"): candidate["error"]=payload["error"]
                candidate["fitness"]=outcome.get("fitness")
        if algorithm not in ("genetic_algorithm", "genetic-algorithm", "genetic"):
            by_id={item["architecture_id"]:item for item in result.get("evaluations", [])}
            for candidate in stored["evaluations"]:
                if candidate.get("architecture_id") in by_id:
                    candidate.update({k:v for k,v in by_id[candidate["architecture_id"]].items()
                                      if k in ("status", "constraint_violations", "objective_values")})
            stored["search_history"] = result.get("history", [])
            stored["pareto_front"] = [item["architecture_id"] for item in result.get("pareto_front", [])
                                       if isinstance(item,dict) and item.get("architecture_id")]
            for index,row in enumerate(result.get("history", [])):
                row.setdefault("iteration", row.get("generation", index))
                stored["generations"].append(row)
        stored["architecture_lineage"].update(result["lineage"])
        if early_pruning:
            skipped=[item["metrics"] for item in stored["evaluations"]
                     if isinstance(item.get("metrics"),dict) and item["metrics"].get("pruned")]
            stored["pruned_candidate_count"]=len(skipped)
            stored["search_seconds_saved_estimate"]=sum(item.get("seconds_saved_estimate",0) for item in skipped)
        evaluated=[item for item in stored["evaluations"]
                   if item.get("status")=="completed" and isinstance(item.get("metrics"),dict)]
        observed_front=pareto_front([item["metrics"] for item in evaluated],selected_objectives)
        observed_ids={id(metrics) for metrics in observed_front}
        stored["observed_pareto_front"]=[item["architecture_id"] for item in evaluated
                                         if id(item["metrics"]) in observed_ids]
        best_model=build_model(best_genome)
        checkpoint=artifact_dir/f"{best_genome.architecture_id}.pt"
        if not checkpoint.is_file(): raise FileNotFoundError(f"Best candidate checkpoint is missing: {checkpoint}")
        state=torch.load(checkpoint,map_location="cpu",weights_only=False)
        best_model.load_state_dict(state["state_dict"])
        test_result=evaluate_model(best_model,test_loader,device)
        class_names=[str(name) for name in (metadata.get("classes") or range(num_classes))]
        test_labels,test_probabilities=collect_predictions(best_model,test_loader,device)
        test_result.update(classification_report(test_labels,test_probabilities.argmax(dim=1),class_names))
        try:
            stored["review"]=build_review(best_model,test_loader.dataset,test_labels,test_probabilities,
                class_names,artifact_dir/"review",seed=seed,explain=explain)
        except Exception as exc:  # review images are optional and must not fail a finished search
            stored["review"]={"generated":False,"error":f"{type(exc).__name__}: {exc}"}
        if "robustness" in objectives or "robustness_accuracy" in objectives:
            test_result.update(evaluate_gaussian_noise_robustness(best_model,test_loader,device,
                noise_std=robustness_noise_std,seed=seed))
        if robustness_config:
            from .phase4_robustness import evaluate_robustness_suite
            test_result.update(evaluate_robustness_suite(best_model,test_loader,device,
                corruptions=robustness_config.get("corruptions"),severities=robustness_config.get("severities",(.2,.5)),
                seed=seed,max_batches=robustness_config.get("max_batches")))
            test_result["robustness_source"]="final_test_after_architecture_selection"
        post_loaders=(train_loader,val_loader,test_loader)
        exported_model=best_model
        stored["exported_checkpoint"]=checkpoint.name
        if final_retrain_epochs:
            validation_accuracy=next((item["metrics"].get("validation_accuracy") for item in stored["evaluations"]
                if item.get("architecture_id")==best_genome.architecture_id and isinstance(item.get("metrics"),dict)),None)
            retrained,stored["final_retrain"]=final_retrain(best_genome,post_loaders,training_config,final_retrain_epochs,
                search_validation_accuracy=validation_accuracy,artifact_dir=artifact_dir)
            retrain_test=stored["final_retrain"]["test_metrics"]
            labels,probabilities=collect_predictions(retrained,test_loader,device)
            retrain_test.update(classification_report(labels,probabilities.argmax(dim=1),class_names))
            if stored["final_retrain"]["exported"]:
                exported_model=retrained
                stored["exported_checkpoint"]=stored["final_retrain"]["checkpoint_file"]
        if compare_baseline:
            stored["baseline_comparison"]=compare_baselines(post_loaders,training_config,input_shape=input_shape,
                num_classes=num_classes,max_channels=max_channels,max_width=max_width,max_depth=max_depth)
        if calibration_config and calibration_config.get("enabled",True):
            from .phase4_uncertainty import evaluate_calibration,evaluate_uncertainty_under_shift,write_reliability_diagram
            calibration=evaluate_calibration(exported_model,val_loader,device,num_bins=calibration_config.get("num_bins",15),
                seed=seed,max_batches=calibration_config.get("max_batches"),
                confidence_warning_threshold=calibration_config.get("confidence_warning_threshold",.9))
            calibration["reliability_diagram_path"]=write_reliability_diagram(calibration,artifact_dir/"reliability_diagram.svg")
            if calibration_config.get("measure_shift_uncertainty",True):
                calibration["shift_uncertainty"]=evaluate_uncertainty_under_shift(best_model,val_loader,device,
                    corruptions=calibration_config.get("shift_corruptions",("gaussian_noise","blur","low_light","reduced_resolution")),
                    severity=calibration_config.get("shift_severity",.5),seed=seed,
                    max_batches=calibration_config.get("max_batches"))
            stored["calibration_metrics"]=calibration
        stored.update({"status":"completed","completed_at":datetime.now(timezone.utc).isoformat(),
            "best_architecture_id":best_genome.architecture_id,
            "best_fitness":result["best_fitness"],"evaluation_count":result["evaluation_count"],
            "termination_reason":result["termination_reason"],"final_test_metrics":test_result,
            "search_state":result.get("search_state"),
            "pareto_front":stored.get("pareto_front", []),
            "search_duration_seconds":(result.get("search_duration_seconds")
                if result.get("search_duration_seconds") is not None else
                (result.get("search_state") or {}).get("search_duration_seconds"))})
        for intervention in stored.get("search_doctor_interventions",[]):
            if intervention.get("status") not in ("scheduled","applied"): continue
            intervention["outcome"]={**(intervention.get("outcome") or {}),
                "best_fitness_after":result.get("best_fitness"),
                "best_fitness_improved":(result.get("best_fitness") is not None and
                    intervention.get("best_fitness_before") is not None and
                    result.get("best_fitness")>intervention["best_fitness_before"]),
                "final_evaluation_count":result.get("evaluation_count")}
            intervention["completed_at"]=datetime.now(timezone.utc).isoformat()
        stored["search_doctor_interventions"]=stored.get("search_doctor_interventions",[])
        stored["algorithm_intervention_events"]=getattr(search,"intervention_events",[])
        store.save(stored)
        if memory:
            stored["architecture_memory_import"]=memory.add_experiment(stored)
            if surrogate_model_path and surrogate_update_frequency>0:
                from .phase4_surrogate import update_surrogate_if_due
                stored["surrogate_update"]=update_surrogate_if_due(list(memory.iter_records()),
                    surrogate_model_path,update_frequency=surrogate_update_frequency,seed=seed)
            if cluster_config and cluster_config.get("enabled",True):
                from .phase4_clustering import cluster_architectures
                memory_records=[item for item in memory.iter_records()
                    if item.get("evaluation_status")=="completed"]
                if len({item.get("architecture_id") for item in memory_records})>=3:
                    stored["architecture_clustering"]=cluster_architectures(memory_records,
                        output_dir=cluster_config.get("output_dir",artifact_dir/"clusters"),seed=seed,
                        include_performance=cluster_config.get("include_performance",False),
                        max_clusters=cluster_config.get("max_clusters",10))
                    memory.assign_clusters(stored["architecture_clustering"]["assignments"],
                        report_id=stored["architecture_clustering"].get("schema_version"),
                        cluster_count=stored["architecture_clustering"].get("selected_cluster_count"))
                else:
                    stored["architecture_clustering"]={"status":"insufficient_architectures",
                        "distinct_architecture_count":len({item.get("architecture_id") for item in memory_records}),
                        "minimum_architectures":3}
            store.save(stored)
        return store.get(experiment_id)
    except Exception as exc:
        record=store.get(experiment_id)
        record.update({"status":"failed","failed_at":datetime.now(timezone.utc).isoformat(),
                       "error":f"{type(exc).__name__}: {exc}"})
        store.save(record)
        raise
    except KeyboardInterrupt:
        record=store.get(experiment_id)
        record.update({"status":"interrupted","interrupted_at":datetime.now(timezone.utc).isoformat(),
                       "error":"Interrupted by user"})
        store.save(record)
        raise
