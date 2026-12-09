"""CLI for configuring, launching, and inspecting Phase 1 NAS experiments."""
import argparse
import json
import os
from pathlib import Path
from .config import load_config
from .core import Settings
from .nas.storage import ExperimentStore
from .nas.runner import run_experiment


def _parser():
    parser=argparse.ArgumentParser(description="Run or inspect EVOLVE-NET search experiments")
    parser.add_argument("--config", default="configs/phase1_demo.yaml", help="YAML configuration path")
    parser.add_argument("--dataset", help="Image-folder root with one subdirectory per class")
    parser.add_argument("--output", help="Experiment output directory")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--population", type=int)
    parser.add_argument("--generations", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", choices=["auto","cpu","cuda"])
    parser.add_argument("--algorithm", choices=["genetic_algorithm","random_search","hill_climbing",
                        "simulated_annealing","nsga2"], help="Search strategy")
    parser.add_argument("--meta-controller", help="Use a trusted trained Meta-Search model (.joblib) for initial strategy selection")
    parser.add_argument("--meta-baseline", action="store_true", help="Use the explicit non-learned initial strategy baseline")
    parser.add_argument("--meta-benchmarks", nargs="+", help="Recorded benchmark JSON files used to build actual meta-search training data")
    parser.add_argument("--build-meta-dataset", help="Output path for a built meta-search dataset JSON")
    parser.add_argument("--meta-dataset", help="Meta-search dataset JSON to train from")
    parser.add_argument("--train-meta-controller", help="Output directory for the trained controller and metadata")
    parser.add_argument("--phase3-adaptive-comparison", action="store_true",
                        help="Run the learned controller with guarded strategy switching against fixed-strategy controls")
    parser.add_argument("--phase3-problem-id", help="Held-out Phase 3 problem ID for an adaptive comparison")
    parser.add_argument("--search-doctor-mode", choices=["recommendation", "automatic"],
                        help="Enable Search Doctor diagnostics and select recommendation-only or opt-in interventions")
    parser.add_argument("--doctor-low-diversity-threshold", type=float,
                        help="Override Search Doctor's unique-genome-ratio threshold")
    parser.add_argument("--doctor-stagnation-evaluations", type=int,
                        help="Override Search Doctor's stagnation window")
    parser.add_argument("--budget", type=int, help="Candidate evaluation budget for non-GA strategies")
    parser.add_argument("--objectives", help="Comma-separated objectives (accuracy,loss,latency,model_size,memory,flops,robustness)")
    parser.add_argument("--benchmark-all", action="store_true", help="Run all supported strategies under an equal evaluation cap")
    parser.add_argument("--seeds", type=int, default=3, help="Number of benchmark seeds")
    parser.add_argument("--benchmark-output", default="experiments/benchmarks", help="Benchmark artifact directory")
    parser.add_argument("--max-batches", type=int,
                        help="Optional training/validation batch cap; omitted or 0 processes every batch")
    parser.add_argument("--architecture-memory", help="Phase 4 JSONL architecture memory path")
    parser.add_argument("--memory-reuse-ratio", type=float, help="Fraction of initial candidates retrieved from memory")
    parser.add_argument("--surrogate-model", help="Trusted Phase 4 surrogate.joblib artifact")
    parser.add_argument("--surrogate-candidate-pool", type=int, help="Generated candidates to screen with the surrogate")
    parser.add_argument("--phase4-robustness", action="store_true", help="Measure configured Phase 4 corruption suite")
    parser.add_argument("--phase4-calibration", action="store_true", help="Calibrate confidence using validation data")
    parser.add_argument("--phase4-cluster", action="store_true", help="Cluster Architecture Memory after the run")
    parser.add_argument("--list-experiments", action="store_true", help="List experiments under --output")
    parser.add_argument("--inspect", metavar="EXPERIMENT_ID", help="Print a stored experiment record")
    parser.add_argument("--inspect-best", metavar="EXPERIMENT_ID", help="Print the best stored architecture and metrics")
    return parser


def main(argv=None):
    args=_parser().parse_args(argv)
    env_settings=Settings.from_env()
    overrides={}
    if args.dataset is not None: overrides.setdefault("dataset",{})["path"]=args.dataset
    if args.output is not None: overrides.setdefault("experiment",{})["output"]=args.output
    if args.seed is not None: overrides.setdefault("experiment",{})["seed"]=args.seed
    if args.population is not None: overrides.setdefault("search",{})["population_size"]=args.population
    if args.generations is not None: overrides.setdefault("search",{})["generations"]=args.generations
    if args.epochs is not None: overrides.setdefault("training",{})["epochs"]=args.epochs
    if args.batch_size is not None: overrides.setdefault("dataset",{})["batch_size"]=args.batch_size
    if args.device is not None: overrides.setdefault("hardware",{})["device"]=args.device
    if args.algorithm is not None: overrides.setdefault("search",{})["algorithm"]=args.algorithm
    if args.budget is not None:
        overrides.setdefault("search",{})["evaluation_budget"]=args.budget
        overrides.setdefault("search",{}).setdefault("algorithm_options",{})["budget"]=args.budget
    if args.objectives is not None: overrides.setdefault("search",{})["objectives"]=[x.strip() for x in args.objectives.split(",") if x.strip()]
    if args.max_batches is not None: overrides.setdefault("training",{})["max_batches"]=args.max_batches
    if args.search_doctor_mode is not None:
        overrides.setdefault("search",{}).setdefault("search_doctor",{})["automatic_mode"]=(args.search_doctor_mode=="automatic")
    if args.doctor_low_diversity_threshold is not None:
        overrides.setdefault("search",{}).setdefault("search_doctor",{})["low_diversity_threshold"]=args.doctor_low_diversity_threshold
    if args.doctor_stagnation_evaluations is not None:
        overrides.setdefault("search",{}).setdefault("search_doctor",{})["stagnation_evaluations"]=args.doctor_stagnation_evaluations
    if "EVOLVE_EXPERIMENT_DIR" in os.environ and args.output is None:
        overrides.setdefault("experiment",{})["output"]=env_settings.experiment_dir
    if "EVOLVE_DEVICE" in os.environ and args.device is None:
        overrides.setdefault("hardware",{})["device"]=env_settings.device
    if "EVOLVE_SEED" in os.environ and args.seed is None:
        overrides.setdefault("experiment",{})["seed"]=env_settings.seed
    config=load_config(args.config,overrides)
    output=config["experiment"].get("output",env_settings.experiment_dir)
    store=ExperimentStore(output)
    if args.list_experiments:
        print(json.dumps(store.list_experiments(),indent=2)); return
    if args.inspect:
        print(json.dumps(store.get(args.inspect),indent=2)); return
    if args.inspect_best:
        best=store.get_best_architecture(args.inspect_best)
        print(json.dumps({"genome":best["genome"].to_dict(),"metrics":best["metrics"],
            "checkpoint_path":best["checkpoint_path"],"architecture_path":str(best["architecture_path"])},indent=2))
        return
    if args.build_meta_dataset:
        if not args.meta_benchmarks:
            raise ValueError("--build-meta-dataset requires one or more --meta-benchmarks JSON files")
        target=Path(args.build_meta_dataset).resolve()
        sources={Path(path).resolve() for path in args.meta_benchmarks}
        if target in sources:
            raise ValueError("Meta-search dataset output must be a different file from every benchmark input")
        from .nas.meta_search import build_meta_search_dataset
        records=[json.loads(Path(path).read_text(encoding="utf-8")) for path in args.meta_benchmarks]
        dataset_record=build_meta_search_dataset(records,output_path=args.build_meta_dataset)
        print(json.dumps({"dataset_version":dataset_record["dataset_version"],
            "labeled_problem_count":len(dataset_record["rows"]),
            "excluded_count":len(dataset_record["excluded"]),
            "output":str(Path(args.build_meta_dataset).resolve())},indent=2))
        if not args.train_meta_controller: return
    if args.train_meta_controller:
        if not args.meta_dataset:
            raise ValueError("--train-meta-controller requires --meta-dataset")
        from .nas.meta_controller import train_controller
        dataset_record=json.loads(Path(args.meta_dataset).read_text(encoding="utf-8"))
        report=train_controller(dataset_record,output_dir=args.train_meta_controller,
                                seed=config["experiment"].get("seed",0))
        print(json.dumps(report,indent=2)); return
    if args.phase3_adaptive_comparison:
        if not args.meta_controller:
            raise ValueError("--phase3-adaptive-comparison requires --meta-controller")
        if not args.phase3_problem_id:
            raise ValueError("--phase3-adaptive-comparison requires --phase3-problem-id")
        from .nas.meta_controller import MetaSearchController
        from .nas.phase3_adaptive import run_phase3_adaptive_comparison
        benchmark_config=json.loads(Path("configs/phase3/benchmark_problems.json").read_text(encoding="utf-8"))
        problem=next((item for item in benchmark_config["problems"]
                      if item["problem_id"]==args.phase3_problem_id),None)
        if problem is None: raise ValueError(f"Unknown Phase 3 problem: {args.phase3_problem_id}")
        problem={**problem,"_defaults":benchmark_config.get("defaults",{})}
        comparison=run_phase3_adaptive_comparison(problem,MetaSearchController.load(args.meta_controller),
            output=args.benchmark_output,seeds=(config["experiment"].get("seed",42),
                                                config["experiment"].get("seed",42)+58),
            evaluation_budget=args.budget or 15)
        print(json.dumps({"problem_id":comparison["problem_id"],
            "aggregate":comparison["aggregate"],
            "adaptive_transitions":[row["record"].get("transitions",[]) for row in comparison["results"] if row["mode"]=="adaptive"],
            "output":str(Path(args.benchmark_output)/"adaptive_comparisons"/f"{problem['problem_id']}.json")},indent=2)); return

    dataset=config["dataset"]; augmentation=dataset.get("augmentation",{})
    architecture=config["architecture"]; training=config["training"]; search=config["search"]
    if args.benchmark_all:
        if not dataset.get("path"):
            raise ValueError("--benchmark-all requires --dataset or dataset.path in the YAML config")
        if args.seeds < 1: raise ValueError("--seeds must be positive")
        from .nas.benchmark import run_benchmark
        benchmark=run_benchmark(dataset_path=dataset["path"],output=args.benchmark_output,
            seeds=range(config["experiment"].get("seed",0),config["experiment"].get("seed",0)+args.seeds),
            evaluation_budget=args.budget or search.get("evaluation_budget") or 8,
            epochs=training.get("epochs",1),batch_size=dataset.get("batch_size",32),
            device=config["hardware"].get("device","auto"),
            max_batches=training.get("max_batches"),
            objectives=search.get("objectives",["accuracy","model_size"]),
            objective_normalization=search.get("objective_normalization"),
            objective_weights=search.get("objective_weights"),constraints=search.get("constraints"),
            robustness_noise_std=search.get("robustness_noise_std",.1))
        print(json.dumps({"benchmark_id":benchmark["benchmark_id"],
            "status":benchmark["status"],"evaluation_budget":benchmark["evaluation_budget"],
            "seeds":benchmark["seeds"],"aggregate":benchmark["aggregate"],
            "visualizations":benchmark["visualizations"],
            "record_path":str(Path(args.benchmark_output)/benchmark["benchmark_id"]/"benchmark.json")},indent=2)); return
    strategy_decision=None
    if args.meta_controller or args.meta_baseline:
        if args.meta_controller and args.meta_baseline:
            raise ValueError("Choose either --meta-controller or --meta-baseline")
        from .nas.phase3_features import extract_search_space_features
        from .nas.adaptive_selection import select_initial_strategy
        metadata={"input_shape":dataset.get("input_shape",[3,32,32]),
                  "num_classes":dataset.get("num_classes",3),
                  "num_samples":None,"task_type":"image_classification"}
        if dataset.get("path"):
            root=Path(dataset["path"])
            if root.is_dir():
                classes=[path for path in root.iterdir() if path.is_dir()]
                metadata["num_classes"]=len(classes)
                metadata["num_samples"]=sum(1 for class_dir in classes for path in class_dir.rglob("*")
                    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
        features=extract_search_space_features({"dataset":metadata,"architecture":architecture,
            "search":search,"hardware":config["hardware"]},metadata).to_dict()
        controller=None
        if args.meta_controller:
            from .nas.meta_controller import MetaSearchController
            try:
                controller=MetaSearchController.load(args.meta_controller)
            except Exception as exc:
                controller_error=f"{type(exc).__name__}: {exc}"
                class FailedController:
                    def recommend(self, *unused_args, **unused_kwargs): raise RuntimeError(controller_error)
                controller=FailedController()
        strategy_decision=select_initial_strategy(features,
            available_strategies=("genetic_algorithm","random_search","hill_climbing",
                                  "simulated_annealing","nsga2"),
            controller=controller, manual_strategy=args.algorithm,
            allow_baseline_fallback=True)
        strategy_decision["decision_features"]=features
        if args.meta_baseline and args.algorithm is None:
            strategy_decision["selector"]="manual_baseline"
        search["algorithm"]=strategy_decision["selected_strategy"]
    result=run_experiment(dataset_path=dataset.get("path"),dataset_name=dataset.get("name"),
        experiment_name=config["experiment"].get("name"),
        input_shape=tuple(dataset.get("input_shape",[3,32,32])),num_classes=dataset.get("num_classes",3),
        output=output,artifact_root=env_settings.artifact_dir,
        seed=config["experiment"].get("seed",0),
        population_size=search.get("population_size",4),generations=search.get("generations",2),
        epochs=training.get("epochs",1),batch_size=dataset.get("batch_size",32),
        device=config["hardware"].get("device","auto"),max_batches=training.get("max_batches"),
        validation_fraction=dataset.get("validation_fraction",.15),test_fraction=dataset.get("test_fraction",.15),
        num_workers=dataset.get("num_workers",0),horizontal_flip=augmentation.get("horizontal_flip",False),
        learning_rate=training.get("learning_rate",.001),weight_decay=training.get("weight_decay",0),
        optimizer=training.get("optimizer","adam"),patience=training.get("early_stopping_patience",3),
        min_delta=training.get("min_delta",0),monitor=training.get("monitor","validation_loss"),
        min_conv=architecture.get("min_conv",1),
        max_conv=architecture.get("max_conv",3),
        max_channels=architecture.get("max_channels",128),
        max_width=architecture.get("max_hidden_width",256),max_depth=architecture.get("max_genome_layers",24),
        mutation_rate=search.get("mutation_rate",.3),crossover_rate=search.get("crossover_rate",.7),
        elite_size=search.get("elite_count",1),selection=search.get("selection","tournament"),
        tournament_size=search.get("tournament_size",3),
        evaluation_budget=search.get("evaluation_budget"),target_accuracy=search.get("target_accuracy"),
        time_budget_seconds=search.get("time_budget_seconds"),
        algorithm=search.get("algorithm","genetic_algorithm"),
        objectives=search.get("objectives",["accuracy"]),
        objective_weights=search.get("objective_weights"),
        objective_normalization=search.get("objective_normalization"),
        constraints=search.get("constraints"),
        robustness_noise_std=search.get("robustness_noise_std",.1),
        algorithm_options=search.get("algorithm_options"),strategy_decision=strategy_decision,
        search_doctor_config=search.get("search_doctor",{}),
        architecture_memory_path=(args.architecture_memory or config.get("phase4",{}).get("architecture_memory_path") or
            ("experiments/phase4/architecture_memory_by_task.jsonl" if args.phase4_cluster else None)),
        memory_reuse_ratio=(args.memory_reuse_ratio if args.memory_reuse_ratio is not None else
            config.get("phase4",{}).get("memory_reuse_ratio",0.0)),
        surrogate_model_path=args.surrogate_model or config.get("phase4",{}).get("surrogate_model_path"),
        surrogate_candidate_pool_size=(args.surrogate_candidate_pool if args.surrogate_candidate_pool is not None else
            config.get("phase4",{}).get("surrogate_candidate_pool_size",0)),
        robustness_config=({"corruptions":["blur","gaussian_noise","low_light","brightness","haze","smoke",
            "contrast_reduction","contrast_enhancement","reduced_resolution"],"severities":[.2,.5],
            "max_batches":training.get("max_batches")} if args.phase4_robustness else config.get("phase4",{}).get("robustness_config")),
        calibration_config=({"enabled":True,"max_batches":training.get("max_batches")} if args.phase4_calibration else
            config.get("phase4",{}).get("calibration_config")),
        cluster_config=({"enabled":True} if args.phase4_cluster else config.get("phase4",{}).get("cluster_config")),
        surrogate_update_frequency=config.get("phase4",{}).get("surrogate_update_frequency",0))
    print(json.dumps({k:v for k,v in result.items() if k != "evaluations"},indent=2))


if __name__ == "__main__": main()
