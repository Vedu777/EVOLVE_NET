"""Config-driven, problem-level Phase 3 benchmark matrix with resumable run keys."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import math
import torch

from .data import image_folder_dataset
from .runner import run_experiment
from .storage import ExperimentStore


PRIMARY_ALGORITHMS=("random_search","genetic_algorithm","hill_climbing","simulated_annealing")
SUPPORTED_ALGORITHMS=PRIMARY_ALGORITHMS+("nsga2",)
MATRIX_SCHEMA_VERSION="1.0"
SUPPORTED_LAYER_TYPES={"conv","residual","max_pool","avg_pool","global_avg_pool",
    "batch_norm","flatten","linear","relu","leaky_relu","gelu","dropout","classifier"}


def _canonical_problem(problem):
    return {key:value for key,value in problem.items() if key not in ("problem_id","description")}


def problem_fingerprint(problem,defaults=None):
    defaults=defaults or {}
    problem_definition={**_canonical_problem(problem),
        "effective_training":{**defaults.get("training",{}),**problem.get("training",{})},
        "effective_split":{**defaults.get("split",{}),**problem.get("split",{})},
        "effective_hardware":{**defaults.get("hardware",{}),**problem.get("hardware",{})},
        "effective_budget":problem.get("evaluation_budget",defaults.get("evaluation_budget")),
        "effective_objectives":problem.get("objectives",[problem.get("objective",defaults.get("objective","validation_accuracy"))])}
    return hashlib.sha256(json.dumps(problem_definition,sort_keys=True,
                                    separators=(",",":"),default=str).encode()).hexdigest()


def validate_problem_set(config):
    problems=config.get("problems")
    if not isinstance(problems,list) or len(problems)<1:
        raise ValueError("Benchmark config must contain a non-empty problems list")
    ids=[problem.get("problem_id") for problem in problems]
    if any(not item for item in ids) or len(set(ids))!=len(ids):
        raise ValueError("Every benchmark problem needs a unique problem_id")
    fingerprints={}
    for problem in problems:
        fingerprint=problem_fingerprint(problem,config.get("defaults"))
        if fingerprint in fingerprints:
            raise ValueError(f"Problems {fingerprints[fingerprint]!r} and {problem['problem_id']!r} have identical configurations")
        fingerprints[fingerprint]=problem["problem_id"]
        dataset=problem.get("dataset") or {}; search_space=problem.get("search_space") or {}
        if not dataset.get("path"): raise ValueError(f"{problem['problem_id']}: dataset.path is required")
        if not dataset.get("class_names"): raise ValueError(f"{problem['problem_id']}: dataset.class_names is required")
        split_config={**config.get("defaults",{}).get("split",{}),**problem.get("split",{})}
        validation_fraction=float(split_config.get("validation_fraction",.15))
        test_fraction=float(split_config.get("test_fraction",.15))
        if min(validation_fraction,test_fraction)<0 or validation_fraction+test_fraction>=1:
            raise ValueError(f"{problem['problem_id']}: invalid train/validation/test split fractions")
        minimum_samples_per_class=sum(fraction>0 for fraction in
            (1-validation_fraction-test_fraction,validation_fraction,test_fraction))
        if dataset.get("samples_per_class") is not None and int(dataset["samples_per_class"])<minimum_samples_per_class:
            raise ValueError(f"{problem['problem_id']}: samples_per_class is too small for train/validation/test splitting")
        if not isinstance(search_space.get("layer_types"),list) or not search_space["layer_types"]:
            raise ValueError(f"{problem['problem_id']}: search_space.layer_types must be specified")
        unknown_layers=set(search_space["layer_types"])-SUPPORTED_LAYER_TYPES
        required_layers={"conv","global_avg_pool","flatten","classifier"}
        if unknown_layers or not required_layers.issubset(search_space["layer_types"]):
            raise ValueError(f"{problem['problem_id']}: unsupported layer types {sorted(unknown_layers)} or required layer types missing")
        if not isinstance(search_space.get("channel_options"),list) or not search_space["channel_options"]:
            raise ValueError(f"{problem['problem_id']}: search_space.channel_options must be specified")
        if int(search_space.get("min_depth",4))!=int(search_space.get("min_conv",1))+3:
            raise ValueError(f"{problem['problem_id']}: this generator's minimum layer depth is min_conv + 3")
        if any(int(value)>int(search_space.get("max_channels",128)) for value in search_space["channel_options"]):
            raise ValueError(f"{problem['problem_id']}: channel_options exceeds max_channels")
        hidden_width_options=search_space.get("hidden_width_options",
            tuple(width for width in (32,64,128,256) if width<=int(search_space.get("max_width",256))))
        if any(int(value)>int(search_space.get("max_width",256)) for value in hidden_width_options):
            raise ValueError(f"{problem['problem_id']}: hidden_width_options exceeds max_width")
        if any(int(value)<1 for value in search_space["channel_options"]):
            raise ValueError(f"{problem['problem_id']}: channel_options must be positive")
        if any(int(value) not in (1,3,5,7) for value in search_space.get("kernel_options",(3,))):
            raise ValueError(f"{problem['problem_id']}: unsupported kernel option")
        if any(float(value)<0 or float(value)>=1 for value in search_space.get("dropout_rates",(.2,))):
            raise ValueError(f"{problem['problem_id']}: dropout_rates must be in [0,1)")
        algorithms=problem.get("algorithms",config.get("defaults",{}).get("algorithms",PRIMARY_ALGORITHMS))
        if any(name not in SUPPORTED_ALGORITHMS for name in algorithms):
            raise ValueError(f"{problem['problem_id']}: unsupported algorithm in {algorithms}")
        objectives=problem.get("objectives",[problem.get("objective","validation_accuracy")])
        if "nsga2" in algorithms and len(objectives)<2:
            raise ValueError(f"{problem['problem_id']}: NSGA-II requires an explicit multi-objective definition")
        if "nsga2" not in algorithms and (len(objectives)!=1 or objectives[0] not in ("validation_accuracy","accuracy")):
            raise ValueError("The primary Phase 3 matrix uses one comparable scalar objective: validation accuracy")
    return problems


def _run_key(problem_id,algorithm,seed):
    return f"{problem_id}::{algorithm}::{int(seed)}"


def _read_segment(segment):
    path=Path(segment["record_path"])
    if not path.is_file(): return None
    return json.loads(path.read_text(encoding="utf-8"))


def _segment_ref(record,store_root):
    return {"experiment_id":record["experiment_id"],
            "record_path":str((store_root/f"{record['experiment_id']}.json").resolve()),
            "status":record.get("status"),"seed":record.get("seed"),
            "evaluation_count":int(record.get("evaluation_count",len(record.get("evaluations",[])))),
            "search_duration_seconds":record.get("search_duration_seconds"),
            "best_architecture_id":record.get("best_architecture_id")}


def _entry_summary(entry):
    segments=[record for segment in entry.get("segments",[]) if (record:=_read_segment(segment))]
    evaluations=[candidate for record in segments for candidate in record.get("evaluations",[])]
    successful=[candidate for candidate in evaluations if candidate.get("status")=="completed" and candidate.get("metrics")]
    best=max(successful,key=lambda candidate:(candidate.get("metrics") or {}).get("validation_accuracy",-math.inf),default=None)
    durations=[float(candidate["metrics"].get("evaluation_duration_seconds",0))
               for candidate in successful if candidate.get("metrics")]
    training=[float(candidate["metrics"].get("training_seconds",0))
              for candidate in successful if candidate.get("metrics")]
    architectures=[candidate.get("architecture_id") for candidate in successful]
    unique_ratio=len(set(architectures))/max(1,len(architectures))
    snapshots=[snapshot for record in segments for snapshot in record.get("search_state_snapshots",[])]
    return {"problem_id":entry["problem_id"],"algorithm":entry["algorithm"],
        "seed":entry["seed"],"status":entry.get("status"),"evaluation_budget":entry["evaluation_budget"],
        "evaluation_count":sum(s.get("evaluation_count",0) for s in entry.get("segments",[])),
        "segment_count":len(entry.get("segments",[])),"best_architecture_id":None if best is None else best["architecture_id"],
        "best_validation_accuracy":None if best is None else best["metrics"].get("validation_accuracy"),
        "best_result":None if best is None else best["metrics"],"evaluations":evaluations,
        "evaluation_failures":sum(candidate.get("status") in ("failed","invalid") for candidate in evaluations),
        "mean_evaluation_duration_seconds":statistics.mean(durations) if durations else None,
        "total_evaluation_duration_seconds":sum(durations),
        "search_duration_seconds":sum(float(record.get("search_duration_seconds") or 0) for record in segments),
        "total_training_seconds":sum(training),"unique_architecture_ratio":unique_ratio,
        "search_state_snapshots":snapshots,
        "algorithm_history":[{"experiment_id":record.get("experiment_id"),
            "history":record.get("search_history",record.get("generations",[])),
            "search_state":record.get("search_state"),
            "search_duration_seconds":record.get("search_duration_seconds")}
            for record in segments],
        "search_space_features":next((record.get("search_space_features") for record in segments
                                        if record.get("search_space_features")),None),
        "segment_records":[{key:value for key,value in segment.items() if key!="record_path"}
                           for segment in entry.get("segments",[])]}


def _find_latest_record(store,experiment_name):
    records=[record for record in store.list_experiments()
             if record.get("config",{}).get("experiment_name")==experiment_name]
    return max(records,key=lambda record:record.get("created_at",""),default=None)


def run_phase3_benchmark(config, *, output="experiments/phase3-benchmark",
                         problem_ids=None, algorithms=None, seeds=None, evaluation_budget=None,
                         resume=False):
    """Execute a selected matrix subset and persist manifest updates after every run.

    Completed problem/algorithm/seed keys are never repeated on resume. Interrupted keys
    continue with only the remaining budget in a new reproducible segment; dataset and split
    seeds remain fixed while search seeds advance deterministically.
    """
    problems=validate_problem_set(config)
    defaults=config.get("defaults",{})
    selected=set(problem_ids or [p["problem_id"] for p in problems])
    unknown=selected-{p["problem_id"] for p in problems}
    if unknown: raise ValueError(f"Unknown problem IDs: {sorted(unknown)}")
    algorithms=tuple(algorithms or defaults.get("algorithms",PRIMARY_ALGORITHMS))
    seeds=tuple(int(seed) for seed in (seeds or defaults.get("seeds",(42,100,123,200,300))))
    if not seeds or len(set(seeds))!=len(seeds): raise ValueError("Seeds must be non-empty and unique")
    if any(name not in SUPPORTED_ALGORITHMS for name in algorithms): raise ValueError("Unsupported algorithm requested")
    overall_budget=int(evaluation_budget or defaults.get("evaluation_budget",8))
    if overall_budget<1: raise ValueError("evaluation_budget must be positive")
    matrix_path=Path(output).resolve(); matrix_path.mkdir(parents=True,exist_ok=True)
    manifest_path=matrix_path/"phase3_benchmark.json"
    schedule={"config":config,"selected_problem_ids":sorted(selected),"algorithms":algorithms,
              "seeds":seeds,"evaluation_budget_override":evaluation_budget}
    config_fingerprint=hashlib.sha256(json.dumps(schedule,sort_keys=True,default=str).encode()).hexdigest()
    if resume and manifest_path.is_file():
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config_fingerprint")!=config_fingerprint:
            raise ValueError("Cannot resume: benchmark configuration differs from the saved matrix")
    else:
        if manifest_path.exists() and not resume:
            raise FileExistsError(f"Benchmark output already exists; use resume=True: {manifest_path}")
        manifest={"schema_version":MATRIX_SCHEMA_VERSION,"status":"running",
            "created_at":datetime.now(timezone.utc).isoformat(),"config_fingerprint":config_fingerprint,
            "benchmark_configuration":config,
            "problem_fingerprints":{p["problem_id"]:problem_fingerprint(p,defaults) for p in problems},
            "configured_problem_count":len(problems),"runs":{}}
    manifest["status"]="running"; manifest["updated_at"]=datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
    try:
        for problem in problems:
            problem_id=problem["problem_id"]
            if problem_id not in selected: continue
            problem_algorithms=tuple(problem.get("algorithms",algorithms))
            # An explicit CLI subset intersects with each problem's compatible algorithms.
            problem_algorithms=tuple(name for name in problem_algorithms if name in algorithms)
            if not problem_algorithms: continue
            dataset_cfg=problem["dataset"]; arch=problem["search_space"]
            training={**defaults.get("training",{}),**problem.get("training",{})}
            split={**defaults.get("split",{}),**problem.get("split",{})}
            hardware={**defaults.get("hardware",{}),**problem.get("hardware",{})}
            budget=int(evaluation_budget or problem.get("evaluation_budget",overall_budget))
            objectives=list(problem.get("objectives",[problem.get("objective","validation_accuracy")]))
            dataset_path=Path(dataset_cfg["path"])
            if not dataset_path.is_absolute(): dataset_path=(Path.cwd()/dataset_path).resolve()
            if not dataset_path.is_dir():
                raise FileNotFoundError(f"{problem_id}: image-folder dataset directory is missing: {dataset_path}")
            for seed in seeds:
                if all(manifest["runs"].get(_run_key(problem_id,algorithm,seed),{}).get("status")=="completed"
                       for algorithm in problem_algorithms):
                    continue
                # Load one deterministic sampled dataset per problem and seed. All algorithms
                # in this seed block share the exact same tensors and split seed.
                dataset,metadata=image_folder_dataset(dataset_path,
                    image_size=tuple(dataset_cfg.get("input_shape",[3,32,32])[-2:]),
                    class_names=dataset_cfg["class_names"],
                    max_samples_per_class=dataset_cfg.get("samples_per_class"),seed=seed)
                for algorithm in problem_algorithms:
                    key=_run_key(problem_id,algorithm,seed)
                    entry=manifest["runs"].get(key)
                    if entry and entry.get("status")=="completed": continue
                    if entry is None:
                        entry={"problem_id":problem_id,"algorithm":algorithm,"seed":seed,
                            "evaluation_budget":budget,"status":"pending","segments":[]}
                        manifest["runs"][key]=entry
                    consumed=sum(int(segment.get("evaluation_count",0)) for segment in entry["segments"])
                    remaining=max(0,budget-consumed)
                    if remaining==0:
                        entry["status"]="completed"; entry["completed_at"]=datetime.now(timezone.utc).isoformat()
                        continue
                    segment_index=len(entry["segments"])
                    segment_seed=int(seed+segment_index*1000003)
                    experiment_name=f"phase3_{problem_id}_{algorithm}_seed{seed}_segment{segment_index}"
                    run_store_root=matrix_path/"run_records"/problem_id
                    run_store=ExperimentStore(run_store_root)
                    entry["status"]="running"; entry["resumed_from_existing_segments"]=bool(segment_index)
                    entry["updated_at"]=datetime.now(timezone.utc).isoformat()
                    manifest["updated_at"]=datetime.now(timezone.utc).isoformat()
                    manifest_path.write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
                    population=max(2,min(4,remaining))
                    generations=max(2,math.ceil(remaining/max(1,population-1))+1)
                    options={"budget":remaining}
                    if algorithm=="nsga2":
                        options.update(population_size=population,generations=generations)
                    try:
                        run=run_experiment(dataset_object=dataset,dataset_metadata=metadata,
                            problem_id=problem_id,
                            dataset_name=dataset_cfg["name"],experiment_name=experiment_name,
                            output=run_store_root,artifact_root=matrix_path/"artifacts"/problem_id,
                            seed=segment_seed,split_seed=seed,search_seed=segment_seed,
                            training_seed=seed,population_size=population,generations=generations,
                            epochs=int(training.get("epochs",1)),batch_size=int(training.get("batch_size",64)),
                            device=hardware.get("device","auto"),max_batches=training.get("max_batches"),
                            validation_fraction=float(split.get("validation_fraction",.15)),
                            test_fraction=float(split.get("test_fraction",.15)),
                            learning_rate=float(training.get("learning_rate",.001)),
                            weight_decay=float(training.get("weight_decay",0)),
                            optimizer=training.get("optimizer","adam"),
                            patience=int(training.get("patience",1)),
                            min_conv=int(arch.get("min_conv",1)),max_conv=int(arch.get("max_conv",3)),
                            max_channels=int(arch.get("max_channels",128)),
                            max_width=int(arch.get("max_width",256)),max_depth=int(arch.get("max_depth",24)),
                            channel_options=tuple(arch.get("channel_options",(16,32,64,128))),
                            layer_types=tuple(arch.get("layer_types")),
                            min_depth_layers=int(arch.get("min_depth",4)),
                            hidden_width_options=tuple(arch.get("hidden_width_options",(32,64,128,256))),
                            kernel_options=tuple(arch.get("kernel_options",(3,))),
                            activation_options=tuple(arch.get("activation_options",("relu","gelu"))),
                            dropout_rates=tuple(arch.get("dropout_rates",(.2,))),
                            evaluation_budget=remaining if algorithm=="genetic_algorithm" else None,
                            algorithm=algorithm,objectives=objectives,
                            constraints=problem.get("constraints",{}),algorithm_options=options)
                        entry["segments"].append(_segment_ref(run,run_store_root))
                        entry["status"]="completed" if run.get("status")=="completed" else "incomplete"
                        entry["updated_at"]=datetime.now(timezone.utc).isoformat()
                    except KeyboardInterrupt:
                        partial=_find_latest_record(run_store,experiment_name)
                        if partial:
                            ref=_segment_ref(partial,run_store_root)
                            if not any(old["experiment_id"]==ref["experiment_id"] for old in entry["segments"]):
                                entry["segments"].append(ref)
                        entry["status"]="interrupted"; entry["updated_at"]=datetime.now(timezone.utc).isoformat()
                        manifest["status"]="interrupted"; manifest["updated_at"]=datetime.now(timezone.utc).isoformat()
                        manifest_path.write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
                        raise
                    except Exception as exc:
                        failed=_find_latest_record(run_store,experiment_name)
                        if failed:
                            ref=_segment_ref(failed,run_store_root)
                            if not any(old["experiment_id"]==ref["experiment_id"] for old in entry["segments"]):
                                entry["segments"].append(ref)
                        entry["status"]="incomplete"; entry["last_error"]=f"{type(exc).__name__}: {exc}"
                        entry["updated_at"]=datetime.now(timezone.utc).isoformat()
                    manifest["updated_at"]=datetime.now(timezone.utc).isoformat()
                    manifest_path.write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
                    # A failed segment with no evaluations cannot make progress on automatic resume.
                    latest=entry["segments"][-1] if entry["segments"] else None
                    if entry.get("status")=="incomplete" and (latest is None or latest.get("evaluation_count",0)==0):
                        break
    except KeyboardInterrupt:
        raise
    manifest["runs"]=dict(sorted(manifest["runs"].items()))
    manifest["run_summaries"]=[]
    definitions={p["problem_id"]:p for p in problems}
    for entry in manifest["runs"].values():
        summary=_entry_summary(entry)
        definition=definitions[entry["problem_id"]]
        summary.update({"problem_group":manifest["problem_fingerprints"][entry["problem_id"]],
            "problem_configuration":_canonical_problem(definition),
            "objectives":definition.get("objectives",[definition.get("objective","validation_accuracy")]),
            "dataset":definition.get("dataset"),"evaluation_budget":entry["evaluation_budget"]})
        manifest["run_summaries"].append(summary)
    all_selected=[entry for entry in manifest["runs"].values()
                  if entry["problem_id"] in selected and entry["algorithm"] in algorithms]
    manifest["status"]=("completed" if all(item.get("status")=="completed" for item in all_selected)
                        and all_selected else "incomplete")
    manifest["completed_at"]=datetime.now(timezone.utc).isoformat() if manifest["status"]=="completed" else None
    manifest["updated_at"]=datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
    return manifest
