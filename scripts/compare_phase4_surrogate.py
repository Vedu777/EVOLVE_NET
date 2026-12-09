"""Compare direct evaluation of a fixed candidate pool with surrogate triage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.nas.generator import RandomGenerator
from backend.app.nas.runner import run_experiment


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",default="datasets/fashion-mnist-folder")
    parser.add_argument("--surrogate",default="experiments/phase4/surrogate/surrogate.joblib")
    parser.add_argument("--memory",default="experiments/phase4/architecture_memory_by_task.jsonl")
    parser.add_argument("--output",default="experiments/phase4/surrogate-comparison")
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,100,123])
    parser.add_argument("--samples-per-class",type=int,default=30)
    parser.add_argument("--pool-size",type=int,default=6)
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    args=parser.parse_args(argv)
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    classes=sorted(path.name for path in Path(args.dataset).iterdir() if path.is_dir())
    runs=[]
    for seed in args.seeds:
        generator=RandomGenerator((3,32,32),len(classes),seed=seed)
        pool=[];seen=set()
        while len(pool)<args.pool_size:
            genome=generator.generate()
            if genome.architecture_id not in seen:pool.append(genome.to_dict());seen.add(genome.architecture_id)
        arms=(("full_evaluation",args.pool_size,None),("surrogate_triage",2,args.pool_size))
        for arm,budget,pool_size in arms:
            started=time.perf_counter()
            result=run_experiment(dataset_path=args.dataset,dataset_name=Path(args.dataset).name,
                experiment_name=f"phase4_{arm}_seed_{seed}",problem_id="fashion_mnist_surrogate_triage",
                output=root/"run_records",seed=seed,population_size=budget,generations=budget,
                evaluation_budget=budget,epochs=1,batch_size=32,max_batches=1,device=args.device,
                input_shape=(3,32,32),num_classes=len(classes),dataset_classes=classes,
                max_samples_per_class=args.samples_per_class,algorithm="random_search",objectives=("accuracy",),
                algorithm_options={"budget":budget},
                initial_candidate_genomes=pool if arm=="full_evaluation" else None,
                architecture_memory_path=args.memory if arm=="surrogate_triage" else None,
                surrogate_model_path=args.surrogate if arm=="surrogate_triage" else None,
                surrogate_candidate_pool_size=pool_size or 0)
            evaluated=[item for item in result.get("evaluations",[]) if item.get("status")=="completed"]
            predictions=result.get("surrogate_candidate_ranking",{})
            direct=max(evaluated,key=lambda item:item.get("metrics",{}).get("validation_accuracy",-1),default=None)
            actual_quality={item.get("architecture_id"):item.get("metrics",{}).get("validation_accuracy") for item in evaluated}
            prediction_rows=predictions.get("ranking",[])
            saved=max(0,args.pool_size-len(evaluated))
            runs.append({"seed":seed,"arm":arm,"status":result["status"],
                "candidate_pool_count":args.pool_size,"direct_evaluation_count":len(evaluated),
                "direct_evaluations_saved":saved,"best_direct_validation_accuracy":None if direct is None else
                    direct.get("metrics",{}).get("validation_accuracy"),
                "best_final_test_metrics":result.get("final_test_metrics"),
                "actual_metrics_by_architecture":actual_quality,
                "predicted_ranking":prediction_rows,
                "wall_seconds":time.perf_counter()-started})
    paired={seed:{item["arm"]:item for item in runs if item["seed"]==seed} for seed in args.seeds}
    differences=[pair["surrogate_triage"]["best_direct_validation_accuracy"]-
        pair["full_evaluation"]["best_direct_validation_accuracy"] for pair in paired.values()
        if pair["surrogate_triage"].get("best_direct_validation_accuracy") is not None and
           pair["full_evaluation"].get("best_direct_validation_accuracy") is not None]
    time_differences=[pair["surrogate_triage"]["wall_seconds"]-pair["full_evaluation"]["wall_seconds"]
        for pair in paired.values()]
    relative_time=[1-pair["surrogate_triage"]["wall_seconds"]/max(1e-12,pair["full_evaluation"]["wall_seconds"])
        for pair in paired.values()]
    report={"schema_version":"phase4-surrogate-comparison-1.0","dataset":str(Path(args.dataset).resolve()),
        "dataset_classes":classes,"samples_per_class":args.samples_per_class,"seed_list":args.seeds,
        "fixed_candidate_pool_size":args.pool_size,"direct_budget_full":args.pool_size,"direct_budget_surrogate":2,
        "paired_validation_quality_difference_surrogate_minus_full":{"count":len(differences),
            "mean":statistics.mean(differences) if differences else None,
            "stdev":statistics.stdev(differences) if len(differences)>1 else 0.0,
            "per_seed":dict(zip(args.seeds,differences))},"runs":runs,
        "paired_wall_time_difference_surrogate_minus_full_seconds":{"count":len(time_differences),
            "mean":statistics.mean(time_differences) if time_differences else None,
            "per_seed":dict(zip(args.seeds,time_differences))},
        "relative_wall_time_reduction_surrogate_vs_full":{"mean":statistics.mean(relative_time) if relative_time else None,
            "per_seed":dict(zip(args.seeds,relative_time))},
        "limitations":["The comparison uses small capped training budgets and one dataset.",
            "The full arm uses the same candidate pool and directly evaluates every candidate; surrogate triage directly evaluates two.",
            "Final-test metrics are descriptive only and were not used for model selection."]}
    (root/"surrogate_comparison.json").write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    print(json.dumps({key:value for key,value in report.items() if key!="runs"},indent=2,default=str))
    return 0


if __name__=="__main__":raise SystemExit(main())
