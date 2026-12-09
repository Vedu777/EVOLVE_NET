"""Equal-budget scratch versus architecture-memory search on a related image task."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.nas.runner import run_experiment
from backend.app.nas.data import image_folder_dataset
from backend.app.nas.phase4_memory import ArchitectureMemory


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",default="datasets/fashion-mnist-folder")
    parser.add_argument("--memory",default="experiments/phase4/architecture_memory_by_task.jsonl")
    parser.add_argument("--source-dataset",default="mnist-10k-folder",
        help="Require transfer architectures to originate from this distinct dataset")
    parser.add_argument("--output",default="experiments/phase4/transfer-comparison")
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,100,123])
    parser.add_argument("--samples-per-class",type=int,default=30)
    parser.add_argument("--budget",type=int,default=2)
    parser.add_argument("--device",default="auto",choices=("auto","cpu","cuda"))
    parser.add_argument("--epochs",type=int,default=1);parser.add_argument("--max-batches",type=int,default=1)
    args=parser.parse_args(argv)
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    classes=sorted(path.name for path in Path(args.dataset).iterdir() if path.is_dir())
    memory=ArchitectureMemory(args.memory);results=[]
    for seed in args.seeds:
        for arm,reuse in (("scratch",0.0),("memory",.5)):
            started=time.perf_counter()
            result=run_experiment(dataset_path=args.dataset,dataset_name=Path(args.dataset).name,
                experiment_name=f"phase4_transfer_{arm}_seed_{seed}",problem_id="fashion_mnist_architecture_transfer",
                output=root/"run_records",seed=seed,population_size=args.budget,generations=args.budget,
                evaluation_budget=args.budget,epochs=args.epochs,batch_size=32,max_batches=args.max_batches,
                device=args.device,input_shape=(3,32,32),num_classes=len(classes),dataset_classes=classes,
                max_samples_per_class=args.samples_per_class,algorithm="random_search",objectives=("accuracy",),
                algorithm_options={"budget":args.budget},architecture_memory_path=args.memory,
                kernel_options=(1,3,5,7),memory_reuse_ratio=reuse,
                memory_reuse_filters={"dataset":args.source_dataset},
                validation_fraction=.15,test_fraction=.15)
            completed=[item for item in result.get("evaluations",[]) if item.get("status")=="completed"]
            row={"seed":seed,"arm":arm,"status":result["status"],"experiment_id":result["experiment_id"],
                "evaluation_count":result.get("evaluation_count"),"best_validation_accuracy":max(
                    (item.get("metrics",{}).get("validation_accuracy",-1) for item in completed),default=None),
                "final_test_metrics":result.get("final_test_metrics"),"architecture_diversity":len(
                    {item.get("architecture_id") for item in completed})/max(1,len(completed)),
                "wall_seconds":time.perf_counter()-started,
                "knowledge_reuse_provenance":result.get("knowledge_reuse_provenance")}
            results.append(row)
    by_seed={seed:{item["arm"]:item for item in results if item["seed"]==seed} for seed in args.seeds}
    deltas=[pair["memory"]["best_validation_accuracy"]-pair["scratch"]["best_validation_accuracy"]
        for pair in by_seed.values() if pair.get("memory",{}).get("best_validation_accuracy") is not None
        and pair.get("scratch",{}).get("best_validation_accuracy") is not None]
    report={"schema_version":"phase4-transfer-comparison-1.0","dataset":str(Path(args.dataset).resolve()),
        "dataset_classes":classes,"samples_per_class":args.samples_per_class,"seed_list":args.seeds,
        "evaluation_budget_per_arm":args.budget,"training":{"epochs":args.epochs,"max_batches":args.max_batches},
        "memory_source_filter":{"dataset":args.source_dataset},
        "architecture_transfer_only":True,"weights_transferred":False,"runs":results,
        "paired_validation_accuracy_difference_memory_minus_scratch":{"count":len(deltas),
            "mean":statistics.mean(deltas) if deltas else None,
            "stdev":statistics.stdev(deltas) if len(deltas)>1 else 0.0,
            "per_seed":dict(zip([seed for seed in args.seeds if seed in by_seed],deltas))},
        "limitations":["Small capped runs demonstrate the transfer workflow, not a definitive performance advantage.",
            "Final test metrics are descriptive only and were not used for selection."]}
    path=root/"transfer_comparison.json";path.write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    print(json.dumps({key:value for key,value in report.items() if key not in ("runs",)},indent=2,default=str))
    return 0


if __name__=="__main__":raise SystemExit(main())
