"""Compare equal-budget accuracy-only and robustness-aware search across seeds."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.nas.runner import run_experiment


CORRUPTIONS=("blur","gaussian_noise","low_light","brightness","haze","smoke",
    "contrast_reduction","contrast_enhancement","reduced_resolution")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",default="datasets/fashion-mnist-folder")
    parser.add_argument("--output",default="experiments/phase4/robustness-comparison")
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,100,123])
    parser.add_argument("--samples-per-class",type=int,default=30)
    parser.add_argument("--budget",type=int,default=8)
    parser.add_argument("--device",default="auto",choices=("auto","cpu","cuda"))
    args=parser.parse_args(argv)
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    classes=sorted(path.name for path in Path(args.dataset).iterdir() if path.is_dir())
    robustness={"corruptions":CORRUPTIONS,"severities":[.2,.5],"max_batches":1}
    population_size=min(4,args.budget);generations=max(1,math.ceil(args.budget/population_size))
    runs=[]
    for seed in args.seeds:
        for arm,objectives in (("accuracy_only",("accuracy",)),
                               ("robustness_aware",("accuracy","robustness"))):
            result=run_experiment(dataset_path=args.dataset,dataset_name=Path(args.dataset).name,
                experiment_name=f"phase4_{arm}_seed_{seed}",problem_id="fashion_mnist_robustness",
                output=root/"run_records",seed=seed,population_size=population_size,generations=generations,
                evaluation_budget=args.budget,epochs=1,batch_size=32,max_batches=1,device=args.device,
                input_shape=(3,32,32),num_classes=len(classes),dataset_classes=classes,
                max_samples_per_class=args.samples_per_class,algorithm="nsga2",
                objectives=objectives,algorithm_options={"budget":args.budget,
                    "population_size":population_size,"generations":generations},robustness_config=robustness,
                validation_fraction=.15,test_fraction=.15)
            evaluated=[item for item in result.get("evaluations",[]) if item.get("status")=="completed"]
            best_accuracy=max(evaluated,key=lambda item:item["metrics"].get("validation_accuracy",-1),default=None)
            best_robust=max(evaluated,key=lambda item:item["metrics"].get("robustness_accuracy",-1),default=None)
            runs.append({"seed":seed,"arm":arm,"status":result["status"],
                "evaluation_count":result.get("evaluation_count"),
                "best_validation_accuracy":None if best_accuracy is None else best_accuracy["metrics"].get("validation_accuracy"),
                "best_validation_robustness_accuracy":None if best_robust is None else best_robust["metrics"].get("robustness_accuracy"),
                "best_robustness_candidate_validation_accuracy":None if best_robust is None else best_robust["metrics"].get("validation_accuracy"),
                "final_test_metrics":result.get("final_test_metrics"),
                "robustness_objective_enabled":arm=="robustness_aware"})
    paired={seed:{row["arm"]:row for row in runs if row["seed"]==seed} for seed in args.seeds}
    deltas=[pair["robustness_aware"]["best_validation_robustness_accuracy"]-
        pair["accuracy_only"]["best_validation_robustness_accuracy"] for pair in paired.values()
        if pair["robustness_aware"]["best_validation_robustness_accuracy"] is not None and
           pair["accuracy_only"]["best_validation_robustness_accuracy"] is not None]
    report={"schema_version":"phase4-robustness-comparison-1.0","dataset":str(Path(args.dataset).resolve()),
        "dataset_classes":classes,"samples_per_class":args.samples_per_class,"seed_list":args.seeds,
        "evaluation_budget_per_arm":args.budget,"population_size":population_size,"generations":generations,
        "corruptions":CORRUPTIONS,"severities":[.2,.5],
        "same_seed_split_protocol":True,"runs":runs,
        "paired_best_validation_robustness_difference_robustness_aware_minus_accuracy_only":{
            "count":len(deltas),"mean":statistics.mean(deltas) if deltas else None,
            "stdev":statistics.stdev(deltas) if len(deltas)>1 else 0.0,"per_seed":dict(zip(args.seeds,deltas))},
        "limitations":["Small capped searches test objective wiring and provide exploratory results only.",
            "Final-test metrics are descriptive and were not used to select architectures."]}
    (root/"robustness_comparison.json").write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    print(json.dumps({key:value for key,value in report.items() if key!="runs"},indent=2,default=str))
    return 0


if __name__=="__main__":raise SystemExit(main())
