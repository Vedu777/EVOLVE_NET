"""Run matched fixed-strategy comparisons on AIDERv2's official partitions."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.nas.data import image_folder_partitions
from backend.app.nas.benchmark import ALGORITHMS, run_benchmark


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",default="datasets/aiderv2")
    parser.add_argument("--output",default="experiments/phase5-aiderv2-study-capped")
    parser.add_argument("--seeds",nargs="+",type=int,default=[11,22,33])
    parser.add_argument("--budget",type=int,default=2)
    parser.add_argument("--epochs",type=int,default=1)
    parser.add_argument("--max-batches",type=int,default=10,help="Cap train/validation batches per epoch; final test evaluation remains full-partition")
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--algorithms",nargs="+",choices=ALGORITHMS,default=list(ALGORITHMS))
    parser.add_argument("--robustness",action="store_true")
    parser.add_argument("--calibration",action="store_true")
    args=parser.parse_args()
    root=Path(args.dataset).resolve()
    dataset,metadata=image_folder_partitions(root,(32,32),seed=31415)
    split_indices=metadata.pop("split_indices")
    result=run_benchmark(dataset_path=root,output=args.output,seeds=args.seeds,
        evaluation_budget=args.budget,algorithms=args.algorithms,epochs=args.epochs,
        batch_size=128,device=args.device,max_batches=args.max_batches,objectives=("accuracy","model_size"),
        dataset_object=dataset,dataset_metadata=metadata,dataset_split_indices=split_indices,
        experiment_options={"input_shape":(3,32,32),"max_depth":6,"max_channels":16,
            "max_width":32,"min_conv":1,"max_conv":2},
        robustness_config=({"enabled":True,"severities":[.2,.5]} if args.robustness else None),
        calibration_config=({"enabled":True,"max_batches":10} if args.calibration else None))
    print(f"status={result['status']} benchmark={result['benchmark_id']}")
    print(f"split_protocol={result['split_protocol']} seeds={result['seeds']} budget={result['evaluation_budget']}")
    for algorithm,stats in result["aggregate"].items():
        val=stats["best_validation_accuracy"]
        test=stats["final_test_accuracy"]
        print(f"{algorithm}: val={val['mean']} +/- {val['std']}; test={test['mean']} +/- {test['std']}; seeds={stats['seed_count']}")
    print(f"report={Path(args.output)/result['benchmark_id']/'benchmark_report.html'}")


if __name__=="__main__":main()
