"""Import, analyze, and run Phase 4 architecture-search artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.nas.phase4_memory import ArchitectureMemory, ArchitectureZoo


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    imp=sub.add_parser("import",help="Import JSON experiment records into architecture memory")
    imp.add_argument("records",nargs="+");imp.add_argument("--memory",default="experiments/phase4/architecture_memory_by_task.jsonl")
    train=sub.add_parser("train-surrogate",help="Train performance models from actual memory evaluations")
    train.add_argument("--memory",default="experiments/phase4/architecture_memory_by_task.jsonl")
    train.add_argument("--output",default="models/phase4_surrogate");train.add_argument("--seed",type=int,default=0)
    cluster=sub.add_parser("cluster",help="Cluster unique architectures and write JSON/SVG reports")
    cluster.add_argument("--memory",default="experiments/phase4/architecture_memory_by_task.jsonl")
    cluster.add_argument("--output",default="experiments/phase4/clusters");cluster.add_argument("--seed",type=int,default=0)
    cluster.add_argument("--include-performance",action="store_true")
    generate=sub.add_parser("generate-adversary",help="Create valid hard-search scenarios from a base JSON problem")
    generate.add_argument("base_problem");generate.add_argument("--output",default="experiments/phase4/adversary_suite.json")
    generate.add_argument("--seed",type=int,default=0);generate.add_argument("--budget",type=int,default=2)
    run=sub.add_parser("run-adversary",help="Execute a generated adversarial suite")
    run.add_argument("suite");run.add_argument("--output",default="experiments/phase4/adversary")
    run.add_argument("--controller",help="Optional trained Phase 3 Meta-Search controller artifact")
    run.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    run.add_argument("--epochs",type=int,default=1);run.add_argument("--max-batches",type=int,default=1)
    zoo=sub.add_parser("zoo",help="Filter, compare, or export Architecture Zoo entries")
    zoo.add_argument("--memory",default="experiments/phase4/architecture_memory_by_task.jsonl")
    zoo.add_argument("--filters",default="{}");zoo.add_argument("--compare",nargs="*")
    zoo.add_argument("--export-id");zoo.add_argument("--export-path")
    args=parser.parse_args(argv)
    if args.command=="import":
        paths=[]
        for raw in args.records:
            path=Path(raw)
            paths.extend(str(item) for item in path.rglob("exp_*.json") if path.is_dir())
            if path.is_file():paths.append(str(path))
        result=ArchitectureMemory(args.memory).import_paths(paths)
    elif args.command=="train-surrogate":
        from backend.app.nas.phase4_surrogate import train_surrogate
        report=train_surrogate(list(ArchitectureMemory(args.memory).iter_records()),output_dir=args.output,seed=args.seed)
        target_summary={}
        for name,target in report["targets"].items():
            target_summary[name]={key:target.get(key) for key in ("status","sample_count","family_count",
                "architecture_family_count","heldout_count","selected_model","heldout_metrics",
                "heldout_error_by_depth","heldout_error_by_channels") if key in target}
        result={key:report[key] for key in ("model_version","trained_at","seed","training_target_source",
            "training_record_count","unique_actual_record_keys","memory_dataset_sha256","split_protocol","model_path")}
        result["targets"]=target_summary
    elif args.command=="cluster":
        from backend.app.nas.phase4_clustering import cluster_architectures
        memory=ArchitectureMemory(args.memory)
        report=cluster_architectures(list(memory.iter_records()),output_dir=args.output,
            seed=args.seed,include_performance=args.include_performance)
        memory.assign_clusters(report["assignments"],report_id=Path(args.output).name,
            cluster_count=report["selected_cluster_count"])
        result={key:report[key] for key in ("schema_version","random_seed","architecture_count",
            "candidate_cluster_counts","selected_cluster_count","selected_silhouette_score","visualization_path")}
    elif args.command=="generate-adversary":
        from backend.app.nas.phase4_adversary import generate_adversarial_scenarios
        result=generate_adversarial_scenarios(_json(args.base_problem),seed=args.seed,budget=args.budget)
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        Path(args.output).write_text(json.dumps(result,indent=2,default=str),encoding="utf-8")
    elif args.command=="run-adversary":
        from backend.app.nas.phase4_adversary import run_adversarial_suite
        controller=None
        if args.controller:
            from backend.app.nas.meta_controller import MetaSearchController
            controller=MetaSearchController.load(args.controller)
        result=run_adversarial_suite(_json(args.suite),output=args.output,
            training={"epochs":args.epochs,"batch_size":32,"max_batches":args.max_batches},
            hardware={"device":args.device},controller=controller)
    else:
        zoo=ArchitectureZoo(ArchitectureMemory(args.memory))
        if args.export_id:
            if not args.export_path:parser.error("--export-path is required with --export-id")
            result=zoo.export(args.export_id,args.export_path)
        elif args.compare:result=zoo.compare(args.compare)
        else:result=zoo.filter(json.loads(args.filters))
    print(json.dumps(result,indent=2,default=str))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
