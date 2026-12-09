"""Run/resume the Phase 3 controlled benchmark matrix from a JSON problem file."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.nas.phase3_benchmark import run_phase3_benchmark


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/phase3/benchmark_problems.json")
    parser.add_argument("--output",default="experiments/phase3-benchmark")
    parser.add_argument("--problem",action="append",dest="problems")
    parser.add_argument("--algorithm",action="append",dest="algorithms")
    parser.add_argument("--seed",action="append",type=int,dest="seeds")
    parser.add_argument("--budget",type=int)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    result=run_phase3_benchmark(config,output=args.output,problem_ids=args.problems,
        algorithms=args.algorithms,seeds=args.seeds,evaluation_budget=args.budget,resume=args.resume)
    summaries=result.get("run_summaries",[])
    print(json.dumps({"status":result["status"],"problem_count":result["configured_problem_count"],
        "run_count":len(summaries),"completed_runs":sum(row["status"]=="completed" for row in summaries),
        "incomplete_runs":sum(row["status"]!="completed" for row in summaries),
        "manifest":str((Path(args.output)/"phase3_benchmark.json").resolve())},indent=2))


if __name__=="__main__":
    main()
