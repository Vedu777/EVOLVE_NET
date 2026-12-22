"""Write the report card shown under Search intelligence for EVOLVE-NET's own trained models."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.nas.system_report import build_report  # noqa: E402

REFERENCE = "035871d0-a066-44c5-b419-f815218f6354"


def newest(folder, pattern):
    files = sorted(Path(folder).glob(pattern))
    return files[-1] if files else Path(folder) / "missing"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", default=os.getenv("EVOLVE_META_CONTROLLER_PATH") or "experiments/phase3-full/controller/controller.joblib")
    parser.add_argument("--controller-dataset", default="experiments/phase3-full/meta_search_dataset.json")
    parser.add_argument("--surrogate", default=os.getenv("EVOLVE_SURROGATE_MODEL_PATH") or "experiments/phase4/surrogate/surrogate.joblib")
    parser.add_argument("--memory", nargs="+", default=["experiments/phase4/architecture_memory_by_task.jsonl", "experiments/phase4/architecture_memory.jsonl"])
    parser.add_argument("--experiment-id", default=REFERENCE)
    parser.add_argument("--reference-data", default="datasets/aiderv2-demo")
    parser.add_argument("--pilot", default="experiments/phase5-aiderv2-study-capped")
    parser.add_argument("--output", default=os.getenv("EVOLVE_MODEL_REPORT_PATH") or "experiments/system-models/model_report.json")
    args = parser.parse_args()
    run = Path("artifacts/api-runs") / args.experiment_id
    report = build_report(controller=args.controller, controller_dataset=args.controller_dataset,
                          surrogate=args.surrogate, memory=args.memory, experiment_id=args.experiment_id,
                          record=newest(Path("experiments/api-runs") / args.experiment_id, "exp_*.json"),
                          checkpoint_dir=run, reference_data=args.reference_data, pilot=args.pilot)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name in ("controller", "surrogate", "reference_cnn"):
        print(f"{name}: {report[name]['status']} {report[name].get('reason', '')}")
    print(f"Report written to {output}")


if __name__ == "__main__":
    main()
