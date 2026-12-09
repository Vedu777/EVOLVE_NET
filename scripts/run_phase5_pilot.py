"""Register a local dataset and execute one small job through FastAPI + worker."""
import argparse
import json
import os
from pathlib import Path
import sys
import httpx

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.app.worker import run_worker


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url",default=os.getenv("EVOLVE_API_URL","http://127.0.0.1:8000"))
    parser.add_argument("--dataset",default="aiderv2",help="Path relative to EVOLVE_DATASET_ROOT")
    parser.add_argument("--name",default="AIDERv2 Phase 5 pilot")
    parser.add_argument("--budget",type=int,default=2)
    parser.add_argument("--max-batches",type=int,default=None,help="Optional cap for train/validation batches each epoch; test evaluation stays full")
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--adaptive",action="store_true",help="Use the configured Phase 3 controller and guarded strategy switching")
    parser.add_argument("--controller-path",default=os.getenv("EVOLVE_META_CONTROLLER_PATH"))
    parser.add_argument("--robustness",action="store_true")
    parser.add_argument("--calibration",action="store_true")
    parser.add_argument("--user-token",default=os.getenv("EVOLVE_API_TOKEN",""))
    args=parser.parse_args();headers={}
    if args.controller_path:os.environ["EVOLVE_META_CONTROLLER_PATH"]=args.controller_path
    if args.user_token:headers["Authorization"]=f"Bearer {args.user_token}"
    with httpx.Client(base_url=args.api_url.rstrip("/"),headers=headers,timeout=60) as client:
        root=Path(os.getenv("EVOLVE_DATASET_ROOT","datasets")).resolve()
        requested=Path(args.dataset);requested=(requested if requested.is_absolute() else root/requested).resolve()
        listed=client.get("/api/v1/datasets");listed.raise_for_status()
        existing=next((row for row in listed.json()["items"] if Path(row["path"]).resolve()==requested),None)
        if existing:dataset_id=existing["id"]
        else:
            response=client.post("/api/v1/datasets",json={"name":"AIDERv2","path":args.dataset,"description":"AIDERv2 official train/validation/test image partitions"})
            response.raise_for_status();dataset_id=response.json()["id"]
        body={"name":args.name,"dataset_id":dataset_id,"algorithm":"random_search","objectives":["accuracy"],
            "seed":31415,"input_height":32,"input_width":32,"population_size":2,"generations":1,
            "evaluation_budget":args.budget,"epochs":1,"batch_size":128,"device":args.device,
            "max_batches":args.max_batches,
            "max_depth":6,"max_channels":16,"max_width":32,"phase4_robustness":args.robustness,
            "phase4_calibration":args.calibration,"use_meta_controller":args.adaptive,"adaptive_search":args.adaptive}
        created=client.post("/api/v1/experiments",json=body);created.raise_for_status();experiment_id=created.json()["id"]
    run_worker(args.api_url,once=True)
    with httpx.Client(base_url=args.api_url.rstrip("/"),headers=headers,timeout=60) as client:
        response=client.get(f"/api/v1/experiments/{experiment_id}");response.raise_for_status();detail=response.json()
    report={"experiment_id":experiment_id,"status":detail["status"],"config":detail["config"],
        "progress":detail["progress"],"result":detail.get("result")}
    output=Path("experiments/phase5-aiderv2-pilot");output.mkdir(parents=True,exist_ok=True)
    path=output/f"{experiment_id}.json";path.write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    print(json.dumps({"experiment_id":experiment_id,"status":detail["status"],"evaluation_count":(detail.get("result") or {}).get("evaluation_count"),"final_test_metrics":((detail.get("result") or {}).get("final_test_metrics") or {}),"report":str(path)},indent=2,default=str))


if __name__=="__main__":main()
