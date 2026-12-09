"""Run the saved Phase 5 PyTorch model on one official AIDERv2 test image."""
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("EVOLVE_DATABASE_URL","sqlite:///./data/phase5-pilot.db")
os.environ.setdefault("EVOLVE_ARTIFACT_DIR","artifacts")
os.environ.setdefault("EVOLVE_ENV","development")

from fastapi.testclient import TestClient
from backend.app.api.app import app


def main():
    experiment_id=os.getenv("EVOLVE_PILOT_EXPERIMENT_ID","ae313f1e-bd92-46ab-b532-20eb3d0310b6")
    image=next(Path("datasets/aiderv2/Test").glob("*/image_*.png"))
    with TestClient(app) as client:
        with image.open("rb") as stream:
            response=client.post(f"/api/v1/inference/{experiment_id}",files={"file":(image.name,stream,"image/png")})
        response.raise_for_status();result=response.json()
    report={"experiment_id":experiment_id,"image":str(image),"split":"official_test",
        "predictions":result["predictions"],"warning":result["warning"],
        "interpretation":"Single-image inference demonstration; not an aggregate evaluation."}
    output=Path("experiments/phase5-aiderv2-pilot/unseen-test-inference.json")
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
