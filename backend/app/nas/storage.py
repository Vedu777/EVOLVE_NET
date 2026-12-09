"""Atomic JSONL experiment records and unique artifact directories."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid


class ExperimentStore:
    def __init__(self, root="experiments"):
        self.root=Path(root); self.root.mkdir(parents=True, exist_ok=True)

    def create(self, config, dataset_info=None, seed=0, artifact_root=None):
        experiment_id=f"exp_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        now=datetime.now(timezone.utc).isoformat()
        record={"experiment_id": experiment_id, "status": "running", "created_at": now,
                "started_at": now, "completed_at": None, "seed": seed, "config": config,
                "dataset": dataset_info or {},
                "search_algorithm": (config.get("search", {}).get("algorithm", "genetic_algorithm")
                                     if isinstance(config, dict) else "genetic_algorithm"),
                "evaluations": [], "generations": [], "architecture_lineage": {},
                "artifact_dir":str(Path(artifact_root or self.root)/experiment_id)}
        Path(record["artifact_dir"]).mkdir(parents=True, exist_ok=False)
        self.save(record)
        return record

    def save(self, record):
        path=self.root/f"{record['experiment_id']}.json"
        temp=path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temp.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        for attempt in range(8):
            try:
                temp.replace(path)
                return
            except PermissionError:
                if attempt == 7: raise
                time.sleep(.05 * (attempt + 1))

    def get(self, experiment_id):
        path=self.root/f"{experiment_id}.json"
        if not path.is_file(): raise KeyError(experiment_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def append(self, experiment_id, key, value):
        record=self.get(experiment_id); record.setdefault(key, []).append(value); self.save(record); return record

    def update(self, experiment_id, **fields):
        record=self.get(experiment_id); record.update(fields); self.save(record); return record

    def list_experiments(self, status=None):
        records=[]
        for path in sorted(self.root.glob("exp_*.json"), reverse=True):
            record=json.loads(path.read_text(encoding="utf-8"))
            if status is None or record.get("status") == status: records.append(record)
        return records

    def get_candidate(self, experiment_id, architecture_id):
        record=self.get(experiment_id)
        for candidate in record.get("evaluations", []):
            if candidate.get("architecture_id") == architecture_id: return candidate
        raise KeyError(f"Candidate {architecture_id} not found in experiment {experiment_id}")

    def get_best_architecture(self, experiment_id):
        from .genome import Genome
        record=self.get(experiment_id); architecture_id=record.get("best_architecture_id")
        if not architecture_id: raise KeyError(f"Experiment {experiment_id} has no best architecture")
        candidate=self.get_candidate(experiment_id, architecture_id)
        genome=Genome.from_dict(candidate["genome"])
        metrics=candidate.get("metrics", {})
        return {"genome":genome, "metrics":metrics,
                "checkpoint_path":metrics.get("checkpoint_path"),
                "architecture_path":Path(record.get("artifact_dir",self.root/experiment_id))/"best_architecture.json"}


def save_genome(genome, path):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(genome.to_dict(), indent=2), encoding="utf-8")
