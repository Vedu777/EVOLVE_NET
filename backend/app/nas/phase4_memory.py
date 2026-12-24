"""Persistent, versioned architecture knowledge and Architecture Zoo queries."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading

from .genome import Genome


MEMORY_SCHEMA_VERSION = "phase4-architecture-1.0"
_WRITE_LOCK = threading.RLock()


def _hash(value):
    payload=json.dumps(value,sort_keys=True,separators=(",",":"),default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def architecture_fingerprint(genome):
    parsed=genome if isinstance(genome,Genome) else Genome.from_dict(genome)
    return _hash(parsed.to_dict())


def _record_key(record):
    return _hash({"architecture_fingerprint":record["architecture_fingerprint"],
                  "task_signature":record["task_signature"],
                  "search_space_signature":record["search_space_signature"]})


def _flatten_metric(record, metric):
    for evaluation in reversed(record.get("evaluations",[])):
        value=(evaluation.get("metrics") or {}).get(metric)
        if isinstance(value,(int,float)) and math.isfinite(float(value)):
            return float(value)
    return None


def build_architecture_record(experiment, candidate):
    """Convert one actual candidate record, including failures, into a memory record."""
    if (candidate.get("metrics") or {}).get("pruned"):
        raise ValueError("Pruned candidates are only partly trained and are not remembered")
    raw=candidate.get("genome")
    if not isinstance(raw,dict):
        raise ValueError("Architecture memory requires a serialized candidate genome")
    genome=Genome.from_dict(raw)
    config=experiment.get("config") or {}
    dataset=experiment.get("dataset") or config.get("dataset") or {}
    training=config.get("training") or {}
    architecture=config.get("architecture") or {}
    features=experiment.get("search_space_features") or {}
    dataset_description={key:dataset.get(key) for key in (
        "name","source","classes","num_samples","num_classes","input_shape","channels",
        "class_counts","task_type") if key in dataset}
    task_signature=_hash({"dataset_name":dataset.get("name"),
        "task_type":dataset.get("task_type","image_classification"),
        "num_classes":dataset.get("num_classes",genome.num_classes),
        "input_shape":dataset.get("input_shape",list(genome.input_shape))})
    search_space={"architecture":architecture,"features":features,
                  "constraints":(config.get("search") or {}).get("constraints",{})}
    search_signature=_hash(search_space)
    lineage=(experiment.get("architecture_lineage") or {}).get(candidate.get("architecture_id"),{})
    final_metrics=(experiment.get("final_test_metrics") if
                   experiment.get("best_architecture_id")==candidate.get("architecture_id") else None)
    metric_payload=candidate.get("metrics") or {}
    evaluation={"experiment_id":experiment.get("experiment_id"),
        "seed":experiment.get("seed"),"status":candidate.get("status","unknown"),
        "metrics_actual":metric_payload,
        "test_metrics_final_only":final_metrics,
        "split":dataset.get("split",{}),"training_configuration":training,
        "training_seed":(config.get("seed_protocol") or {}).get("training_seed",experiment.get("seed")),
        "error":candidate.get("error"),"fitness":candidate.get("fitness"),
        "checkpoint_path":metric_payload.get("checkpoint_path"),
        "created_at":experiment.get("created_at")}
    fingerprint=architecture_fingerprint(genome)
    return {"schema_version":MEMORY_SCHEMA_VERSION,
        "architecture_id":genome.architecture_id,
        "architecture_fingerprint":fingerprint,
        "genome_schema_version":genome.version,
        "genome":genome.to_dict(),
        "architecture_configuration":architecture,
        "model_configuration":{"input_shape":list(genome.input_shape),"num_classes":genome.num_classes},
        "task":dataset_description,"task_signature":task_signature,
        "dataset_features":dataset_description,
        "dataset_split":dataset.get("split",{}),
        "preprocessing_configuration":dataset.get("preprocessing",{}),
        "search_space":search_space,"search_space_signature":search_signature,
        "search_space_features":features,
        "training_configuration":training,"training_seed":(config.get("seed_protocol") or {}).get("training_seed",experiment.get("seed")),
        "training_duration_seconds":metric_payload.get("training_seconds"),
        "search_lineage":{"source_experiment_id":experiment.get("experiment_id"),
            "search_algorithm":experiment.get("search_algorithm",(config.get("search") or {}).get("algorithm")),
            "parent_architecture_ids":lineage.get("parents",[]),"operators":lineage.get("operators",[]),
            "generation":lineage.get("generation"),"generation_or_iteration":candidate.get("generation",
                candidate.get("iteration")),"discovery_method":experiment.get("search_algorithm")},
        "evaluation_status":candidate.get("status","unknown"),
        "evaluations":[evaluation],"created_at":datetime.now(timezone.utc).isoformat(),
        "source_created_at":experiment.get("created_at"),
        "children_architecture_ids":[]}


class ArchitectureMemory:
    """JSONL-backed architecture memory. Queries stream the archive; writes deduplicate."""
    def __init__(self, path="experiments/phase4/architecture_memory_by_task.jsonl"):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)

    def __len__(self):
        return sum(1 for _ in self.iter_records())

    def iter_records(self):
        if not self.path.is_file(): return
        with self.path.open("r",encoding="utf-8") as handle:
            for line_number,line in enumerate(handle,1):
                if not line.strip(): continue
                try: record=json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Corrupt architecture memory at line {line_number}: {exc}") from exc
                if record.get("schema_version") != MEMORY_SCHEMA_VERSION:
                    raise ValueError(f"Unsupported architecture memory schema at line {line_number}")
                yield record

    def upsert(self, record):
        item=dict(record)
        if item.get("schema_version") != MEMORY_SCHEMA_VERSION:
            raise ValueError("Architecture record schema is incompatible")
        key=_record_key(item)
        with _WRITE_LOCK:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            fd,temp_name=tempfile.mkstemp(prefix=".memory-",suffix=".jsonl",dir=self.path.parent)
            found=False
            try:
                with os.fdopen(fd,"w",encoding="utf-8",newline="\n") as output:
                    if self.path.is_file():
                        with self.path.open("r",encoding="utf-8") as source:
                            for line in source:
                                old=json.loads(line)
                                if _record_key(old)==key:
                                    old_eval={(ev.get("experiment_id"),ev.get("seed"),ev.get("status"),
                                        _hash(ev.get("metrics_actual") or {})) for ev in old.get("evaluations",[])}
                                    for evaluation in item.get("evaluations",[]):
                                        signature=(evaluation.get("experiment_id"),evaluation.get("seed"),
                                            evaluation.get("status"),_hash(evaluation.get("metrics_actual") or {}))
                                        if signature not in old_eval:
                                            old.setdefault("evaluations",[]).append(evaluation); old_eval.add(signature)
                                    old["children_architecture_ids"]=sorted(set(old.get("children_architecture_ids",[])))
                                    old["evaluation_status"]=("completed" if any(e.get("status")=="completed"
                                        for e in old.get("evaluations",[])) else item.get("evaluation_status"))
                                    output.write(json.dumps(old,default=str,separators=(",",":"))+"\n")
                                    found=True
                                else:
                                    output.write(line if line.endswith("\n") else line+"\n")
                    if not found:
                        output.write(json.dumps(item,default=str,separators=(",",":"))+"\n")
                Path(temp_name).replace(self.path)
            except Exception:
                Path(temp_name).unlink(missing_ok=True)
                raise
        # Attach reverse child links without changing the architecture identity.
        for parent_id in item.get("search_lineage",{}).get("parent_architecture_ids",[]):
            self._add_child(parent_id,item["architecture_id"])
        return key

    def _add_child(self,parent_id,child_id):
        with _WRITE_LOCK:
            records=list(self.iter_records())
            changed=False
            for record in records:
                if record.get("architecture_id")==parent_id:
                    children=set(record.get("children_architecture_ids",[])); children.add(child_id)
                    record["children_architecture_ids"]=sorted(children); changed=True
            if changed: self._write_all(records)

    def _write_all(self,records):
        fd,temp_name=tempfile.mkstemp(prefix=".memory-",suffix=".jsonl",dir=self.path.parent)
        try:
            with os.fdopen(fd,"w",encoding="utf-8",newline="\n") as output:
                for record in records: output.write(json.dumps(record,default=str,separators=(",",":"))+"\n")
            Path(temp_name).replace(self.path)
        except Exception:
            Path(temp_name).unlink(missing_ok=True); raise

    def add_experiment(self,experiment):
        inserted=0; skipped=[]
        for candidate in experiment.get("evaluations",[]):
            try: self.upsert(build_architecture_record(experiment,candidate)); inserted+=1
            except ValueError as exc: skipped.append({"architecture_id":candidate.get("architecture_id"),"reason":str(exc)})
        return {"records_seen":len(experiment.get("evaluations",[])),"upserts":inserted,"skipped":skipped}

    def import_paths(self,paths):
        report={"files_seen":0,"experiments_imported":0,"candidate_upserts":0,"errors":[]}
        # Import benchmark corpora in one atomic rewrite; repeated per-record rewrites are quadratic.
        records=list(self.iter_records()); by_key={_record_key(record):record for record in records}
        for raw_path in paths:
            path=Path(raw_path); report["files_seen"]+=1
            try:
                experiment=json.loads(path.read_text(encoding="utf-8"))
                imported=0
                for candidate in experiment.get("evaluations",[]):
                    try:item=build_architecture_record(experiment,candidate)
                    except ValueError as exc:
                        report["errors"].append({"path":str(path),"architecture_id":candidate.get("architecture_id"),"error":str(exc)})
                        continue
                    key=_record_key(item);old=by_key.get(key)
                    if old is None:by_key[key]=item
                    else:
                        signatures={(ev.get("experiment_id"),ev.get("seed"),ev.get("status"),_hash(ev.get("metrics_actual") or {}))
                            for ev in old.get("evaluations",[])}
                        for evaluation in item.get("evaluations",[]):
                            signature=(evaluation.get("experiment_id"),evaluation.get("seed"),evaluation.get("status"),_hash(evaluation.get("metrics_actual") or {}))
                            if signature not in signatures:old.setdefault("evaluations",[]).append(evaluation);signatures.add(signature)
                        old["evaluation_status"]="completed" if any(ev.get("status")=="completed" for ev in old["evaluations"]) else item.get("evaluation_status")
                    imported+=1
                report["experiments_imported"]+=1;report["candidate_upserts"]+=imported
            except Exception as exc:
                report["errors"].append({"path":str(path),"error":f"{type(exc).__name__}: {exc}"})
        values=list(by_key.values()); id_index={record.get("architecture_id"):record for record in values}
        for record in values:
            for parent_id in record.get("search_lineage",{}).get("parent_architecture_ids",[]):
                if parent_id in id_index:
                    children=set(id_index[parent_id].get("children_architecture_ids",[]));children.add(record["architecture_id"])
                    id_index[parent_id]["children_architecture_ids"]=sorted(children)
        if report["candidate_upserts"]:self._write_all(values)
        return report

    def retrieve(self,query=None,*,limit=20,filters=None):
        query=dict(query or {}); filters=dict(filters or {})
        if limit<1: raise ValueError("limit must be positive")
        matches=[]
        for record in self.iter_records():
            if not _passes_filters(record,filters): continue
            score,components=_similarity_score(record,query)
            ranking=_performance_score(record,query,filters)
            matches.append((score+ranking,score,record,components))
        matches.sort(key=lambda item:(item[0],item[1],item[2].get("created_at","")),reverse=True)
        return [{"rank":index+1,"score":round(total,6),"similarity_score":round(sim,6),
                 "ranking_components":components,"record":record}
                for index,(total,sim,record,components) in enumerate(matches[:limit])]

    def get(self,architecture_id):
        for record in self.iter_records():
            if record.get("architecture_id")==architecture_id:return record
        raise KeyError(f"Architecture {architecture_id!r} not found")

    def assign_clusters(self,assignments,*,report_id=None,cluster_count=None):
        mapping={item["architecture_id"]:item["cluster_id"] for item in assignments}
        records=list(self.iter_records());updated=0
        for record in records:
            identifier=record.get("architecture_id")
            if identifier in mapping:
                record["clustering"]={"cluster_id":int(mapping[identifier]),"report_id":report_id,
                    "cluster_count":cluster_count,"source":"phase4_architecture_clustering"}
                updated+=1
        if updated:self._write_all(records)
        return {"records_updated":updated,"architecture_count":len(mapping),"report_id":report_id}

    def lineage(self,architecture_id):
        root=self.get(architecture_id)
        nodes={}; queue=[architecture_id]
        while queue:
            current=queue.pop(0)
            if current in nodes:continue
            try: record=self.get(current)
            except KeyError: continue
            nodes[current]={"architecture_id":current,"parents":record.get("search_lineage",{}).get("parent_architecture_ids",[]),
                            "children":record.get("children_architecture_ids",[]),
                            "operators":record.get("search_lineage",{}).get("operators",[]),
                            "experiment_id":record.get("search_lineage",{}).get("source_experiment_id")}
            queue.extend(nodes[current]["parents"]+nodes[current]["children"])
        return {"root":architecture_id,"nodes":nodes}


def _passes_filters(record,filters):
    task=record.get("task",{}); metrics=[ev.get("metrics_actual",{}) for ev in record.get("evaluations",[])]
    excluded=filters.get("exclude_dataset")
    if excluded is not None and task.get("name")==excluded:return False
    cluster=record.get("clustering",{}).get("cluster_id")
    requested_cluster=filters.get("cluster_id",filters.get("cluster_ids"))
    if requested_cluster is not None and cluster not in (requested_cluster if isinstance(requested_cluster,(list,tuple,set)) else [requested_cluster]):return False
    def values(name):return [m.get(name) for m in metrics if isinstance(m.get(name),(int,float))]
    exact={"dataset":"name","task_type":"task_type","search_algorithm":None,"experiment_id":None}
    for filter_name,field in exact.items():
        if filter_name not in filters:continue
        actual=(task.get(field) if field else record.get("search_lineage",{}).get(
            "search_algorithm" if filter_name=="search_algorithm" else "source_experiment_id"))
        expected=filters[filter_name]
        if isinstance(expected,(list,tuple,set)):
            if actual not in expected:return False
        elif actual!=expected:return False
    bounds={"min_validation_accuracy":("validation_accuracy","min"),
        "max_validation_loss":("validation_loss","max"),"max_parameter_count":("parameter_count","max"),
        "max_model_size_bytes":("model_size_bytes","max"),"max_latency_seconds":("latency_median_seconds","max"),
        "max_peak_memory_bytes":("peak_cuda_memory_allocated_bytes","max"),
        "min_robustness_accuracy":("robustness_accuracy","min")}
    for filter_name,(metric,direction) in bounds.items():
        if filter_name not in filters:continue
        observed=values(metric)
        if not observed:return False
        best=max(observed) if direction=="min" else min(observed)
        if (best<filters[filter_name] if direction=="min" else best>filters[filter_name]):return False
    return True


def _similarity_score(record,query):
    task=record.get("task",{}); space=record.get("search_space",{}); q_task=query.get("task",query.get("dataset",{})) or {}
    q_space=query.get("search_space",query.get("architecture",{})) or {}
    components={}
    components["task_type"]=1.0 if task.get("task_type", "image_classification")==q_task.get("task_type","image_classification") else 0.0
    shape=task.get("input_shape"); qshape=q_task.get("input_shape")
    components["input_shape"]=1.0 if shape is not None and shape==qshape else (0.5 if shape is None or qshape is None else 0.0)
    classes=task.get("num_classes"); qclasses=q_task.get("num_classes")
    components["class_count"]=1.0 if classes is not None and classes==qclasses else (0.5 if classes is None or qclasses is None else 0.0)
    dataset_name=task.get("name","").lower(); query_name=q_task.get("name","").lower()
    components["dataset_family"]=1.0 if dataset_name and dataset_name==query_name else .5 if dataset_name and query_name else .25
    old_layers=set((record.get("search_space_features") or {}).get("layer_type_signature","").split(","))
    new_layers=set(q_space.get("layer_types",[]))
    components["layer_types"]=(len(old_layers&new_layers)/len(old_layers|new_layers)
        if old_layers and new_layers else .5)
    score=sum(components.values())/len(components)
    return score,components


def _performance_score(record,query,filters):
    latest=next((ev.get("metrics_actual",{}) for ev in reversed(record.get("evaluations",[]))
                 if ev.get("status")=="completed"),{})
    score=0.0
    metric=query.get("rank_by","validation_accuracy")
    value=latest.get(metric)
    if isinstance(value,(int,float)) and math.isfinite(float(value)):
        score+=max(-1.0,min(1.0,float(value)))*.15
    # Reward reliability without allowing record count to dominate task similarity.
    successful=sum(ev.get("status")=="completed" for ev in record.get("evaluations",[]))
    total=max(1,len(record.get("evaluations",[])))
    score+=.05*(successful/total)
    constraints=query.get("resource_constraints",{})
    for metric_name,limit in constraints.items():
        observed=latest.get(metric_name)
        if not isinstance(observed,(int,float)) or observed>limit:return -1.0
        score+=.05
    return score


class ArchitectureZoo:
    """Exploration/export view over Architecture Memory; it owns no duplicate store."""
    def __init__(self,memory:ArchitectureMemory):self.memory=memory

    def filter(self,filters=None,*,limit=100):
        return [item["record"] for item in self.memory.retrieve({},filters=filters,limit=limit)]

    def compare(self,architecture_ids):
        return [{"architecture_id":record["architecture_id"],"dataset":record.get("task",{}).get("name"),
            "algorithm":record.get("search_lineage",{}).get("search_algorithm"),
            "evaluations":[{"status":ev.get("status"),"actual":ev.get("metrics_actual"),
                            "test_metrics_final_only":ev.get("test_metrics_final_only")}
                           for ev in record.get("evaluations",[])]}
            for record in (self.memory.get(identifier) for identifier in architecture_ids)]

    def reconstruct(self,architecture_id,*,build_model=False):
        """Recreate the validated genome, or its untrained PyTorch model."""
        genome=Genome.from_dict(self.memory.get(architecture_id)["genome"])
        from .genome import validate_genome
        validate_genome(genome)
        if not build_model:return genome
        from .builder import build_model as construct_model
        return construct_model(genome)

    def export(self,architecture_id,path,*,checkpoint=False):
        record=self.memory.get(architecture_id); target=Path(path)
        target.parent.mkdir(parents=True,exist_ok=True)
        payload={"schema_version":MEMORY_SCHEMA_VERSION,"architecture_id":architecture_id,
            "genome":record["genome"],"architecture_configuration":record.get("architecture_configuration"),
            "training_configuration":record.get("training_configuration"),
            "search_lineage":record.get("search_lineage"),"evaluation_history":record.get("evaluations",[])}
        target.write_text(json.dumps(payload,indent=2,default=str),encoding="utf-8")
        checkpoint_paths=[ev.get("checkpoint_path") for ev in record.get("evaluations",[])
                          if ev.get("checkpoint_path") and Path(ev["checkpoint_path"]).is_file()]
        copied=None
        if checkpoint and checkpoint_paths:
            import shutil
            copied=target.with_suffix(".pt"); shutil.copy2(checkpoint_paths[-1],copied)
        return {"architecture_path":str(target),"checkpoint_path":str(copied) if copied else None,
                "checkpoint_available":bool(checkpoint_paths)}
