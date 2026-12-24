"""Experiment-trained performance/resource surrogates and cautious candidate ranking."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.base import clone
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .genome import Genome


SURROGATE_SCHEMA_VERSION="phase4-surrogate-features-1.0"
SURROGATE_MODEL_VERSION="1.1"
TARGET_DIRECTIONS={"validation_accuracy":"max","validation_loss":"min",
    "latency_median_seconds":"min","peak_cuda_memory_allocated_bytes":"min",
    "robustness_accuracy":"max"}


def _hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()


def architecture_family_signature(genome):
    parsed=genome if isinstance(genome,Genome) else Genome.from_dict(genome)
    return _hash({"layer_types":[gene.type for gene in parsed.layers],
                  "depth":len(parsed.layers),"connection_types":[gene.type for gene in parsed.layers
                     if gene.type=="residual"]})


def surrogate_features(genome,context=None,metrics=None):
    parsed=genome if isinstance(genome,Genome) else Genome.from_dict(genome)
    context=dict(context or {}); metrics=dict(metrics or {})
    layers=parsed.layers; counts={}
    for gene in layers: counts[gene.type]=counts.get(gene.type,0)+1
    convs=[gene for gene in layers if gene.type in ("conv","residual","depthwise_separable")]
    dense=[gene for gene in layers if gene.type=="linear"]
    kernels=[int(gene.params.get("kernel_size",3)) for gene in convs]
    channels=[int(gene.params.get("out_channels",0)) for gene in convs]
    widths=[int(gene.params.get("out_features",0)) for gene in dense]
    dropouts=[float(gene.params.get("rate",0.0)) for gene in layers if gene.type=="dropout"]
    result={"feature_schema_version":SURROGATE_SCHEMA_VERSION,
        "genome_schema_version":parsed.version,"architecture_depth_layers":len(layers),
        "convolutional_block_count":len(convs),"dense_layer_count":len(dense),
        "residual_block_count":counts.get("residual",0),"pooling_layer_count":sum(counts.get(k,0) for k in ("max_pool","avg_pool","global_avg_pool")),
        "skip_connections_available":counts.get("residual",0)>0,
        "channel_min":min(channels) if channels else 0,"channel_max":max(channels) if channels else 0,
        "channel_mean":statistics.mean(channels) if channels else 0,
        "dense_width_max":max(widths) if widths else 0,"dense_width_mean":statistics.mean(widths) if widths else 0,
        "kernel_min":min(kernels) if kernels else 0,"kernel_max":max(kernels) if kernels else 0,
        "kernel_mean":statistics.mean(kernels) if kernels else 0,
        "dropout_mean":statistics.mean(dropouts) if dropouts else 0,
        "dropout_max":max(dropouts) if dropouts else 0,
        "layer_type_signature":",".join(gene.type for gene in layers),
        "activation_signature":",".join(gene.type for gene in layers if gene.type in ("relu","leaky_relu","gelu")),
        "input_channels":parsed.input_shape[0],"input_height_px":parsed.input_shape[1],
        "input_width_px":parsed.input_shape[2],"num_classes":parsed.num_classes,
        "architecture_family_signature":architecture_family_signature(parsed)}
    for layer_type,count in counts.items():result[f"layer_count.{layer_type}"]=count
    dataset=context.get("dataset",context.get("task",{})) or {}
    search=context.get("search_space",{}) or {}
    search_architecture=search.get("architecture",search) or {}
    search_constraints=search.get("constraints",{}) or {}
    hardware=context.get("hardware",{}) or {}
    result.update({"dataset_name":dataset.get("name"),"task_type":dataset.get("task_type","image_classification"),
        "dataset_size_samples":dataset.get("num_samples"),"dataset_class_count":dataset.get("num_classes",parsed.num_classes),
        "dataset_input_shape":",".join(map(str,dataset.get("input_shape",parsed.input_shape))),
        "architecture_limit_depth":search_architecture.get("max_depth",search_architecture.get("max_genome_layers")),
        "architecture_limit_channels":search_architecture.get("max_channels"),
        "parameter_limit":search_constraints.get("max_parameters",search_constraints.get("parameter_count")),
        "target_hardware":hardware.get("target",hardware.get("device")),
        "hardware_gpu_model":hardware.get("gpu_model"),
        "hardware_cuda_available":hardware.get("cuda_available")})
    # Structural measurements are deterministic inputs when already measured.
    for name in ("parameter_count","model_size_bytes","macs","flops"):
        result[f"measured_{name}"]=metrics.get(name)
    return result


def _actual_rows(memory_records):
    rows=[]
    for record in memory_records:
        genome=record.get("genome")
        if not isinstance(genome,dict):continue
        context={"dataset":record.get("dataset_features",{}),
            "search_space":record.get("search_space",{}),
            "hardware":next((ev.get("metrics_actual",{}).get("hardware",{})
                for ev in record.get("evaluations",[]) if ev.get("metrics_actual")),{})}
        for evaluation in record.get("evaluations",[]):
            if evaluation.get("status")!="completed":continue
            actual=evaluation.get("metrics_actual") or {}
            features=surrogate_features(genome,context,actual)
            for target in TARGET_DIRECTIONS:
                value=actual.get(target)
                if isinstance(value,(int,float)) and math.isfinite(float(value)):
                    rows.append({"features":features,"target":target,"value":float(value),
                        "architecture_id":record.get("architecture_id"),
                        "architecture_family":features["architecture_family_signature"],
                        "task_signature":record.get("task_signature"),
                        "experiment_id":evaluation.get("experiment_id"),
                        "seed":evaluation.get("seed"),"record_key":_hash([record.get("architecture_id"),
                            evaluation.get("experiment_id"),evaluation.get("seed"),target])})
    return rows


def _pipeline(regressor,seed):
    return Pipeline([("vectorize",DictVectorizer(sparse=False)),
        ("impute",SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)),
        ("scale",StandardScaler()),
        ("regressor",clone(regressor))])


def _regression_report(actual,predicted):
    if not actual:return {"sample_count":0,"mae":None,"rmse":None,"r2":None}
    mse=float(mean_squared_error(actual,predicted))
    r2=float(r2_score(actual,predicted)) if len(actual)>1 and np.var(actual)>0 else None
    return {"sample_count":len(actual),"mae":float(mean_absolute_error(actual,predicted)),
        "rmse":float(math.sqrt(mse)),"r2":r2}


def train_surrogate(memory_records,*,output_dir="models/phase4_surrogate",seed=0,
                    test_fraction=.2,validation_fraction=.2,min_samples=12):
    """Train only from actual evaluations; split whole architecture families before fitting."""
    rows=_actual_rows(memory_records)
    if not rows:raise ValueError("No successful actual evaluations contain surrogate targets")
    root=Path(output_dir);root.mkdir(parents=True,exist_ok=True)
    metrics_report={};models={};ensemble={};prediction_rows=[]
    candidates={"random_forest":RandomForestRegressor(n_estimators=160,min_samples_leaf=2,
            random_state=seed,n_jobs=1),
        "extra_trees":ExtraTreesRegressor(n_estimators=160,min_samples_leaf=2,
            random_state=seed,n_jobs=1),
        "gradient_boosting":GradientBoostingRegressor(random_state=seed,n_estimators=100,
            max_depth=2,learning_rate=.05)}
    target_summary={}
    for target in TARGET_DIRECTIONS:
        subset=[row for row in rows if row["target"]==target]
        groups=[f"{row['task_signature']}::{row['architecture_family']}" for row in subset]
        unique_groups=set(groups)
        if len(subset)<min_samples or len(unique_groups)<4:
            target_summary[target]={"status":"insufficient_actual_data","sample_count":len(subset),
                "family_count":len(unique_groups),"minimum_samples":min_samples}
            continue
        indices=np.arange(len(subset));group_array=np.asarray(groups)
        first=GroupShuffleSplit(n_splits=1,test_size=test_fraction,random_state=seed)
        trainval_idx,test_idx=next(first.split(indices,groups=group_array))
        remaining_groups=group_array[trainval_idx]
        valid_fraction=validation_fraction/max(1e-9,(1-test_fraction))
        second=GroupShuffleSplit(n_splits=1,test_size=min(.45,max(.1,valid_fraction)),random_state=seed+1)
        train_rel,valid_rel=next(second.split(trainval_idx,groups=remaining_groups))
        train_idx=trainval_idx[train_rel];valid_idx=trainval_idx[valid_rel]
        train_rows=[subset[i] for i in train_idx]; valid_rows=[subset[i] for i in valid_idx]
        test_rows=[subset[i] for i in test_idx]
        if not valid_rows or not test_rows or len({r["value"] for r in train_rows})<2:
            target_summary[target]={"status":"insufficient_grouped_split","sample_count":len(subset),
                "family_count":len(unique_groups)};continue
        x_train=[row["features"] for row in train_rows];y_train=[row["value"] for row in train_rows]
        x_valid=[row["features"] for row in valid_rows];y_valid=[row["value"] for row in valid_rows]
        x_test=[row["features"] for row in test_rows];y_test=[row["value"] for row in test_rows]
        fitted={};validation_metrics={}
        for name,regressor in candidates.items():
            model=_pipeline(regressor,seed)
            try:
                model.fit(x_train,y_train);prediction=model.predict(x_valid)
                fitted[name]=model;validation_metrics[name]=_regression_report(y_valid,prediction)
            except Exception as exc:
                validation_metrics[name]={"error":f"{type(exc).__name__}: {exc}"}
        if not fitted:
            target_summary[target]={"status":"model_fit_failed","models":validation_metrics};continue
        selected=min(fitted,key=lambda name:validation_metrics[name]["mae"])
        test_prediction=fitted[selected].predict(x_test)
        test_report=_regression_report(y_test,test_prediction)
        heldout_families=sorted({test_rows[i]["architecture_family"] for i in range(len(test_rows))})
        trainval_rows=train_rows+valid_rows
        final_x=[row["features"] for row in trainval_rows];final_y=[row["value"] for row in trainval_rows]
        selected_model=_pipeline(candidates[selected],seed)
        selected_model.fit(final_x,final_y)
        models[target]=selected_model
        fitted_ensemble=[]
        for name,regressor in candidates.items():
            candidate_model=_pipeline(regressor,seed);candidate_model.fit(final_x,final_y)
            fitted_ensemble.append((name,candidate_model))
        ensemble[target]=fitted_ensemble
        for row,prediction in zip(test_rows,test_prediction):
            prediction_rows.append({"target":target,"actual":row["value"],"predicted":float(prediction),
                "absolute_error":abs(float(prediction)-row["value"]),
                "architecture_id":row["architecture_id"],"family":row["architecture_family"]})
        target_summary[target]={"status":"trained","sample_count":len(subset),
            "training_count":len(train_rows),"validation_count":len(valid_rows),
            "heldout_count":len(test_rows),"architecture_family_count":len(unique_groups),
            "heldout_architecture_families":heldout_families,"selected_model":selected,
            "candidate_validation_metrics":validation_metrics,"heldout_metrics":test_report,
            "heldout_error_by_depth":_error_by_region(test_rows,test_prediction,"architecture_depth_layers"),
            "heldout_error_by_channels":_error_by_region(test_rows,test_prediction,"channel_max")}
    if not models:raise ValueError("No surrogate target had enough family-separated actual records")
    used_keys=sorted({row["record_key"] for row in rows})
    metadata={"schema_version":SURROGATE_SCHEMA_VERSION,"model_version":SURROGATE_MODEL_VERSION,
        "trained_at":datetime.now(timezone.utc).isoformat(),"seed":seed,
        "training_target_source":"actual completed experiment evaluations only",
        "training_record_count":len(rows),"unique_actual_record_keys":len(used_keys),
        "memory_evaluation_count":sum(len(record.get("evaluations",[])) for record in memory_records),
        "memory_dataset_sha256":_hash(used_keys),
        "split_protocol":"GroupShuffleSplit by task and exact architecture-family signature before model selection",
        "target_directions":TARGET_DIRECTIONS,"targets":target_summary,
        "limitations":["uncertainty is model disagreement, not calibrated probability",
            "test split holds out architecture families but family granularity is the layer-type sequence"]}
    artifact={"schema_version":SURROGATE_SCHEMA_VERSION,"model_version":SURROGATE_MODEL_VERSION,
        "models":models,"ensemble":ensemble,"metadata":metadata}
    joblib.dump(artifact,root/"surrogate.joblib")
    (root/"metadata.json").write_text(json.dumps(metadata,indent=2,default=str),encoding="utf-8")
    report={**metadata,"training_report_path":str((root/"metadata.json").resolve()),
        "model_path":str((root/"surrogate.joblib").resolve()),"heldout_prediction_rows":prediction_rows}
    return report


def _error_by_region(rows,predictions,feature):
    groups={"low":[],"middle":[],"high":[]}
    values=[row["features"].get(feature,0) for row in rows]
    if not values:return groups
    q1,q2=np.quantile(values,[1/3,2/3])
    for row,prediction,value in zip(rows,predictions,values):
        key="low" if value<=q1 else "middle" if value<=q2 else "high"
        groups[key].append(abs(float(prediction)-row["value"]))
    return {key:{"sample_count":len(errors),"mae":float(np.mean(errors)) if errors else None}
            for key,errors in groups.items()}


class SurrogateModel:
    def __init__(self,artifact):
        if artifact.get("schema_version")!=SURROGATE_SCHEMA_VERSION:
            raise ValueError("Surrogate feature schema is incompatible")
        self.artifact=artifact

    @classmethod
    def load(cls,path):
        # joblib artifacts can execute code; only load trusted local training output.
        return cls(joblib.load(path))

    def predict(self,genome,context=None,metrics=None):
        features=surrogate_features(genome,context,metrics)
        predictions={};uncertainties={}
        for target,model in self.artifact["models"].items():
            vectorizer=model.named_steps["vectorize"]
            vocabulary=set(vectorizer.vocabulary_)
            compatible={}
            for key,value in features.items():
                if value is None:
                    if key in vocabulary:compatible[key]=None
                    continue
                token=f"{key}={value}" if isinstance(value,str) else key
                if token in vocabulary:compatible[key]=value
            value=float(model.predict([compatible])[0])
            predictions[target]=value
            ensemble=[]
            for _,candidate in self.artifact["ensemble"].get(target,[]):
                known=set(candidate.named_steps["vectorize"].vocabulary_)
                candidate_features={key:value for key,value in compatible.items()
                    if ((key in known) if value is None else
                        (f"{key}={value}" if isinstance(value,str) else key) in known)}
                ensemble.append(float(candidate.predict([candidate_features])[0]))
            uncertainties[target]=float(np.std(ensemble,ddof=1)) if len(ensemble)>1 else None
        return {"feature_schema_version":SURROGATE_SCHEMA_VERSION,
            "model_version":self.artifact["model_version"],"predicted_metrics":predictions,
            "uncertainty_model_disagreement":uncertainties,
            "uncertainty_interpretation":"standard deviation across fitted model families; not calibrated confidence"}

    def rank_candidates(self,candidates,*,context=None,objectives=("validation_accuracy",),
                        direct_evaluation_count=None,exploration_fraction=.25,seed=0):
        if not 0<=exploration_fraction<=1:raise ValueError("exploration_fraction must be in [0,1]")
        records=[]
        for index,candidate in enumerate(candidates):
            genome=candidate if isinstance(candidate,(Genome,dict)) else candidate["genome"]
            result=self.predict(genome,context)
            records.append({"index":index,"genome":(genome.to_dict() if isinstance(genome,Genome) else genome),
                "architecture_id":(genome.architecture_id if isinstance(genome,Genome) else Genome.from_dict(genome).architecture_id),
                **result})
        unique_records={}
        for item in records:unique_records.setdefault(item["architecture_id"],item)
        records=list(unique_records.values())
        if not records:return {"selected":[],"ranking":[],"policy":{"reason":"empty_candidate_pool"}}
        target_reports=(self.artifact.get("metadata",{}).get("targets",{}) or {})
        unreliable=[]
        for objective in objectives:
            report=target_reports.get(objective,{})
            heldout=report.get("heldout_metrics") or {}
            score=heldout.get("r2")
            if objective not in self.artifact["models"] or report.get("status") not in (None,"trained") or score is None or score<0:
                unreliable.append(objective)
        if unreliable:
            count=len(records) if direct_evaluation_count is None else max(1,min(len(records),int(direct_evaluation_count)))
            selected=random.Random(seed).sample(records,count)
            for item in records:
                item.update({"objective_rank_score":None,"uncertainty_score":None,"ranking_score":None})
            return {"selected":selected,"ranking":records,
                "policy":{"requested_direct_evaluation_count":direct_evaluation_count,
                    "selected_count":len(selected),"unreliable_targets":unreliable,
                    "heldout_reliability_policy":"directly evaluate a seeded random subset when held-out R2 is negative or unavailable",
                    "selection_method":"seeded_random_direct_evaluation",
                    "predictions_are_not_actual_evaluations":True}}
        directions=[TARGET_DIRECTIONS.get(name) for name in objectives]
        if any(direction is None or name not in self.artifact["models"] for name,direction in zip(objectives,directions)):
            raise ValueError("Requested surrogate objective is unavailable")
        for item in records:item["objective_rank_score"]=0.0
        for objective,direction in zip(objectives,directions):
            values=np.asarray([item["predicted_metrics"][objective] for item in records],dtype=float)
            ranks=np.argsort(np.argsort(values))
            for index,item in enumerate(records):
                quality=(ranks[index]/max(1,len(records)-1))
                if direction=="min":quality=1-quality
                item["objective_rank_score"]+=float(quality)/len(objectives)
        uncertainty_values=[]
        for item in records:
            available=[value for value in item["uncertainty_model_disagreement"].values()
                       if isinstance(value,(int,float)) and math.isfinite(float(value))]
            uncertainty_values.append(float(np.mean(available)) if available else 0.0)
        spread=max(uncertainty_values)-min(uncertainty_values)
        for item,value in zip(records,uncertainty_values):
            item["uncertainty_score"]=(value-min(uncertainty_values))/spread if spread>0 else 0.0
            # Exploration raises priority for uncertain designs but retains exploitation.
            item["ranking_score"]=((1-exploration_fraction)*item["objective_rank_score"]+
                exploration_fraction*item["uncertainty_score"])
        ordered=sorted(records,key=lambda item:(item["ranking_score"],item["architecture_id"]),reverse=True)
        count=len(ordered) if direct_evaluation_count is None else max(1,min(len(ordered),int(direct_evaluation_count)))
        exploration_count=min(count,int(round(count*exploration_fraction)))
        selected=[];seen=set()
        for item in ordered[:max(0,count-exploration_count)]:
            if item["architecture_id"] not in seen:selected.append(item);seen.add(item["architecture_id"])
        uncertain=sorted(records,key=lambda item:(item["uncertainty_score"],item["ranking_score"]),reverse=True)
        for item in uncertain:
            if item["architecture_id"] not in seen and len(selected)<count:
                selected.append(item);seen.add(item["architecture_id"])
        for item in ordered:
            if item["architecture_id"] not in seen and len(selected)<count:
                selected.append(item);seen.add(item["architecture_id"])
        return {"selected":selected,"ranking":ordered,
            "policy":{"requested_direct_evaluation_count":direct_evaluation_count,
                "selected_count":len(selected),"exploration_fraction":exploration_fraction,
                "exploration_selection_count":exploration_count,"random_seed":seed,
                "discarded_as_unselected_prediction_only":len(records)-len(selected),
                "predictions_are_not_actual_evaluations":True}}


def update_surrogate_if_due(memory_records,model_path,*,previous_record_count=None,
                            update_frequency=100,seed=0,output_dir=None):
    if update_frequency<1:raise ValueError("update_frequency must be positive")
    current=sum(len(record.get("evaluations",[])) for record in memory_records)
    if previous_record_count is None:
        metadata_path=Path(model_path).parent/"metadata.json"
        if metadata_path.is_file():
            try:previous_record_count=int(json.loads(metadata_path.read_text(encoding="utf-8")).get("memory_evaluation_count",0))
            except (ValueError,TypeError):previous_record_count=0
        else:previous_record_count=0
    if current-previous_record_count<update_frequency:
        return {"updated":False,"reason":"update_frequency_not_reached",
                "current_record_count":current,"previous_record_count":previous_record_count}
    return {"updated":True,"report":train_surrogate(memory_records,
        output_dir=output_dir or Path(model_path).parent,seed=seed)}


def record_prediction_errors(prediction,actual_metrics):
    errors={}
    for target,value in prediction.get("predicted_metrics",{}).items():
        actual=actual_metrics.get(target)
        if isinstance(actual,(int,float)) and math.isfinite(float(actual)):
            errors[target]={"predicted":value,"actual":float(actual),"absolute_error":abs(value-float(actual)),
                "relative_error":abs(value-float(actual))/max(abs(float(actual)),1e-12),
                "source":"actual_evaluation"}
    return errors
