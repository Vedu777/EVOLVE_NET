"""Reproducible structural/performance clustering and SVG family summaries."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .phase4_surrogate import SURROGATE_SCHEMA_VERSION, surrogate_features


CLUSTER_SCHEMA_VERSION="phase4-architecture-clusters-1.0"


def architecture_feature_vectors(records,*,include_performance=False):
    output=[]
    for record in records:
        metrics=next((ev.get("metrics_actual",{}) for ev in reversed(record.get("evaluations",[]))
                      if ev.get("status")=="completed"),{})
        context={"dataset":record.get("dataset_features",{}),"search_space":record.get("search_space",{})}
        vector=surrogate_features(record["genome"],context,metrics)
        vector.pop("architecture_family_signature",None)
        vector.pop("feature_schema_version",None)
        vector={key:value for key,value in vector.items() if value is not None and
                not key.endswith("_id") and "signature" not in key.lower()}
        if not include_performance:
            vector={key:value for key,value in vector.items() if not key.startswith("measured_")}
        output.append({"architecture_id":record.get("architecture_id"),
            "experiment_id":record.get("search_lineage",{}).get("source_experiment_id"),
            "feature_schema_version":SURROGATE_SCHEMA_VERSION,
            "architecture_family_signature":surrogate_features(record["genome"],context,metrics)["architecture_family_signature"],
            "features":vector,"actual_metrics":metrics})
    return output


def _numeric_matrix(vectors):
    from sklearn.feature_extraction import DictVectorizer
    frame=[item["features"] for item in vectors]
    vectorizer=DictVectorizer(sparse=False)
    matrix=vectorizer.fit_transform(frame)
    scaler=StandardScaler()
    return scaler.fit_transform(matrix),vectorizer,scaler


def cluster_architectures(records,*,output_dir="experiments/phase4/clusters",seed=0,
                          include_performance=False,max_clusters=10):
    vectors=architecture_feature_vectors(records,include_performance=include_performance)
    # One representative per unique architecture prevents repeated seeds inflating density.
    unique={item["architecture_id"]:item for item in vectors if item.get("architecture_id")}
    vectors=list(unique.values())
    if len(vectors)<3:raise ValueError("At least three distinct evaluated architectures are needed for clustering")
    matrix,vectorizer,scaler=_numeric_matrix(vectors)
    upper=min(int(max_clusters),len(vectors)-1)
    candidates=[]
    for count in range(2,upper+1):
        model=KMeans(n_clusters=count,random_state=seed,n_init=20)
        labels=model.fit_predict(matrix)
        score=float(silhouette_score(matrix,labels)) if len(set(labels))>1 else -1.0
        candidates.append({"cluster_count":count,"silhouette_score":score,
            "inertia":float(model.inertia_),"labels":labels.tolist(),"model":model})
    selected=max(candidates,key=lambda item:(item["silhouette_score"],-item["cluster_count"]))
    labels=selected["labels"]
    metrics_names=("validation_accuracy","validation_loss","parameter_count","model_size_bytes",
                   "latency_median_seconds","flops","robustness_accuracy")
    summaries=[]
    for cluster_id in sorted(set(labels)):
        indexes=[index for index,label in enumerate(labels) if label==cluster_id]
        summary={"cluster_id":cluster_id,"architecture_count":len(indexes),
            "mean_depth_layers":float(np.mean([vectors[index]["features"].get("architecture_depth_layers",0) for index in indexes])),
            "architecture_ids":[vectors[index]["architecture_id"] for index in indexes]}
        for metric in metrics_names:
            values=[vectors[index]["actual_metrics"].get(metric) for index in indexes
                    if isinstance(vectors[index]["actual_metrics"].get(metric),(int,float))]
            summary[f"mean_{metric}"]=float(np.mean(values)) if values else None
            summary[f"best_{metric}"]=(max(values) if metric in ("validation_accuracy","robustness_accuracy") else min(values)) if values else None
        summaries.append(summary)
    coordinates=PCA(n_components=2,random_state=seed).fit_transform(matrix)
    assignments=[{"architecture_id":item["architecture_id"],"cluster_id":labels[index],
        "x_projection":float(coordinates[index,0]),"y_projection":float(coordinates[index,1]),
        "projection_method":"PCA on standardized architecture feature vectors",
        "architecture_family_signature":item["architecture_family_signature"]}
        for index,item in enumerate(vectors)]
    report={"schema_version":CLUSTER_SCHEMA_VERSION,"feature_schema_version":SURROGATE_SCHEMA_VERSION,
        "random_seed":seed,"include_performance_features":include_performance,
        "architecture_count":len(vectors),"candidate_cluster_counts":[
            {key:value for key,value in item.items() if key not in ("labels","model")} for item in candidates],
        "selected_cluster_count":selected["cluster_count"],
        "selected_silhouette_score":selected["silhouette_score"],
        "cluster_summaries":summaries,"assignments":assignments,
        "interpretation":"Clusters describe feature-space neighborhoods; PCA points are 2-D projections, not original architecture dimensions.",
        "warning":"A high silhouette score does not by itself establish semantically meaningful architecture families."}
    root=Path(output_dir);root.mkdir(parents=True,exist_ok=True)
    (root/"cluster_report.json").write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    (root/"assignments.json").write_text(json.dumps(assignments,indent=2),encoding="utf-8")
    report["visualization_path"]=write_cluster_svg(assignments,root/"architecture_clusters.svg")
    return report


def write_cluster_svg(assignments,path):
    target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
    if not assignments:target.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>',encoding="utf-8");return str(target)
    xs=[item["x_projection"] for item in assignments];ys=[item["y_projection"] for item in assignments]
    def scale(values,v):
        span=max(values)-min(values)
        return 40+((v-min(values))/span*520 if span else 260)
    palette=("#2463a6","#db6b30","#34936a","#9a4d99","#c19b28","#477c81","#bc4d5a","#6c6cae","#608d39","#9b7148")
    points=[]
    for item in assignments:
        x=scale(xs,item["x_projection"]);y=600-scale(ys,item["y_projection"])
        color=palette[int(item["cluster_id"])%len(palette)]
        points.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}" data-architecture="{item["architecture_id"]}"/>')
    svg='<svg xmlns="http://www.w3.org/2000/svg" width="620" height="650" viewBox="0 0 620 650"><rect width="100%" height="100%" fill="white"/><text x="310" y="25" text-anchor="middle">Architecture clusters (PCA projection)</text><line x1="40" y1="600" x2="580" y2="600" stroke="black"/><line x1="40" y1="50" x2="40" y2="600" stroke="black"/>'+"".join(points)+'<text x="310" y="635" text-anchor="middle">PC 1</text><text x="15" y="325" transform="rotate(-90 15 325)" text-anchor="middle">PC 2</text></svg>'
    target.write_text(svg,encoding="utf-8");return str(target)


def choose_cluster_diverse(candidates,cluster_by_architecture,limit):
    chosen=[];covered=set()
    ordered=sorted(candidates,key=lambda row:row.get("ranking_score",row.get("score",0)),reverse=True)
    for item in ordered:
        cluster=cluster_by_architecture.get(item.get("architecture_id"))
        if cluster is not None and cluster not in covered:
            chosen.append(item);covered.add(cluster)
            if len(chosen)>=limit:return chosen
    for item in ordered:
        if item not in chosen:
            chosen.append(item)
            if len(chosen)>=limit:break
    return chosen
