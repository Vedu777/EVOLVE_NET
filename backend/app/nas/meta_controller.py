"""Leakage-aware learned strategy classifier and initial-selection interface."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from .phase3_features import FEATURE_SCHEMA_VERSION
from .meta_search import split_train_validation_test_by_problem


CONTROLLER_VERSION = "1.0"
UNSUPPORTED_MULTI_OBJECTIVE = {"nsga2"}


def _flatten(features):
    """Flatten only stable scalar fields; omit IDs, genomes, candidate metrics, and time."""
    flattened={}
    def visit(prefix,value):
        if isinstance(value,dict):
            for key,child in value.items(): visit(f"{prefix}.{key}" if prefix else key,child)
        elif isinstance(value,(list,tuple)):
            if all(isinstance(item,(str,int,float,bool)) for item in value):
                flattened[prefix]=",".join(map(str,value))
        elif value is None or isinstance(value,(str,int,float,bool,np.number)):
            leaf=prefix.rsplit(".",1)[-1].lower()
            if (leaf.endswith("_id") or leaf=="id" or
                any(token in leaf for token in ("genome","metrics","timestamp","experiment"))):
                return
            flattened[prefix]=None if value is None else value.item() if isinstance(value,np.number) else value
    visit("",features)
    for key in ("schema_version","objective_types","objective_directions"):
        flattened.pop(key,None)
    return flattened


def _model_row(features):
    """Return stable scalar features for DictVectorizer; missing fields stay absent."""
    return {key: value for key, value in _flatten(features).items() if value is not None}


def _pipeline(estimator):
    # DictVectorizer one-hot encodes strings and preserves numeric values, avoiding
    # a runtime pandas dependency while naturally accepting sparse dynamic fields.
    return Pipeline([("features", DictVectorizer(sparse=False)),
                     ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                     ("scale", StandardScaler()), ("model", estimator)])


def train_controller(dataset, *, output_dir="models/meta_search", seed=0, test_fraction=.2):
    """Compare required sklearn models with a held-out problem group; fail on tiny data."""
    train_rows, validation_rows, test_rows = split_train_validation_test_by_problem(
        dataset, test_fraction=test_fraction, validation_fraction=.2, seed=seed)
    train = [row for row in train_rows if len(row["target_strategies"]) == 1]
    validation = [row for row in validation_rows if len(row["target_strategies"]) == 1 and
                  row.get("decision_stage","initial")=="initial"]
    validation_dynamic=[row for row in validation_rows if len(row["target_strategies"])==1 and
                        row.get("decision_stage")=="dynamic_switching"]
    test = [row for row in test_rows if len(row["target_strategies"]) == 1 and
            row.get("decision_stage","initial")=="initial"]
    test_dynamic=[row for row in test_rows if len(row["target_strategies"])==1 and
                  row.get("decision_stage")=="dynamic_switching"]
    if len({row["target_strategies"][0] for row in train}) < 2:
        raise ValueError("Controller training requires at least two strategy classes in training problems")
    if not validation: raise ValueError("Leakage-safe controller validation has no single-label initial-selection examples")
    if not test: raise ValueError("Leakage-safe controller test has no single-label initial-selection examples")
    x_train = [_model_row(row["features"]) for row in train]
    x_validation = [_model_row(row["features"]) for row in validation]
    x_test = [_model_row(row["features"]) for row in test]
    x_validation_dynamic=[_model_row(row["features"]) for row in validation_dynamic]
    x_test_dynamic=[_model_row(row["features"]) for row in test_dynamic]
    y_train = [row["target_strategies"][0] for row in train]
    y_validation = [row["target_strategies"][0] for row in validation]
    y_test = [row["target_strategies"][0] for row in test]
    y_validation_dynamic=[row["target_strategies"][0] for row in validation_dynamic]
    y_test_dynamic=[row["target_strategies"][0] for row in test_dynamic]
    candidates = {
        "decision_tree": DecisionTreeClassifier(random_state=seed, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=seed, class_weight="balanced"),
        "knn": KNeighborsClassifier(n_neighbors=max(1, min(5, len(train)))),
        "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
    }
    results = {}
    for name, estimator in candidates.items():
        model = _pipeline(estimator)
        try:
            model.fit(x_train, y_train)
            prediction = model.predict(x_validation)
            validation_accuracy=float(accuracy_score(y_validation,prediction))
            validation_macro_f1=float(f1_score(y_validation,prediction,average="macro",zero_division=0))
            dynamic_prediction=model.predict(x_validation_dynamic) if validation_dynamic else []
            dynamic_macro_f1=(float(f1_score(y_validation_dynamic,dynamic_prediction,average="macro",zero_division=0))
                              if validation_dynamic else None)
            selection_score=(validation_macro_f1+dynamic_macro_f1)/2 if dynamic_macro_f1 is not None else validation_macro_f1
            results[name] = {"model": model, "validation_accuracy":validation_accuracy,
                "validation_macro_f1":validation_macro_f1,
                "validation_dynamic_macro_f1":dynamic_macro_f1,
                "validation_selection_score":selection_score}
        except Exception as exc:
            results[name] = {"error": f"{type(exc).__name__}: {exc}"}
    valid = {key: value for key, value in results.items() if "model" in value}
    if not valid: raise RuntimeError("No candidate model could be trained")
    selected_name = max(valid, key=lambda name: (valid[name]["validation_selection_score"],
                                                   valid[name]["validation_accuracy"]))
    selected_model=valid[selected_name]["model"]
    test_prediction=selected_model.predict(x_test)
    valid[selected_name]["test_accuracy"]=float(accuracy_score(y_test,test_prediction))
    valid[selected_name]["test_macro_f1"]=float(f1_score(y_test,test_prediction,average="macro",zero_division=0))
    labels=sorted(set(y_train)|set(y_validation)|set(y_test))
    precision,recall,per_class_f1,support=precision_recall_fscore_support(
        y_test,test_prediction,labels=labels,zero_division=0)
    dynamic_prediction=selected_model.predict(x_test_dynamic) if test_dynamic else []
    selected_outcomes=[row.get("strategy_outcomes",{}) for row in test]
    def mean_regret(strategy, rows=test):
        regrets=[]
        for row in rows:
            outcomes=row.get("strategy_outcomes",{})
            if strategy not in outcomes or not outcomes: continue
            regrets.append(max(float(value) for value in outcomes.values())-float(outcomes[strategy]))
        return float(np.mean(regrets)) if regrets else None
    baseline_strategy="random_search"
    if baseline_strategy not in valid[selected_name]["model"].classes_:
        baseline_strategy=sorted(set(y_train))[0]
    baseline_predictions=[baseline_strategy]*len(test)
    selected_test_predictions=[str(value) for value in test_prediction]
    fixed_baselines={}
    for strategy in sorted(set().union(*(set(outcomes) for outcomes in selected_outcomes))):
        fixed_baselines[strategy]={"mean_regret":mean_regret(strategy),
            "available_problem_count":sum(strategy in outcomes for outcomes in selected_outcomes)}
    valid[selected_name]["test_report"]={
        "labels":labels,
        "per_strategy":{label:{"precision":float(precision[index]),"recall":float(recall[index]),
            "f1":float(per_class_f1[index]),"support":int(support[index])}
            for index,label in enumerate(labels)},
        "confusion_matrix":confusion_matrix(y_test,test_prediction,labels=labels).tolist(),
        "baseline_selector":"fixed_random_search" if baseline_strategy=="random_search" else "fallback_fixed_strategy",
        "baseline_strategy":baseline_strategy,
        "baseline_accuracy":float(accuracy_score(y_test,baseline_predictions)),
        "baseline_macro_f1":float(f1_score(y_test,baseline_predictions,average="macro",zero_division=0)),
        "baseline_mean_regret":mean_regret(baseline_strategy),
        "learned_mean_regret":float(np.mean([
            max(float(value) for value in outcomes.values())-float(outcomes[prediction])
            for outcomes,prediction in zip(selected_outcomes,selected_test_predictions)
            if prediction in outcomes and outcomes])),
        "dynamic_switching_evaluation":{"context_count":len(test_dynamic),
            "accuracy":float(accuracy_score(y_test_dynamic,dynamic_prediction)) if test_dynamic else None,
            "macro_f1":float(f1_score(y_test_dynamic,dynamic_prediction,average="macro",zero_division=0)) if test_dynamic else None,
            "learned_mean_regret":float(np.mean([
                max(float(value) for value in row.get("strategy_outcomes",{}).values())-
                float(row.get("strategy_outcomes",{})[prediction])
                for row,prediction in zip(test_dynamic,dynamic_prediction)
                if prediction in row.get("strategy_outcomes",{}) and row.get("strategy_outcomes")]))
                if test_dynamic else None,
            "interpretation":"Prediction quality at logged decision checkpoints; this is not a counterfactual execution test."},
        "fixed_strategy_baselines":fixed_baselines,
        "interpretation":"Metrics are descriptive only; the held-out problem count is small and ties are excluded from classification metrics."}
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    model_path = root / "controller.joblib"
    # joblib/pickle loading executes code. Only load artifacts produced by trusted training.
    joblib.dump(selected_model, model_path)
    metadata = {"controller_version": CONTROLLER_VERSION, "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "selected_model": selected_name, "training_dataset_version": dataset.get("dataset_version"),
                "training_dataset_sha256":hashlib.sha256(json.dumps(dataset,sort_keys=True,default=str).encode()).hexdigest(),
                "training_problem_groups": sorted({r["problem_group"] for r in train}),
                "validation_problem_groups": sorted({r["problem_group"] for r in validation}),
                "heldout_problem_groups": sorted({r["problem_group"] for r in test}),
                "partition_seed": seed, "partition_protocol": "problem-group holdout",
                "metrics": {name: {key: value for key, value in item.items() if key != "model"}
                            for name, item in results.items()},
                "trained_at": datetime.now(timezone.utc).isoformat()}
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


class MetaSearchController:
    def __init__(self, model, metadata):
        self.model, self.metadata = model, metadata

    @classmethod
    def load(cls, model_path, metadata_path=None):
        model_path = Path(model_path)
        metadata_path = Path(metadata_path) if metadata_path else model_path.with_name("metadata.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
            raise ValueError("Controller feature schema is incompatible")
        # Only load trusted locally trained artifacts; never load joblib from untrusted sources.
        return cls(joblib.load(model_path), metadata)

    def recommend(self, features, *, available_strategies, search_state=None):
        if features.get("schema_version") != FEATURE_SCHEMA_VERSION:
            raise ValueError("Search-space feature schema is incompatible")
        available = set(available_strategies)
        if features.get("is_multi_objective"):
            allowed = available
        else:
            allowed = available - UNSUPPORTED_MULTI_OBJECTIVE
        if not allowed: raise ValueError("No compatible strategy is available")
        model_features=dict(features)
        if search_state is not None:
            state=search_state.to_dict() if hasattr(search_state,"to_dict") else dict(search_state)
            model_features["live_search_state"]=state
            model_features["current_strategy"]=state.get("algorithm")
        row = [_model_row(model_features)]
        prediction = self.model.predict(row)[0]
        if prediction not in allowed:
            prediction = sorted(allowed)[0]
            fallback = "predicted_strategy_unavailable_or_incompatible"
        else:
            fallback = None
        probabilities = {}
        if hasattr(self.model, "predict_proba"):
            probabilities = {str(label): float(score) for label, score in
                             zip(self.model.classes_, self.model.predict_proba(row)[0])}
        confidence = probabilities.get(prediction)
        if confidence is None and hasattr(self.model, "decision_function"):
            scores = np.ravel(self.model.decision_function(row))
            confidence = float(1 / (1 + np.exp(-np.max(scores)))) if len(scores) else None
        return {"selected_strategy": str(prediction), "prediction_scores": probabilities,
                "confidence": confidence, "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "controller_version": self.metadata["controller_version"],
                "decision_context": {"search_space_features": features,
                                     "search_state_features": search_state,
                                     "available_strategies": sorted(available),
                                     "fallback": fallback,
                                     "confidence_is_not_a_guarantee": True}}


def baseline_recommendation(features, available_strategies):
    """Explicitly non-learned baseline; kept separate from the trained controller."""
    available = sorted(set(available_strategies))
    if not available: raise ValueError("No strategy available")
    selected = "nsga2" if features.get("is_multi_objective") and "nsga2" in available else "random_search"
    if selected not in available: selected = available[0]
    return {"selected_strategy": selected, "selector": "manual_baseline",
            "reason": "multi-objective_compatibility" if selected == "nsga2" else "fixed_random_search_baseline"}
