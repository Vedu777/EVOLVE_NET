"""Generate executable hard search conditions and record their real outcomes."""
from __future__ import annotations

from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

from .generator import RandomGenerator
from .objectives import resolve_objectives
from .runner import run_experiment


ADVERSARY_SCHEMA_VERSION="phase4-adversary-1.0"


def validate_adversarial_scenario(scenario):
    reasons=[]
    dataset=scenario.get("dataset",{});space=scenario.get("search_space",{})
    if int(scenario.get("evaluation_budget",0))<1:reasons.append("evaluation_budget_must_be_positive")
    try:resolve_objectives(scenario.get("objectives",[]))
    except Exception as exc:reasons.append(f"invalid_objectives:{exc}")
    if not Path(dataset.get("path","" )).is_dir():reasons.append("dataset_path_missing")
    if not dataset.get("class_names"):reasons.append("class_names_missing")
    if any(not isinstance(value,(int,float)) or value<=0 for value in (scenario.get("constraints") or {}).values()):
        reasons.append("resource_constraints_must_be_positive_numbers")
    try:
        generator=RandomGenerator(input_shape=tuple(dataset.get("input_shape",[3,32,32])),
            num_classes=int(dataset.get("num_classes",len(dataset.get("class_names",[])))),
            seed=int(scenario.get("seed",0)),min_conv=int(space.get("min_conv",1)),
            max_conv=int(space.get("max_conv",3)),max_channels=int(space.get("max_channels",128)),
            max_width=int(space.get("max_width",256)),max_depth=int(space.get("max_depth",24)),
            channel_options=tuple(space.get("channel_options",(16,32))),
            hidden_width_options=tuple(space.get("hidden_width_options",(32,64))),
            kernel_options=tuple(space.get("kernel_options",(3,))),
            activation_options=tuple(space.get("activation_options",("relu",))),
            dropout_rates=tuple(space.get("dropout_rates",(.2,))))
        generator.generate()
    except Exception as exc:reasons.append(f"search_space_not_executable:{type(exc).__name__}:{exc}")
    return {"valid":not reasons,"reasons":reasons}


def generate_adversarial_scenarios(base_problem,*,seed=0,budget=2):
    if budget<1:raise ValueError("budget must be positive")
    base=json.loads(json.dumps(base_problem,default=str))
    base.pop("_defaults",None)
    base_ds=base["dataset"];base_space=base["search_space"]
    specs=[
      ("large_space","large_search_space","Expanded layer/channel/kernel/depth choices",
       {"max_conv":min(4,int(base_space.get("max_conv",3))+1),"max_depth":max(16,int(base_space.get("max_depth",12))),
        "max_channels":max(128,int(base_space.get("max_channels",64))),
        "channel_options":sorted(set(base_space.get("channel_options",[16,32]))|{64,128}),
        "kernel_options":sorted(set(base_space.get("kernel_options",[3]))|{1,5,7})},
       ["validation_accuracy"],base.get("constraints",{}),budget),
      ("irregular_space","irregular_search_space","Narrow conditional choices and short search horizon",
       {"min_conv":1,"max_conv":1,"max_depth":8,"max_channels":min(32,int(base_space.get("max_channels",32))),
        "channel_options":[min(base_space.get("channel_options",[16]))],"kernel_options":[1],
        "activation_options":["gelu"]},
       ["validation_accuracy"],base.get("constraints",{}),budget),
      ("tight_parameters","tight_resource_constraint","Low parameter ceiling relative to the supplied search range",
       {"max_channels":min(64,int(base_space.get("max_channels",64))),
        "channel_options":[value for value in base_space.get("channel_options",[16,32]) if value<=64] or [16]},
       ["validation_accuracy"],{**base.get("constraints",{}),"parameter_count":250000},budget),
      ("low_budget","limited_evaluation_budget","One actual evaluation must cover a broader search space",
       {},["validation_accuracy"],base.get("constraints",{}),1),
      ("conflicting_objectives","conflicting_objectives","Validation accuracy competes with measured latency",
       {},["validation_accuracy","latency_median_seconds"],base.get("constraints",{}),max(2,budget))]
    scenarios=[]
    for index,(suffix,category,challenge,space_delta,objectives,constraints,eval_budget) in enumerate(specs):
        scenario={**base,"problem_id":f"adversary_{base['problem_id']}_{suffix}",
            "scenario_id":f"adv_{suffix}_{seed}","scenario_category":category,
            "challenge_description":challenge,"seed":int(seed+index*101),
            "evaluation_budget":int(eval_budget),"objectives":objectives,
            "constraints":constraints,"search_space":{**base_space,**space_delta}}
        scenario["algorithms"]=["nsga2"] if len(objectives)>1 else ["genetic_algorithm"]
        if len(objectives)>1:
            scenario["search_space"]["population_size"]=max(2,min(4,eval_budget))
            scenario["search_space"]["generations"]=max(1,eval_budget)
        scenario["validation"]=validate_adversarial_scenario(scenario)
        scenario["scenario_fingerprint"]=hashlib.sha256(json.dumps(scenario,sort_keys=True,default=str).encode()).hexdigest()
        scenarios.append(scenario)
    return {"schema_version":ADVERSARY_SCHEMA_VERSION,"seed":seed,"scenarios":scenarios,
        "invalid_scenarios":[s["scenario_id"] for s in scenarios if not s["validation"]["valid"]]}


def run_adversarial_suite(suite,*,output,training=None,split=None,hardware=None,controller=None):
    root=Path(output);root.mkdir(parents=True,exist_ok=True);results=[]
    for scenario in suite.get("scenarios",[]):
        row={"scenario_id":scenario["scenario_id"],"scenario_category":scenario["scenario_category"],
             "scenario_fingerprint":scenario["scenario_fingerprint"],
             "validation":scenario["validation"],"status":"not_run"}
        if not scenario["validation"]["valid"]:
            row["status"]="rejected_invalid_scenario";results.append(row);continue
        try:
            recommendation=None
            if controller:
                from .phase3_features import extract_search_space_features
                dataset_meta={"name":scenario["dataset"].get("name"),
                    "source":scenario["dataset"]["path"],"input_shape":scenario["dataset"].get("input_shape",[3,32,32]),
                    "num_classes":scenario["dataset"].get("num_classes"),
                    "num_samples":scenario["dataset"].get("samples_per_class",100)*
                                  scenario["dataset"].get("num_classes",1),
                    "task_type":"image_classification"}
                features=extract_search_space_features({"dataset":dataset_meta,
                    "architecture":scenario["search_space"],
                    "search":{"objectives":scenario["objectives"],"constraints":scenario["constraints"]},
                    "hardware":hardware or {}} ,dataset_meta).to_dict()
                recommendation=controller.recommend(features,available_strategies=(
                    "genetic_algorithm","random_search","hill_climbing","simulated_annealing","nsga2"))
            requested_algorithm=scenario["algorithms"][0]
            controller_algorithm=(recommendation or {}).get("selected_strategy")
            actual_algorithm=controller_algorithm or requested_algorithm
            override_reason=None
            if len(scenario["objectives"])>1 and actual_algorithm in (
                    "genetic_algorithm","genetic-algorithm","genetic","hill_climbing","simulated_annealing"):
                actual_algorithm="nsga2"
                override_reason="multi_objective_requires_pareto_capable_strategy"
            options={**(scenario.get("search_space",{})),
                "population_size":scenario.get("search_space",{}).get("population_size",2),
                "generations":scenario.get("search_space",{}).get("generations",scenario["evaluation_budget"])}
            result=run_experiment(dataset_path=scenario["dataset"]["path"],
                dataset_name=scenario["dataset"].get("name"),problem_id=scenario["problem_id"],
                experiment_name=scenario["scenario_id"],output=root/"run_records",
                seed=scenario["seed"],max_samples_per_class=scenario["dataset"].get("samples_per_class"),
                dataset_classes=scenario["dataset"].get("class_names"),
                input_shape=tuple(scenario["dataset"].get("input_shape",[3,32,32])),
                num_classes=scenario["dataset"].get("num_classes",10),
                population_size=options["population_size"],generations=options["generations"],
                evaluation_budget=scenario["evaluation_budget"],epochs=int((training or {}).get("epochs",1)),
                batch_size=int((training or {}).get("batch_size",32)),max_batches=(training or {}).get("max_batches",2),
                device=(hardware or {}).get("device","auto"),
                validation_fraction=float((split or {}).get("validation_fraction",.15)),
                test_fraction=float((split or {}).get("test_fraction",.15)),
                algorithm=actual_algorithm,objectives=scenario["objectives"],
                constraints=scenario["constraints"],algorithm_options={"budget":scenario["evaluation_budget"],
                    **({"population_size":options["population_size"],"generations":options["generations"]}
                       if actual_algorithm=="nsga2" else {})},
                min_conv=int(options.get("min_conv",1)),max_conv=int(options.get("max_conv",3)),
                max_channels=int(options.get("max_channels",128)),max_width=int(options.get("max_width",256)),
                max_depth=int(options.get("max_depth",24)),channel_options=tuple(options.get("channel_options",(16,32,64))),
                layer_types=tuple(options.get("layer_types",("conv","residual","max_pool","avg_pool",
                    "global_avg_pool","batch_norm","flatten","linear","relu","leaky_relu","gelu","dropout","classifier"))),
                kernel_options=tuple(options.get("kernel_options",(3,))),
                activation_options=tuple(options.get("activation_options",("relu","gelu"))))
            failures=[item for item in result.get("evaluations",[]) if item.get("status")!="completed"]
            row.update({"status":result.get("status"),"experiment_id":result.get("experiment_id"),
                "controller_recommendation":recommendation,"scenario_strategy":requested_algorithm,
                "controller_strategy_override_reason":override_reason,
                "actual_strategy":result.get("search_algorithm"),
                "evaluation_count":result.get("evaluation_count"),"best_validation_accuracy":max(
                    [item.get("metrics",{}).get("validation_accuracy",-1) for item in result.get("evaluations",[])
                     if item.get("status")=="completed"],default=None),
                "evaluation_failures":len(failures),"failure_examples":[item.get("error") for item in failures[:3]],
                "termination_reason":result.get("termination_reason"),
                "doctor_diagnostics":result.get("search_doctor_diagnostics",[])})
        except Exception as exc:
            row.update({"status":"failed","error":f"{type(exc).__name__}: {exc}"})
        results.append(row)
        (root/f"{scenario['scenario_id']}.json").write_text(json.dumps(row,indent=2,default=str),encoding="utf-8")
    report={"schema_version":ADVERSARY_SCHEMA_VERSION,"generated_at":datetime.now(timezone.utc).isoformat(),
        "scenario_count":len(suite.get("scenarios",[])),"results":results,
        "limitations":["A small scenario suite tests validity and failure handling, not comprehensive controller generalization."]}
    (root/"adversarial_report.json").write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    return report
