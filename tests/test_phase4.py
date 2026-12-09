import json

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from backend.app.nas.generator import RandomGenerator
from backend.app.nas.phase4_memory import ArchitectureMemory, ArchitectureZoo, build_architecture_record
from backend.app.nas.phase4_transfer import check_compatibility, prepare_memory_initialization
from backend.app.nas.phase4_robustness import perturb_images, evaluate_robustness_suite
from backend.app.nas.phase4_uncertainty import calibration_metrics, evaluate_calibration, ensemble_disagreement
from backend.app.nas.phase4_clustering import cluster_architectures
from backend.app.nas.phase4_adversary import generate_adversarial_scenarios
from backend.app.nas.phase4_surrogate import (SurrogateModel, SURROGATE_SCHEMA_VERSION,
    SURROGATE_MODEL_VERSION, surrogate_features, _pipeline)
from sklearn.ensemble import RandomForestRegressor


def _genomes(count=5):
    generator=RandomGenerator((1,8,8),2,seed=41,min_conv=1,max_conv=2,max_channels=16,
        max_width=16,max_depth=10,channel_options=(4,8,12),hidden_width_options=(8,12,16),
        kernel_options=(1,3),activation_options=("relu","gelu"))
    values=[];seen=set()
    for _ in range(200):
        genome=generator.generate()
        if genome.architecture_id not in seen:
            seen.add(genome.architecture_id);values.append(genome)
        if len(values)>=count:return values
    raise AssertionError("could not generate distinct test genomes")


def _experiment(genome,accuracy=.5):
    return {"experiment_id":"exp-test","seed":3,"created_at":"test",
        "config":{"dataset":{"name":"fixture","num_classes":2,"input_shape":[1,8,8],
            "num_samples":20,"classes":["a","b"]},"architecture":{"max_depth":10,"max_channels":16},
            "training":{"epochs":1},"search":{"constraints":{}}},
        "dataset":{"name":"fixture","num_classes":2,"input_shape":[1,8,8],"num_samples":20,
            "classes":["a","b"],"task_type":"image_classification"},
        "search_algorithm":"random_search","architecture_lineage":{},
        "evaluations":[{"architecture_id":genome.architecture_id,"genome":genome.to_dict(),
            "status":"completed","metrics":{"validation_accuracy":accuracy,"validation_loss":1-accuracy,
                "parameter_count":100,"robustness_accuracy":accuracy-.1,"latency_median_seconds":.01}}]}


def test_memory_deduplicates_tracks_and_retrieves(tmp_path):
    genome=_genomes(1)[0];memory=ArchitectureMemory(tmp_path/"memory.jsonl")
    alternate_task=_experiment(genome);alternate_task["dataset"]["name"]="another-image-task"
    alternate_task["config"]["dataset"]["name"]="another-image-task"
    assert build_architecture_record(alternate_task,alternate_task["evaluations"][0])["task_signature"]!=\
        build_architecture_record(_experiment(genome),_experiment(genome)["evaluations"][0])["task_signature"]
    first=memory.add_experiment(_experiment(genome,.7));second=memory.add_experiment(_experiment(genome,.8))
    assert first["upserts"]==second["upserts"]==1
    assert len(memory)==1
    record=memory.get(genome.architecture_id)
    assert len(record["evaluations"])==2
    assert memory.retrieve({"dataset":{"name":"fixture"}},limit=1)[0]["record"]["architecture_id"]==genome.architecture_id
    assert memory.retrieve({},filters={"min_validation_accuracy":.65},limit=1)
    assert not memory.retrieve({},filters={"max_parameter_count":50},limit=1)
    memory.assign_clusters([{"architecture_id":genome.architecture_id,"cluster_id":2}],report_id="fixture",cluster_count=3)
    assert memory.retrieve({},filters={"cluster_id":2},limit=1)
    assert ArchitectureZoo(memory).compare([genome.architecture_id])[0]["dataset"]=="fixture"
    zoo=ArchitectureZoo(memory)
    assert zoo.reconstruct(genome.architecture_id).architecture_id==genome.architecture_id
    exported=zoo.export(genome.architecture_id,tmp_path/"export"/"candidate.json")
    payload=json.loads((tmp_path/"export"/"candidate.json").read_text())
    assert type(genome).from_dict(payload["genome"]).architecture_id==genome.architecture_id
    child=_genomes(2)[1];child_experiment=_experiment(child)
    child_experiment["architecture_lineage"]={child.architecture_id:{"parents":[genome.architecture_id],
        "operators":["crossover"],"generation":1}}
    memory.add_experiment(child_experiment)
    assert child.architecture_id in memory.get(genome.architecture_id)["children_architecture_ids"]
    failed=_experiment(_genomes(3)[2]);failed["evaluations"][0].update({"status":"failed","error":"fixture failure","metrics":{}})
    memory.add_experiment(failed)
    assert memory.get(failed["evaluations"][0]["architecture_id"])["evaluation_status"]=="failed"


def test_transfer_checks_task_and_resource_constraints(tmp_path):
    genome=_genomes(1)[0];record=build_architecture_record(_experiment(genome),
        _experiment(genome)["evaluations"][0])
    target={"input_shape":[1,8,8],"num_classes":2,"architecture":{"max_depth":10,"max_channels":16},
        "constraints":{"max_latency_seconds":.02}}
    assert check_compatibility(record,target)["compatible"]
    assert not check_compatibility(record,{**target,"num_classes":3},allow_classifier_adaptation=False)["compatible"]
    memory=ArchitectureMemory(tmp_path/"memory.jsonl");memory.upsert(record)
    result=prepare_memory_initialization(memory,{**target,"dataset":{"name":"fixture"}},
        population_size=4,reuse_ratio=.5)
    assert result["actual_reuse_ratio"]==pytest.approx(.25)


def test_cross_class_transfer_is_explicit_derived_head(tmp_path):
    genome=_genomes(1)[0];record=build_architecture_record(_experiment(genome),
        _experiment(genome)["evaluations"][0])
    verdict=check_compatibility(record,{"input_shape":[1,8,8],"num_classes":5,
        "architecture":{"max_depth":10,"max_channels":16}})
    assert verdict["compatible"] and verdict["adaptation"]["type"]=="classifier_head_resize"
    derived=type(genome).from_dict(verdict["genome"])
    assert derived.num_classes==5 and derived.architecture_id!=genome.architecture_id
    memory=ArchitectureMemory(tmp_path/"memory.jsonl");memory.upsert(record)
    transfer=prepare_memory_initialization(memory,{"input_shape":[1,8,8],"num_classes":5,
        "architecture":{"max_depth":10,"max_channels":16}},population_size=1,reuse_ratio=1)
    provenance={"accepted":transfer["accepted"]};experiment={"architecture_lineage":{}}
    from backend.app.nas.phase4_transfer import attach_initialization_lineage
    attach_initialization_lineage(experiment,provenance)
    lineage=experiment["architecture_lineage"][derived.architecture_id]
    assert lineage["parents"]==[genome.architecture_id]
    assert "classifier_head_adaptation" in lineage["operators"]


def test_corruptions_are_bounded_and_deterministic():
    image=torch.full((2,1,16,16),.5)
    for kind in ("blur","gaussian_noise","low_light","brightness","haze","smoke",
                 "contrast_reduction","contrast_enhancement","reduced_resolution"):
        a=perturb_images(image,kind,severity=.5,seed=9)
        b=perturb_images(image,kind,severity=.5,seed=9)
        assert torch.equal(a,b)
        assert a.min()>=0 and a.max()<=1


def test_calibration_and_robustness_use_validation_loader():
    class Tiny(torch.nn.Module):
        def forward(self,x):
            value=x.flatten(1).mean(1)
            return torch.stack((value,-value),dim=1)
    images=torch.rand(12,1,8,8);labels=(images.flatten(1).mean(1)<.5).long()
    loader=DataLoader(TensorDataset(images,labels),batch_size=4)
    report=evaluate_calibration(Tiny(),loader,device="cpu",seed=4,num_bins=4)
    assert report["evaluation_dataset"]=="validation"
    assert "ece" in report["temperature_scaled_metrics"]
    robustness=evaluate_robustness_suite(Tiny(),loader,device="cpu",corruptions=["blur"],severities=[.2])
    assert robustness["robustness_accuracy"]<=1
    ensemble=ensemble_disagreement(torch.tensor([[[.9,.1]],[[.2,.8]]]))
    assert ensemble["mutual_information_disagreement"][0]>0


def test_clustering_writes_report_and_svg(tmp_path):
    records=[]
    for index,genome in enumerate(_genomes(5)):
        experiment=_experiment(genome,.4+index*.1)
        records.append(build_architecture_record(experiment,experiment["evaluations"][0]))
    report=cluster_architectures(records,output_dir=tmp_path,seed=2,max_clusters=3)
    assert report["architecture_count"]==5
    assert (tmp_path/"architecture_clusters.svg").is_file()
    assert json.loads((tmp_path/"cluster_report.json").read_text())["selected_cluster_count"]>=2


def test_adversary_generates_valid_scenario_records(tmp_path):
    dataset=tmp_path/"data";dataset.mkdir()
    base={"problem_id":"fixture","dataset":{"path":str(dataset),"name":"fixture",
        "class_names":["a","b"],"num_classes":2,"input_shape":[1,8,8]},
        "search_space":{"min_conv":1,"max_conv":2,"max_depth":10,"max_channels":16,
            "max_width":16,"channel_options":[4,8],"hidden_width_options":[8,16],
            "kernel_options":[1,3],"activation_options":["relu"]},
        "evaluation_budget":2,"objectives":["validation_accuracy"],"constraints":{}}
    suite=generate_adversarial_scenarios(base,seed=7,budget=2)
    assert len(suite["scenarios"])==5
    assert all(item["scenario_fingerprint"] for item in suite["scenarios"])


def test_surrogate_handles_unseen_context_categories():
    genomes=_genomes(5);context={"dataset":{"name":"source","num_classes":2,"input_shape":[1,8,8]},
        "search_space":{"architecture":{"max_depth":10,"max_channels":16}}}
    features=[surrogate_features(genome,context) for genome in genomes]
    model=_pipeline(RandomForestRegressor(n_estimators=3,random_state=1),1)
    model.fit(features,[.4,.5,.6,.7,.8])
    artifact={"schema_version":SURROGATE_SCHEMA_VERSION,"model_version":SURROGATE_MODEL_VERSION,
        "models":{"validation_accuracy":model},"ensemble":{"validation_accuracy":[("fixture",model)]}}
    prediction=SurrogateModel(artifact).predict(genomes[0],{"dataset":{"name":"unseen_dataset",
        "num_classes":2,"input_shape":[1,8,8]}})
    assert 0<=prediction["predicted_metrics"]["validation_accuracy"]<=1


def test_surrogate_unreliable_target_uses_seeded_direct_evaluations():
    genomes=_genomes(5);features=[surrogate_features(genome) for genome in genomes]
    model=_pipeline(RandomForestRegressor(n_estimators=3,random_state=1),1);model.fit(features,[.4,.5,.6,.7,.8])
    artifact={"schema_version":SURROGATE_SCHEMA_VERSION,"model_version":SURROGATE_MODEL_VERSION,
        "models":{"robustness_accuracy":model},"ensemble":{"robustness_accuracy":[]},
        "metadata":{"targets":{"robustness_accuracy":{"status":"trained",
            "heldout_metrics":{"r2":-3.4}}}}}
    surrogate=SurrogateModel(artifact)
    first=surrogate.rank_candidates(genomes,objectives=("robustness_accuracy",),direct_evaluation_count=2,seed=9)
    second=surrogate.rank_candidates(genomes,objectives=("robustness_accuracy",),direct_evaluation_count=2,seed=9)
    assert [item["architecture_id"] for item in first["selected"]]==[item["architecture_id"] for item in second["selected"]]
    assert first["policy"]["selection_method"]=="seeded_random_direct_evaluation"
    assert first["policy"]["unreliable_targets"]==["robustness_accuracy"]
