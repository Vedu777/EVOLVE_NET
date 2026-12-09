from pathlib import Path
from PIL import Image
import pytest
from pydantic import ValidationError

from backend.app.nas.data import image_folder_dataset
from backend.app.nas.dynamic_switching import SwitchingConfig
from backend.app.nas import phase3_adaptive
from backend.app.nas.phase3_monitoring import build_search_state
from backend.app.api.schemas import ExperimentCreate
from backend.app.worker import _json_safe


def test_adaptive_api_config_requires_controller_and_switch_budget():
    with pytest.raises(ValidationError,match="requires use_meta_controller"):
        ExperimentCreate.model_validate({"dataset_id":"d","adaptive_search":True,"evaluation_budget":15})
    with pytest.raises(ValidationError,match="at least 15 evaluations"):
        ExperimentCreate.model_validate({"dataset_id":"d","adaptive_search":True,"use_meta_controller":True,"evaluation_budget":14})


def test_adaptive_controller_decision_is_json_serializable():
    state=build_search_state([],algorithm="random_search",budget=15)
    decision={"decision_context":{"search_state_features":state}}
    encoded=_json_safe({"result":{"transitions":[{"controller_prediction":decision,"unavailable":float("nan")}]}})
    assert encoded["result"]["transitions"][0]["controller_prediction"]["decision_context"]["search_state_features"]["algorithm"]=="random_search"
    assert encoded["result"]["transitions"][0]["unavailable"] is None


class ScriptedController:
    def __init__(self):self.live_states=[]
    def recommend(self, features, *, available_strategies, search_state=None):
        if search_state is not None:self.live_states.append(search_state)
        selected="random_search" if search_state is None else "genetic_algorithm"
        return {"selected_strategy":selected,"confidence":0.99}


def test_adaptive_search_switches_on_official_partition_and_preserves_budget(tmp_path, monkeypatch):
    root=tmp_path/"images"
    for class_name,color in (("a",(200,20,20)),("b",(20,20,200))):
        (root/class_name).mkdir(parents=True)
        for index in range(6):Image.new("RGB",(16,16),color).save(root/class_name/f"{index}.png")
    dataset,metadata=image_folder_dataset(root,(16,16))
    fixed_splits=([0,1,2,6,7,8,9,10],[3,4],[5,11])
    calls=[]

    def fake_runner(**kwargs):
        calls.append(kwargs)
        strategy=kwargs["algorithm"];budget=kwargs["algorithm_options"]["budget"]
        evaluations=[]
        for index in range(budget):
            ident=f"{strategy}-{len(calls)}-{index}"
            metrics={"validation_accuracy":.5+index*.01,"model_size_bytes":100+index}
            evaluations.append({"architecture_id":ident,"status":"completed","metrics":metrics})
            if kwargs.get("progress_callback"):
                kwargs["progress_callback"]({"evaluations_completed":budget,"evaluation_budget":budget})
        if len(calls)==1:
            evaluations.extend({"architecture_id":f"unscored-{index}","status":"not_evaluated"} for index in range(2))
        best=next(item for item in reversed(evaluations) if item["status"]=="completed")
        return {"status":"completed","experiment_id":f"segment-{len(calls)}","search_algorithm":strategy,
            "evaluation_count":budget,"evaluations":evaluations,"best_architecture_id":best["architecture_id"],
            "search_history":[],"final_test_metrics":{"accuracy":.4,"sample_count":2},"artifact_dir":str(tmp_path)}

    monkeypatch.setattr(phase3_adaptive,"run_experiment",fake_runner)
    problem={"problem_id":"official-split-test","dataset":{"path":str(root),"name":"tiny","class_names":["a","b"],"input_shape":[3,16,16]},
        "search_space":{"max_depth":4,"max_channels":16,"max_width":32,"channel_options":[8,16],
            "layer_types":["conv2d","maxpool2d","linear"],"min_depth":2},
        "objectives":["accuracy","model_size"],"algorithms":["random_search","genetic_algorithm"]}
    progress=[]
    controller=ScriptedController()
    result=phase3_adaptive.run_adaptive_experiment(problem,controller,output=tmp_path,seed=8,
        evaluation_budget=15,switching_config=SwitchingConfig(evaluation_interval=5,minimum_evaluations=10,
            cooldown_evaluations=5,maximum_switches=1,minimum_remaining_budget=5),dataset_object=dataset,
        dataset_metadata=metadata,dataset_split_indices=fixed_splits,progress_callback=progress.append)
    assert result["status"]=="completed"
    assert result["evaluation_count"]==15
    assert result["transitions"][0]["new_strategy"]=="genetic_algorithm"
    assert controller.live_states[0].evaluation_count==10
    assert sum(call["evaluation_budget"] or call["algorithm_options"]["budget"] for call in calls)==15
    assert all(call["dataset_split_indices"]==fixed_splits for call in calls)
    assert result["final_test_metrics"]["sample_count"]==2
    assert progress[-1]["evaluations_completed"]==15
