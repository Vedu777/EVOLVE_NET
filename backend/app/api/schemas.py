"""Shared, versioned request/response contracts for the React client and worker."""
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, model_validator
from typing import Any


class DatasetRegister(BaseModel):
    name: str = Field(min_length=1,max_length=200)
    path: str = Field(min_length=1,max_length=1000,description="Path relative to EVOLVE_DATASET_ROOT")
    description: str | None = None

class DatasetRename(BaseModel):
    name: str=Field(min_length=1,max_length=200)


class ExperimentCreate(BaseModel):
    model_config=ConfigDict(extra="forbid")
    name: str=Field(default="NAS experiment",min_length=1,max_length=200)
    dataset_id: str
    algorithm: Literal["random_search","genetic_algorithm","hill_climbing","simulated_annealing","nsga2"]="genetic_algorithm"
    objectives: list[str]=Field(default_factory=lambda:["accuracy"],min_length=1,max_length=5)
    seed: int=42
    split_seed: int|None=None
    compare_baseline: bool=False
    final_retrain_epochs: int=Field(default=0,ge=0,le=200)
    input_height: int=Field(default=64,ge=16,le=512)
    input_width: int=Field(default=64,ge=16,le=512)
    population_size: int=Field(default=4,ge=2,le=256)
    generations: int=Field(default=2,ge=1,le=1000)
    evaluation_budget: int=Field(default=8,ge=1,le=10000)
    epochs: int=Field(default=1,ge=1,le=500)
    batch_size: int=Field(default=16,ge=1,le=1024)
    max_batches: int|None=Field(default=None,ge=1,le=100000)
    device: Literal["auto","cpu","cuda"]="auto"
    validation_fraction: float=Field(default=.15,gt=0,lt=1)
    test_fraction: float=Field(default=.15,gt=0,lt=1)
    stratified_split: bool=True
    constraints: dict[str, float]=Field(default_factory=dict)
    target_hardware: Literal["current_worker"]="current_worker"
    memory_reuse_ratio: float=Field(default=0.0,ge=0,le=1)
    surrogate_candidate_pool_size: int=Field(default=0,ge=0,le=10000)
    phase4_robustness: bool=False
    phase4_calibration: bool=False
    explain: bool=True
    use_meta_controller: bool=False
    adaptive_search: bool=False
    max_depth: int=Field(default=12,ge=2,le=24)
    max_channels: int=Field(default=64,ge=1,le=512)
    max_width: int=Field(default=128,ge=1,le=2048)
    learning_rate: float=Field(default=.001,gt=0,le=1)
    optimizer: Literal["adam","adamw","sgd"]="adam"
    weight_decay: float=Field(default=0.0,ge=0,le=1)
    lr_scheduler: Literal["none","cosine","step"]="none"
    patience: int=Field(default=3,ge=0,le=500)
    horizontal_flip: bool=False
    random_crop_padding: int=Field(default=0,ge=0,le=16)
    color_jitter: float=Field(default=0.0,ge=0,le=.5)
    early_pruning: bool=False
    kernel_options: list[Literal[3,5,7]]=Field(default_factory=lambda:[3],min_length=1,max_length=3)
    depthwise_separable: bool=False

    @model_validator(mode="after")
    def validate_adaptive_search(self):
        if self.validation_fraction+self.test_fraction>=1:
            raise ValueError("Validation and test percentages must sum to less than 100%")
        supported={"parameter_count","latency_median_seconds","model_size_bytes","peak_cuda_memory_allocated_bytes","flops"}
        unknown=set(self.constraints)-supported
        if unknown: raise ValueError(f"Unsupported constraint metrics: {', '.join(sorted(unknown))}")
        if any(value<=0 for value in self.constraints.values()):
            raise ValueError("Resource constraint limits must be positive")
        if self.adaptive_search and not self.use_meta_controller:
            raise ValueError("Adaptive search requires use_meta_controller=true")
        if self.adaptive_search and self.evaluation_budget<15:
            raise ValueError("Adaptive search needs at least 15 evaluations for guarded switching")
        if self.adaptive_search and (self.compare_baseline or self.final_retrain_epochs):
            raise ValueError("Baseline comparison and final retrain are not available with adaptive search yet")
        return self


class ExperimentGroupCreate(BaseModel):
    model_config=ConfigDict(extra="forbid")
    config: ExperimentCreate
    seeds: list[int]=Field(min_length=2,max_length=10)

    @model_validator(mode="after")
    def unique_seeds(self):
        if len(set(self.seeds))!=len(self.seeds): raise ValueError("Seeds must be different")
        return self


class ExperimentAnnotation(BaseModel):
    model_config=ConfigDict(extra="forbid")
    notes: str|None=Field(default=None,max_length=4000)
    tags: list[str]|None=Field(default=None,max_length=10)

    @model_validator(mode="after")
    def clean_tags(self):
        if self.tags is not None:
            cleaned=[]
            for tag in (" ".join(item.split()) for item in self.tags):
                if len(tag)>30: raise ValueError("Each tag can have at most 30 characters")
                if tag and tag.lower() not in (other.lower() for other in cleaned): cleaned.append(tag)
            self.tags=cleaned
        return self


class WorkerTokenCreate(BaseModel):
    model_config=ConfigDict(extra="forbid")
    name: str=Field(default="My computer",min_length=1,max_length=80)


class WorkerClaim(BaseModel):
    worker_id: str=Field(min_length=1,max_length=160)
    capabilities: list[str]=Field(default_factory=list)
    hardware: dict[str, Any]=Field(default_factory=dict)


class ProgressUpdate(BaseModel):
    progress: dict


class WorkerHeartbeat(BaseModel):
    worker_id: str=Field(min_length=1,max_length=160)


class EvaluationUpdate(BaseModel):
    evaluation: dict


class CompletionPayload(BaseModel):
    result: dict


class FailurePayload(BaseModel):
    error: str=Field(max_length=12000)
