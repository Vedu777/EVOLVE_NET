"""Versioned, serializable features describing a NAS problem (Phase 3)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import platform
import subprocess
import torch


FEATURE_SCHEMA_VERSION = "1.0"
FEATURE_NORMALIZATION_RULES = {
    "stored_vector": "raw values in named units; nullable values remain null",
    "categorical_features": "one-hot encoded by the controller",
    "numeric_features": "median-imputed with missingness indicators, then standardized using training partition only",
}


@dataclass
class SearchSpaceFeatureVector:
    """Stable numeric/categorical summary; units are explicit in field names."""
    schema_version: str
    layer_type_count: int
    layer_type_signature: str
    min_depth_layers: int
    max_depth_layers: int
    min_width_units: int
    max_width_units: int
    min_channels_units: int
    max_channels_units: int
    activation_count: int
    activation_signature: str
    pooling_count: int
    pooling_signature: str
    kernel_size_count: int
    kernel_size_signature: str
    dropout_rate_count: int
    dropout_rate_signature: str
    connection_type_count: int
    connection_type_signature: str
    skip_connections_available: bool
    skip_connection_constraints: str
    configuration_count_estimate: float | None
    parameter_limit: int | None
    flops_limit: int | None
    model_size_limit_bytes: int | None
    validity_constraint_count: int
    dataset_size_samples: int | None
    train_size_samples: int | None
    validation_size_samples: int | None
    class_count: int | None
    class_distribution_signature: str | None
    input_channels: int | None
    input_height_px: int | None
    input_width_px: int | None
    task_type: str
    objective_count: int
    objective_types: list[str]
    objective_directions: list[str]
    objective_type_signature: str
    objective_direction_signature: str
    constraint_count: int
    constraint_complexity: int
    is_multi_objective: bool
    pareto_enabled: bool
    cpu_model: str
    gpu_model: str | None
    gpu_memory_bytes: int | None
    system_memory_bytes: int | None
    cuda_available: bool
    pytorch_version: str
    cuda_runtime_version: str | None
    target_hardware: str
    hardware_constraint_count: int

    def to_dict(self):
        return asdict(self)


def _int_or_none(value):
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _cpu_model():
    if platform.system() == "Windows":
        try:
            output = subprocess.check_output(["wmic", "cpu", "get", "Name"],
                                             text=True, timeout=2, stderr=subprocess.DEVNULL)
            return next((line.strip() for line in output.splitlines()
                         if line.strip() and line.strip().lower() != "name"), platform.processor())
        except Exception:
            pass
    return platform.processor() or platform.machine()


def extract_search_space_features(config: dict, dataset_metadata: dict | None = None,
                                  split_info=None) -> SearchSpaceFeatureVector:
    """Extract features from the existing experiment configuration and dataset metadata."""
    dataset = dict(dataset_metadata or config.get("dataset") or {})
    arch = dict(config.get("architecture") or {})
    search = dict(config.get("search") or {})
    hardware = dict(config.get("hardware") or {})
    shape = dataset.get("input_shape") or []
    constraints = search.get("constraints") or {}
    objective_spec = search.get("objectives") or ["accuracy"]
    if isinstance(objective_spec, str): objective_spec = [objective_spec]
    # Objective names are stable categorical descriptors. Resolve direction from the
    # project's actual objective registry so this cannot silently invert a metric.
    from .objectives import resolve_objectives
    objectives = resolve_objectives(objective_spec)
    layer_types=tuple(arch.get("layer_types",("conv","residual","max_pool","avg_pool",
        "global_avg_pool","batch_norm","flatten","linear","relu","leaky_relu","gelu","dropout","classifier")))
    activations=tuple(arch.get("activation_options",("relu","gelu")))
    kernels=tuple(int(x) for x in arch.get("kernel_options",(1,3,5,7)))
    pools=tuple(x for x in ("avg_pool","global_avg_pool","max_pool") if x in layer_types)
    max_channels=int(arch.get("max_channels",512))
    max_width=int(arch.get("max_hidden_width",arch.get("max_width",2048)))
    channels=tuple(int(x) for x in arch.get("channel_options",(16,32,64,128)) if int(x)<=max_channels)
    widths=tuple(int(x) for x in arch.get("hidden_width_options",(32,64,128,256)) if int(x)<=max_width)
    dropout_rates=tuple(float(x) for x in arch.get("dropout_rates",(.2,)))
    train_count = _int_or_none(getattr(split_info, "train", None))
    val_count = _int_or_none(getattr(split_info, "validation", None))
    total = _int_or_none(dataset.get("num_samples", dataset.get("size")))
    if train_count is None: train_count = _int_or_none(dataset.get("train_size"))
    if val_count is None: val_count = _int_or_none(dataset.get("validation_size"))
    total = total or (train_count + val_count if train_count is not None and val_count is not None else None)
    cuda = bool(torch.cuda.is_available())
    gpu = torch.cuda.get_device_name(0) if cuda else None
    gpu_memory = torch.cuda.get_device_properties(0).total_memory if cuda else None
    # This CNN search space has conditional shapes and validity rules, so report its
    # combinatorial size as unknown instead of fabricating an exact count.
    return SearchSpaceFeatureVector(
        schema_version=FEATURE_SCHEMA_VERSION,
        layer_type_count=len(layer_types), layer_type_signature=",".join(sorted(layer_types)),
        min_depth_layers=int(arch.get("min_depth_layers",4)),
        max_depth_layers=int(arch.get("max_genome_layers", arch.get("max_depth", 24))),
        min_width_units=min((*channels,*widths)), max_width_units=max((*channels,*widths)),
        min_channels_units=min(channels),
        max_channels_units=max_channels,
        activation_count=len(activations), activation_signature=",".join(sorted(activations)),
        pooling_count=len(pools), pooling_signature=",".join(pools),
        kernel_size_count=len(kernels), kernel_size_signature=",".join(map(str,sorted(kernels))),
        dropout_rate_count=len(dropout_rates), dropout_rate_signature=",".join(map(str,sorted(dropout_rates))),
        connection_type_count=2, connection_type_signature="sequential,residual",
        skip_connections_available=True,
        skip_connection_constraints="residual_projection_when_shape_mismatch",
        configuration_count_estimate=None,
        parameter_limit=_int_or_none(constraints.get("parameter_count",constraints.get("max_parameters"))),
        flops_limit=_int_or_none(constraints.get("max_flops")),
        model_size_limit_bytes=_int_or_none(constraints.get("max_model_size_bytes")),
        validity_constraint_count=6,
        dataset_size_samples=total, train_size_samples=train_count,
        validation_size_samples=val_count,
        class_count=_int_or_none(dataset.get("num_classes")),
        class_distribution_signature=(",".join(map(str, sorted(
            count for value in (dataset.get("class_counts") or {}).values()
            if (count := _int_or_none(value)) is not None)))
            if dataset.get("class_counts") else None),
        input_channels=_int_or_none(shape[0]) if len(shape) == 3 else _int_or_none(dataset.get("channels")),
        input_height_px=_int_or_none(shape[1]) if len(shape) == 3 else None,
        input_width_px=_int_or_none(shape[2]) if len(shape) == 3 else None,
        task_type=str(dataset.get("task_type", "image_classification")),
        objective_count=len(objectives), objective_types=[obj.name for obj in objectives],
        objective_directions=[obj.direction for obj in objectives],
        objective_type_signature=",".join(obj.name for obj in objectives),
        objective_direction_signature=",".join(obj.direction for obj in objectives),
        constraint_count=len(constraints), constraint_complexity=len(constraints),
        is_multi_objective=len(objectives) > 1, pareto_enabled=len(objectives) > 1,
        cpu_model=_cpu_model(), gpu_model=gpu, gpu_memory_bytes=gpu_memory,
        system_memory_bytes=None, cuda_available=cuda, pytorch_version=torch.__version__,
        cuda_runtime_version=torch.version.cuda, target_hardware=str(hardware.get("target", hardware.get("device", "auto"))),
        hardware_constraint_count=sum(1 for key in ("max_latency_ms", "max_memory_bytes", "device") if key in hardware))
