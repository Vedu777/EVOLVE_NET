"""Compatibility-checked historical architecture reuse and provenance."""
from __future__ import annotations

from collections import Counter

from .genome import Genome, validate_genome


def check_compatibility(record, target, *, allow_classifier_adaptation=True):
    """Check an architecture against target task, search space, and measurable limits."""
    reasons=[]
    try:
        genome=Genome.from_dict(record["genome"])
        if int(record.get("genome_schema_version",genome.version)) != genome.version:
            reasons.append("genome_schema_mismatch")
        target_shape=tuple(target.get("input_shape",()))
        if target_shape and tuple(genome.input_shape)!=target_shape: reasons.append("input_shape_mismatch")
        adaptation=None
        target_classes=target.get("num_classes")
        if target_classes is not None and genome.num_classes!=int(target_classes):
            if (allow_classifier_adaptation and genome.layers and genome.layers[-1].type=="classifier"):
                source_classes=genome.num_classes;genome=genome.clone();genome.num_classes=int(target_classes)
                genome.layers[-1].params["out_features"]=int(target_classes)
                adaptation={"type":"classifier_head_resize","source_num_classes":source_classes,
                    "target_num_classes":int(target_classes),"weights_transferred":False,
                    "derived_genome":True}
            else:reasons.append("class_count_mismatch")
        architecture=target.get("architecture",target.get("search_space",{})) or {}
        max_depth=int(architecture.get("max_depth",architecture.get("max_genome_layers",24)))
        max_channels=int(architecture.get("max_channels",512))
        max_width=int(architecture.get("max_width",architecture.get("max_hidden_width",2048)))
        validate_genome(genome,max_depth=max_depth,max_channels=max_channels,max_width=max_width)
        allowed=set(architecture.get("layer_types",[]))
        if allowed:
            missing=sorted({gene.type for gene in genome.layers}-allowed)
            if missing: reasons.append({"unsupported_layer_types":missing})
        channel_options=architecture.get("channel_options")
        if channel_options:
            allowed_channels={int(value) for value in channel_options}
            widths={int(gene.params.get("out_channels",0)) for gene in genome.layers
                    if gene.type in ("conv","residual","depthwise_separable")}
            if not widths.issubset(allowed_channels): reasons.append("channel_choice_not_in_target_space")
        kernel_options=architecture.get("kernel_options")
        if kernel_options:
            allowed_kernels={int(value) for value in kernel_options}
            kernels={int(gene.params.get("kernel_size",3)) for gene in genome.layers
                     if gene.type in ("conv","residual","depthwise_separable")}
            if not kernels.issubset(allowed_kernels): reasons.append("kernel_choice_not_in_target_space")
        hidden_options=architecture.get("hidden_width_options")
        if hidden_options:
            allowed_widths={int(value) for value in hidden_options}
            dense={int(gene.params.get("out_features",0)) for gene in genome.layers if gene.type=="linear"}
            if not dense.issubset(allowed_widths): reasons.append("dense_width_not_in_target_space")
    except (KeyError,TypeError,ValueError) as exc:
        reasons.append(f"invalid_genome:{type(exc).__name__}:{exc}")
        genome=None

    constraints=target.get("constraints",{}) or {}
    if locals().get("adaptation") and constraints:
        reasons.append("adapted_architecture_resource_metrics_unavailable")
    evaluations=[ev for ev in record.get("evaluations",[]) if ev.get("status")=="completed"]
    actual={}
    for evaluation in evaluations:
        actual.update(evaluation.get("metrics_actual") or {})
    aliases={"max_parameters":"parameter_count","parameter_count":"parameter_count",
        "max_model_size_bytes":"model_size_bytes","max_flops":"flops","max_macs":"macs",
        "max_latency_ms":"latency_median_seconds","max_latency_seconds":"latency_median_seconds",
        "max_memory_bytes":"peak_cuda_memory_allocated_bytes"}
    for constraint,limit in constraints.items():
        metric=aliases.get(constraint,constraint)
        observed=actual.get(metric)
        if metric=="latency_median_seconds" and constraint=="max_latency_ms" and observed is not None:
            observed=observed*1000.0
        if observed is None:
            reasons.append({"constraint_metric_unavailable":metric,"constraint":constraint})
        elif observed>float(limit):
            reasons.append({"constraint_exceeded":constraint,"observed":observed,"limit":limit})
    target_hardware=target.get("hardware",{}) or {}
    resource_constrained=any(name in constraints for name in
        ("max_latency_ms","max_latency_seconds","max_memory_bytes"))
    if resource_constrained:
        source_hardware=next((ev.get("metrics_actual",{}).get("hardware",{}) for ev in evaluations
                              if ev.get("metrics_actual")),{})
        target_device=target_hardware.get("device")
        measured_device=source_hardware.get("device")
        if target_device and measured_device and target_device!=measured_device:
            reasons.append({"hardware_measurement_mismatch":{"measured":measured_device,"target":target_device}})
    return {"compatible":not reasons,"reasons":reasons,
            "architecture_id":None if genome is None else genome.architecture_id,
            "source_architecture_id":record.get("architecture_id"),"adaptation":locals().get("adaptation"),
            "genome":None if genome is None else genome.to_dict(),
            "source_experiment_id":record.get("search_lineage",{}).get("source_experiment_id")}


def prepare_memory_initialization(memory, query, *, population_size, reuse_ratio=.25,
                                  filters=None, max_candidates=None):
    if population_size<1 or not 0<=reuse_ratio<=1:
        raise ValueError("population_size must be positive and reuse_ratio must be in [0,1]")
    count=min(population_size,int(round(population_size*reuse_ratio)))
    if max_candidates is not None: count=min(count,int(max_candidates))
    ranked=memory.retrieve(query,limit=max(count*8,count),filters=filters or query.get("memory_filters"))
    accepted=[]; rejected=[]; family_counts=Counter(); seen=set()
    target={**query,"architecture":query.get("architecture",query.get("search_space",{}))}
    for item in ranked:
        record=item["record"]; verdict=check_compatibility(record,target)
        if not verdict["compatible"]:
            rejected.append({"architecture_id":record.get("architecture_id"),"reasons":verdict["reasons"]}); continue
        architecture_id=verdict["architecture_id"]
        if architecture_id in seen: continue
        layers=record["genome"].get("layers",[])
        family=(len(layers),tuple(layer.get("type") for layer in layers))
        if family_counts[family]>=1: continue
        seen.add(architecture_id); family_counts[family]+=1
        accepted.append({"architecture_id":architecture_id,"genome":verdict["genome"],
            "source_architecture_id":verdict.get("source_architecture_id"),"adaptation":verdict.get("adaptation"),
            "source_experiment_id":verdict["source_experiment_id"],"retrieval_rank":item["rank"],
            "source_dataset":record.get("task",{}).get("name"),
            "retrieval_score":item["score"],"compatibility":verdict})
        if len(accepted)>=count:break
    return {"candidate_genomes":[item["genome"] for item in accepted],
        "retrieved_architecture_ids":[item["architecture_id"] for item in accepted],
        "accepted":accepted,"rejected":rejected,"requested_count":count,
        "actual_reuse_ratio":len(accepted)/population_size,
        "selection_method":"top-ranked compatible candidates, at most one per exact structural family"}


def attach_initialization_lineage(record, provenance):
    lineage=record.setdefault("architecture_lineage",{})
    for item in provenance.get("accepted",[]):
        identifier=item["architecture_id"]
        source_id=item.get("source_architecture_id",identifier)
        lineage[identifier]={"parents":[source_id] if source_id!=identifier else [],"operators":[
            "historical_architecture_transfer"]+(["classifier_head_adaptation"] if item.get("adaptation") else []),
            "generation":0,"source_architecture_id":source_id,"transfer_adaptation":item.get("adaptation"),
            "source_experiment_id":item.get("source_experiment_id"),
            "initialization_method":"architecture_memory",
            "retrieval_score":item.get("retrieval_score")}
    record["knowledge_reuse_provenance"]={
        "retrieved_architecture_ids":provenance.get("retrieved_architecture_ids",[]),
        "accepted":provenance.get("accepted",[]),"rejected":provenance.get("rejected",[]),
        "requested_count":provenance.get("requested_count"),
        "actual_reuse_ratio":provenance.get("actual_reuse_ratio"),
        "selection_method":provenance.get("selection_method")}
