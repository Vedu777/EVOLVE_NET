"""Controlled multi-seed search comparisons and dependency-free SVG plots."""
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import statistics
import uuid

from .runner import run_experiment
from .objectives import resolve_objectives
from .data import image_folder_dataset
from .phase3_features import extract_search_space_features, FEATURE_NORMALIZATION_RULES


ALGORITHMS = ("random_search", "genetic_algorithm", "hill_climbing",
              "simulated_annealing", "nsga2")


def _stats(values, direction="max"):
    values=[float(value) for value in values if isinstance(value,(int,float)) and math.isfinite(value)]
    if not values: return {"count":0,"mean":None,"std":None,"best":None,"worst":None}
    if direction not in ("max","min"): raise ValueError("direction must be max or min")
    return {"count":len(values),"mean":statistics.mean(values),
            "std":statistics.stdev(values) if len(values)>1 else 0.0,
            "best":max(values) if direction=="max" else min(values),
            "worst":min(values) if direction=="max" else max(values),
            "minimum":min(values),"maximum":max(values)}


def _metric(run, architecture_id, key):
    for candidate in run.get("evaluations",[]):
        if candidate.get("architecture_id")==architecture_id:
            return (candidate.get("metrics") or {}).get(key)
    return None


def aggregate_benchmark(record):
    grouped={name:[] for name in record["algorithms"]}
    for run in record["runs"]:
        grouped.setdefault(run["algorithm"],[]).append(run)
    aggregates={}
    for name,runs in grouped.items():
        validation=[]; losses=[]; tests=[]; durations=[]; counts=[]; fronts=[]
        training_seconds=[]; diversity=[]; hypervolumes=[]
        for run in runs:
            validation.append(_metric(run,run.get("best_architecture_id"),"validation_accuracy"))
            losses.append(_metric(run,run.get("best_architecture_id"),"validation_loss"))
            tests.append((run.get("final_test_metrics") or {}).get("accuracy"))
            duration=run.get("search_duration_seconds")
            if duration is None: duration=(run.get("search_state") or {}).get("search_duration_seconds")
            durations.append(duration)
            counts.append(run.get("evaluation_count"))
            fronts.append(len(run.get("observed_pareto_front",run.get("pareto_front",[]))))
            candidates=run.get("evaluations",[])
            valid=[candidate for candidate in candidates
                   if candidate.get("status")=="completed" and candidate.get("metrics")]
            diversity.append(len({candidate.get("architecture_id") for candidate in valid})/
                             max(1,run.get("evaluation_count",len(candidates))))
            training_seconds.append(sum((candidate.get("metrics") or {}).get("training_seconds",0)
                                        for candidate in valid))
            objective_names={objective.name for objective in resolve_objectives(record.get("objectives",["accuracy"]))}
            if {"validation_accuracy","model_size_bytes"}.issubset(objective_names):
                from .zdt_validation import hypervolume_2d
                front_ids=set(run.get("observed_pareto_front",run.get("pareto_front",[])))
                points=[]
                size_scale=float(record.get("objective_normalization",{}).get("model_size_bytes",1_000_000))
                for candidate in valid:
                    if candidate.get("architecture_id") not in front_ids: continue
                    metrics=candidate["metrics"]
                    if metrics.get("validation_accuracy") is None or metrics.get("model_size_bytes") is None: continue
                    points.append((1-metrics["validation_accuracy"],metrics["model_size_bytes"]/size_scale))
                hypervolumes.append(hypervolume_2d(points,record.get("hypervolume_reference_point",[1.1,1.1])))
            else:
                hypervolumes.append(None)
        aggregates[name]={"seed_count":len(runs),
            "best_validation_accuracy":_stats(validation),"best_validation_loss":_stats(losses,"min"),
            "final_test_accuracy":_stats(tests),"search_duration_seconds":_stats(durations,"min"),
            "evaluation_count":_stats(counts,"min"),"pareto_front_size":_stats(fronts),
            "unique_architecture_ratio":_stats(diversity),
            "candidate_training_seconds":_stats(training_seconds,"min"),
            "pareto_hypervolume":_stats(hypervolumes)}
    return aggregates


def _svg_start(title, width=1000, height=480):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<text x="{width/2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="20">{html.escape(title)}</text>']


def _plot_bar(aggregates):
    names=list(aggregates); values=[aggregates[n]["best_validation_accuracy"]["mean"] for n in names]
    values=[0 if value is None else value for value in values]
    w,h=1000,440; left,right,top,bottom=70,30,55,90; plot_w=w-left-right; plot_h=h-top-bottom
    svg=_svg_start("Mean best validation accuracy (error bars: standard deviation)",w,h)
    svg += [f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#333"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#333"/>']
    colors=["#3274a1","#e1812c","#3a923a","#c03d3e","#9372b2"]
    slot=plot_w/max(1,len(names)); bar_w=min(90,slot*.55)
    for i,(name,value) in enumerate(zip(names,values)):
        x=left+slot*(i+.5)-bar_w/2; bh=max(0,min(1,value))*plot_h; y=top+plot_h-bh
        svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{colors[i%len(colors)]}"/>')
        sd=aggregates[name]["best_validation_accuracy"]["std"] or 0
        ey=top+plot_h-min(1,value)*plot_h; err=min(1,sd)*plot_h
        svg.append(f'<line x1="{x+bar_w/2:.1f}" y1="{ey-err:.1f}" x2="{x+bar_w/2:.1f}" y2="{ey+err:.1f}" stroke="#222" stroke-width="2"/>')
        svg.append(f'<text x="{x+bar_w/2:.1f}" y="{top+plot_h+25}" text-anchor="middle" font-family="sans-serif" font-size="13">{html.escape(name)}</text>')
        svg.append(f'<text x="{x+bar_w/2:.1f}" y="{max(top+15,y-8):.1f}" text-anchor="middle" font-family="sans-serif" font-size="12">{value:.3f}</text>')
    for tick in range(0,6):
        val=tick/5; y=top+plot_h-val*plot_h
        svg.append(f'<line x1="{left-4}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#ddd"/>')
        svg.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{val:.1f}</text>')
    svg.append('</svg>'); return "".join(svg)


def _plot_convergence(record):
    w,h=1000,440; left,right,top,bottom=70,30,50,70; pw=w-left-right; ph=h-top-bottom
    svg=_svg_start("Best-so-far validation accuracy by candidate evaluation",w,h)
    svg += [f'<line x1="{left}" y1="{top+ph}" x2="{left+pw}" y2="{top+ph}" stroke="#333"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" stroke="#333"/>']
    max_budget=max(1,record["evaluation_budget"]); palette={name:color for name,color in zip(record["algorithms"],["#3274a1","#e1812c","#3a923a","#c03d3e","#9372b2"])}
    for name in record["algorithms"]:
        curves=[]
        for run in record["runs"]:
            if run["algorithm"]!=name: continue
            current=None; points=[]
            for index,candidate in enumerate(run.get("evaluations",[]),1):
                value=(candidate.get("metrics") or {}).get("validation_accuracy")
                if value is not None: current=value if current is None else max(current,value)
                if current is not None: points.append((index,current))
            if points: curves.append(points)
        if not curves: continue
        for curve in curves:
            coords=[]
            for xval,yval in curve:
                x=left+(xval/max_budget)*pw; y=top+(1-max(0,min(1,yval)))*ph
                coords.append(f"{x:.1f},{y:.1f}")
            svg.append(f'<polyline points="{" ".join(coords)}" fill="none" stroke="{palette[name]}" stroke-width="2" opacity=".45"/>')
        svg.append(f'<text x="{left+10}" y="{top+18+20*record["algorithms"].index(name)}" font-family="sans-serif" font-size="13" fill="{palette[name]}">{html.escape(name)} (each seed)</text>')
    for tick in range(6):
        val=tick/5; y=top+ph-val*ph
        svg.append(f'<text x="{left-10}" y="{y+4}" text-anchor="end" font-family="sans-serif" font-size="11">{val:.1f}</text>')
        svg.append(f'<line x1="{left}" y1="{y}" x2="{left+pw}" y2="{y}" stroke="#ddd"/>')
    svg.append(f'<text x="{left+pw/2}" y="{h-18}" text-anchor="middle" font-family="sans-serif" font-size="13">Candidate evaluations (budget cap {max_budget})</text>')
    svg.append('</svg>'); return "".join(svg)


def _plot_pareto(record):
    w,h=1000,440; left,right,top,bottom=85,35,55,70; pw=w-left-right; ph=h-top-bottom
    svg=_svg_start("Accuracy vs. model size (observed non-dominated candidates)",w,h)
    entries=[]
    for run in record["runs"]:
        for candidate in run.get("evaluations",[]):
            front_ids=run.get("observed_pareto_front",run.get("pareto_front",[]))
            if candidate.get("architecture_id") in front_ids:
                metrics=candidate.get("metrics") or {}; size=metrics.get("model_size_bytes"); acc=metrics.get("validation_accuracy")
                if size is not None and acc is not None: entries.append((size,acc,run["algorithm"]))
    if not entries:
        svg.append('<text x="500" y="220" text-anchor="middle" font-family="sans-serif">No compatible accuracy/model-size objectives were recorded.</text></svg>')
        return "".join(svg)
    max_x=max(x for x,_,_ in entries) or 1; colors={name:color for name,color in zip(record["algorithms"],["#3274a1","#e1812c","#3a923a","#c03d3e","#9372b2"])}
    svg += [f'<line x1="{left}" y1="{top+ph}" x2="{left+pw}" y2="{top+ph}" stroke="#333"/>',f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" stroke="#333"/>']
    for size,acc,name in entries:
        x=left+(size/max_x)*pw; y=top+(1-max(0,min(1,acc)))*ph
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colors[name]}" opacity=".75"/>')
    svg.append(f'<text x="{left+pw/2}" y="{h-18}" text-anchor="middle" font-family="sans-serif" font-size="13">Model state size (bytes)</text>')
    svg.append(f'<text x="18" y="{top+ph/2}" transform="rotate(-90 18 {top+ph/2})" text-anchor="middle" font-family="sans-serif" font-size="13">Validation accuracy</text>')
    svg.append('</svg>'); return "".join(svg)


def write_visualizations(record, directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    aggregate=record.get("aggregate") or aggregate_benchmark(record)
    charts={"validation_accuracy.svg":_plot_bar(aggregate),
            "convergence.svg":_plot_convergence(record),
            "pareto.svg":_plot_pareto(record)}
    for name,svg in charts.items(): (directory/name).write_text(svg,encoding="utf-8")
    html_doc="<!doctype html><meta charset='utf-8'><title>EVOLVE-NET benchmark</title>"+"".join(
        f"<section><h2>{html.escape(name)}</h2>{svg}</section>" for name,svg in charts.items())
    (directory/"benchmark_report.html").write_text(html_doc,encoding="utf-8")
    return {name:str(directory/name) for name in [*charts,"benchmark_report.html"]}


def run_benchmark(*, dataset_path, output="experiments/benchmarks", seeds=(11,22,33),
                  evaluation_budget=8, algorithms=ALGORITHMS, epochs=1,
                  batch_size=128, device="cpu", max_batches=None,
                  objectives=("accuracy","model_size"),
                  objective_normalization=None, objective_weights=None,
                  constraints=None, experiment_options=None, robustness_noise_std=.1,
                  dataset_object=None,dataset_metadata=None,dataset_split_indices=None,
                  robustness_config=None,calibration_config=None):
    """Run each strategy at the same evaluation cap and split seed, then aggregate and plot."""
    algorithms=tuple(algorithms); seeds=tuple(int(seed) for seed in seeds)
    if not dataset_path: raise ValueError("A labeled image-folder dataset is required for benchmarks")
    if not algorithms or any(name not in ALGORITHMS for name in algorithms):
        raise ValueError(f"algorithms must be selected from {ALGORITHMS}")
    if not seeds or len(set(seeds))!=len(seeds): raise ValueError("seeds must be non-empty and unique")
    if evaluation_budget < 2: raise ValueError("evaluation_budget must be at least 2")
    if objective_normalization is None and len(objectives)>1:
        defaults={"validation_accuracy":1.0,"validation_loss":1.0,
            "robustness_accuracy":1.0,"latency_median_seconds":.001,
            "model_size_bytes":1_000_000.0,
            "peak_cuda_memory_allocated_bytes":100_000_000.0,
            "flops":10_000_000.0,"macs":5_000_000.0}
        objective_normalization={item.name:defaults[item.name] for item in resolve_objectives(objectives)}
    options=experiment_options or {}
    if dataset_object is None:
        dataset_object,dataset_metadata=image_folder_dataset(dataset_path,
            image_size=tuple(options.get("input_shape",(32,32))[-2:]))
    elif not dataset_metadata:
        raise ValueError("dataset_metadata is required when dataset_object is provided")
    search_space_features=extract_search_space_features({
        "dataset":dataset_metadata,
        "architecture":{"min_conv":options.get("min_conv",1),
            "max_conv":options.get("max_conv",3),
            "max_genome_layers":options.get("max_depth",24),
            "max_channels":options.get("max_channels",128),
            "max_hidden_width":options.get("max_width",256)},
        "search":{"objectives":objectives,"constraints":constraints or {}},
        "hardware":{"device":device}},dataset_metadata).to_dict()
    root=Path(output); root.mkdir(parents=True,exist_ok=True)
    benchmark_id=f"benchmark_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    run_root=root/benchmark_id; run_root.mkdir(parents=True,exist_ok=False)
    record={"benchmark_id":benchmark_id,"status":"running",
        "created_at":datetime.now(timezone.utc).isoformat(),"dataset_path":str(Path(dataset_path).resolve()),
        "algorithms":list(algorithms),"seeds":list(seeds),"evaluation_budget":evaluation_budget,
        "training":{**options,"epochs":epochs,"batch_size":batch_size,"device":device,"max_batches":max_batches},
        "dataset_metadata":dataset_metadata,"dataset_split_indices":dataset_split_indices,
        "split_protocol":dataset_metadata.get("dataset_split_protocol","seeded_stratified"),
        "search_space_features":search_space_features,
        "search_space_feature_normalization":FEATURE_NORMALIZATION_RULES,
        "objectives":list(objectives),"objective_normalization":objective_normalization or {},
        "objective_weights":objective_weights or {},"constraints":constraints or {},"runs":[],
        "hypervolume_reference_point":[1.1,1.1],
        "hypervolume_definition":"2-D minimization hypervolume of (1-validation_accuracy, model_size_bytes/normalization_scale), reference [1.1,1.1]"}
    record["robustness_noise_std"]=robustness_noise_std
    record_path=run_root/"benchmark.json"
    for seed in seeds:
        for algorithm in algorithms:
            population=min(4,max(2,evaluation_budget//2))
            generations=max(2,math.ceil(evaluation_budget/max(1,population-1)))
            algorithm_options={"budget":evaluation_budget}
            if algorithm=="nsga2": algorithm_options.update(population_size=population,generations=generations)
            try:
                run=run_experiment(dataset_object=dataset_object,dataset_metadata=dataset_metadata,
                    dataset_split_indices=dataset_split_indices,
                    dataset_name=Path(dataset_path).name,
                    experiment_name=f"{benchmark_id}_{algorithm}_seed{seed}",
                    output=run_root/"experiments",artifact_root=run_root/"artifacts",
                    seed=seed,population_size=population,generations=generations,
                    epochs=epochs,batch_size=batch_size,device=device,max_batches=max_batches,
                    evaluation_budget=evaluation_budget if algorithm=="genetic_algorithm" else None,
                    algorithm=algorithm,objectives=objectives,objective_weights=objective_weights,
                    objective_normalization=objective_normalization,
                    constraints=constraints,robustness_noise_std=robustness_noise_std,
                    robustness_config=robustness_config,calibration_config=calibration_config,
                    algorithm_options=algorithm_options)
                record["runs"].append({"algorithm":algorithm,"seed":seed,**run})
            except Exception as exc:
                record["runs"].append({"algorithm":algorithm,"seed":seed,"status":"failed",
                    "evaluation_budget":evaluation_budget,"error":f"{type(exc).__name__}: {exc}"})
            record_path.write_text(json.dumps(record,indent=2,default=str),encoding="utf-8")
    record["aggregate"]=aggregate_benchmark(record)
    record["status"]="completed" if all(run.get("status")=="completed" for run in record["runs"]) else "completed_with_failures"
    record["completed_at"]=datetime.now(timezone.utc).isoformat()
    record["visualizations"]=write_visualizations(record,run_root/"plots")
    record_path.write_text(json.dumps(record,indent=2,default=str),encoding="utf-8")
    return record
