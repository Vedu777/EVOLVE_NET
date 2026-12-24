"""Authenticated polling compute worker; delegates all NAS work to run_experiment."""
from __future__ import annotations
import argparse, logging, math, os, shutil, socket, tempfile, threading, time, zipfile
from pathlib import Path
import httpx
from fastapi.encoders import jsonable_encoder
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


logger=logging.getLogger(__name__)


class Heartbeat:
    """Tell the API this job is alive while a long candidate is training."""
    def __init__(self,beat,interval_seconds=None):
        self.beat=beat
        self.interval=float(interval_seconds or os.getenv("EVOLVE_WORKER_HEARTBEAT_SECONDS") or 5)
        self._stop=threading.Event();self._thread=threading.Thread(target=self._run,daemon=True)

    def _run(self):
        while not self._stop.wait(self.interval):
            try:self.beat()
            except Exception as exc:logger.warning("Heartbeat failed: %s",type(exc).__name__)

    def __enter__(self):
        self._thread.start();return self

    def __exit__(self,*_):
        self._stop.set();self._thread.join(timeout=5)


def _gpu_stats():
    """Live GPU memory and, when NVIDIA's monitoring library is installed, utilization."""
    stats={}
    try:
        import torch
        if not torch.cuda.is_available():return stats
        free,total=torch.cuda.mem_get_info()
        stats.update(gpu_memory_used_bytes=int(total-free),gpu_memory_total_bytes=int(total))
        stats["gpu_utilization"]=int(torch.cuda.utilization())
    except Exception:pass
    return stats


def _find_checkpoint(job_root,architecture_id):
    if not job_root.is_dir() or Path(architecture_id).name!=architecture_id:return None
    return next((path for path in job_root.rglob(f"{architecture_id}.pt") if path.is_file()),None)


def _resumable(records,earlier_job_id):
    """Earlier candidates whose trained checkpoint is still on this machine."""
    if not records or not earlier_job_id or Path(earlier_job_id).name!=earlier_job_id:return []
    root=Path(os.getenv("EVOLVE_ARTIFACT_DIR","artifacts"))/"api-runs"/earlier_job_id
    found=[]
    for record in records:
        path=_find_checkpoint(root,str(record.get("architecture_id") or ""))
        if path:found.append({**record,"metrics":{**(record.get("metrics") or {}),"checkpoint_path":str(path)}})
    return found


def _extract(archive_path,target):
    root=target.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for name in archive.namelist():
            destination=(root/name).resolve()
            if root not in destination.parents:raise RuntimeError("The dataset archive contains an unsafe path")
        archive.extractall(root)


def _fetch_dataset(client,job):
    """Download a dataset once and keep it for later jobs."""
    key=str(job.get("dataset_key") or "")
    if len(key)!=32 or any(char not in "0123456789abcdef" for char in key):raise RuntimeError("The API sent an invalid dataset key")
    cache=Path(os.getenv("EVOLVE_WORKER_CACHE_DIR","worker-cache")).resolve();target=cache/key
    if target.is_dir():return target
    cache.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix="download-",dir=cache))
    try:
        archive=staging/"dataset.zip"
        with client.stream("GET",f"/api/v1/worker/jobs/{job['job_id']}/dataset") as response:
            response.raise_for_status()
            with archive.open("wb") as stream:
                for block in response.iter_bytes():stream.write(block)
        content=staging/"content";content.mkdir();_extract(archive,content)
        content.rename(target)
    finally:shutil.rmtree(staging,ignore_errors=True)
    return target


def run_worker(api_url=None,token=None,worker_id=None,poll_seconds=4.0,once=False):
    api_url=(api_url or os.getenv("EVOLVE_API_URL","http://127.0.0.1:8000")).rstrip("/")
    token=token or os.getenv("EVOLVE_WORKER_TOKEN","")
    if not token:raise RuntimeError("Set EVOLVE_WORKER_TOKEN before starting a worker")
    worker_id=worker_id or os.getenv("EVOLVE_WORKER_ID",socket.gethostname())
    if api_url.startswith("http://") and httpx.URL(api_url).host not in ("127.0.0.1","localhost","::1","api"):
        logger.warning("The API address is not HTTPS, so the worker key and your data travel unprotected")
    headers={"X-Worker-Token":token};client=httpx.Client(base_url=api_url,headers=headers,timeout=httpx.Timeout(60.0,read=600.0,write=600.0))
    while True:
        try:
            response=client.post("/api/v1/worker/jobs/claim",json={"worker_id":worker_id,"capabilities":_capabilities(),"hardware":_hardware_info()})
            if response.status_code>=500:response.raise_for_status()
        except (httpx.TransportError,httpx.HTTPStatusError) as exc:
            if once:raise
            logger.warning("Cannot reach the API (%s); trying again",type(exc).__name__)
            time.sleep(poll_seconds);continue
        if response.status_code==401:raise RuntimeError("The API rejected this worker key. Create a new one under My compute worker.")
        if response.status_code==204:
            if once:return False
            time.sleep(poll_seconds);continue
        response.raise_for_status();job=response.json()
        def beat(job_id=job["job_id"]):
            client.post(f"/api/v1/worker/jobs/{job_id}/heartbeat",json={"worker_id":worker_id})
        try:
            with Heartbeat(beat):_execute_job(client,job)
        except KeyboardInterrupt:
            _report_outcome(client,job["job_id"],"cancelled")
        except Exception as exc:
            _report_outcome(client,job["job_id"],"fail",{"error":f"{type(exc).__name__}: {exc}"[:12000]})
        if once:return True


def _report_outcome(client,job_id,outcome,body=None):
    """If the API cannot be told now, the next claim marks the job as abandoned."""
    try:client.post(f"/api/v1/worker/jobs/{job_id}/{outcome}",json=body).raise_for_status()
    except httpx.HTTPError as exc:logger.warning("Could not report the job as %s: %s",outcome,type(exc).__name__)


def _capabilities():
    import torch
    return ["cpu"]+( ["cuda"] if torch.cuda.is_available() else [])

def _hardware_info():
    import platform,torch
    info={"cpu_name":platform.processor() or platform.machine(),"cuda_available":torch.cuda.is_available()}
    try:
        import psutil
        info["system_memory_bytes"]=int(psutil.virtual_memory().total)
    except ImportError:pass
    if torch.cuda.is_available():
        props=torch.cuda.get_device_properties(0)
        info.update(gpu_name=props.name,gpu_memory_bytes=int(props.total_memory),cuda_version=torch.version.cuda)
    return info


def _json_safe(value):
    """Normalize dataclass output and non-finite metrics for strict JSON APIs."""
    value=jsonable_encoder(value)
    if isinstance(value,float):return value if math.isfinite(value) else None
    if isinstance(value,dict):return {key:_json_safe(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [_json_safe(item) for item in value]
    return value


def _engine_options(config):
    """Training and search-space choices; jobs queued before these existed get the old defaults."""
    from .nas.runner import DEFAULT_LAYER_TYPES
    options=dict(learning_rate=float(config.get("learning_rate") or .001),
        optimizer=config.get("optimizer") or "adam",weight_decay=float(config.get("weight_decay") or 0),
        lr_scheduler=config.get("lr_scheduler") or "none",
        patience=int(3 if config.get("patience") is None else config["patience"]),
        horizontal_flip=bool(config.get("horizontal_flip")),
        random_crop_padding=int(config.get("random_crop_padding") or 0),
        color_jitter=float(config.get("color_jitter") or 0),
        early_pruning=bool(config.get("early_pruning")),
        kernel_options=tuple(config.get("kernel_options") or (3,)))
    if config.get("depthwise_separable"):
        options["layer_types"]=(*DEFAULT_LAYER_TYPES,"depthwise_separable")
    return options


def _execute_job(client,job):
    import json,torch
    from .nas.data import image_folder_dataset,image_folder_partitions
    from .nas.runner import run_experiment
    config=job["config"];root=Path(job["dataset_path"]).resolve() if job.get("dataset_path") else _fetch_dataset(client,job);dataset_meta=job["dataset_metadata"]
    image_size=(int(config["input_height"]),int(config["input_width"]))
    split_seed=int(config["seed"] if config.get("split_seed") is None else config["split_seed"])
    if dataset_meta.get("partitioned"):
        dataset,metadata=image_folder_partitions(root,image_size,seed=split_seed)
        split_indices=metadata.pop("split_indices")
    else:
        dataset,metadata=image_folder_dataset(root,image_size,seed=split_seed)
        split_indices=None
    metadata.update({key:value for key,value in dataset_meta.items() if key in ("dataset_fingerprint","description","partitioned")})
    metadata.pop("source",None)
    for partition in (metadata.get("official_partitions") or {}).values():partition.pop("path",None)
    external_id=job["job_id"]
    run_output=Path(os.getenv("EVOLVE_EXPERIMENT_DIR","experiments"))/"api-runs"/external_id
    artifact_root=Path(os.getenv("EVOLVE_ARTIFACT_DIR","artifacts"))/"api-runs"/external_id
    controller_path=os.getenv("EVOLVE_META_CONTROLLER_PATH") if config.get("use_meta_controller") else None
    if config.get("use_meta_controller") and not controller_path:
        raise RuntimeError("Set EVOLVE_META_CONTROLLER_PATH on the compute worker to enable learned strategy selection")
    algorithm=config["algorithm"];decision=None
    if controller_path:
        from .nas.meta_controller import MetaSearchController
        from .nas.phase3_features import extract_search_space_features
        from .nas.adaptive_selection import select_initial_strategy
        feature_config={"dataset":metadata,"architecture":{"max_genome_layers":config["max_depth"],"max_channels":config["max_channels"],"max_hidden_width":config["max_width"]},"search":{"objectives":config["objectives"]},"hardware":{"device":config["device"]}}
        features=extract_search_space_features(feature_config,metadata).to_dict()
        decision=select_initial_strategy(features,available_strategies=("genetic_algorithm","random_search","hill_climbing","simulated_annealing","nsga2"),controller=MetaSearchController.load(controller_path))
        decision["decision_features"]=features;algorithm=decision["selected_strategy"]
    def report_progress(value):
        payload={key:val for key,val in value.items() if key!="experiment_id"}
        client.post(f"/api/v1/worker/jobs/{external_id}/progress",json={"progress":_json_safe({**payload,**_gpu_stats()})}).raise_for_status()
    def report_epoch(value):
        report_progress({**value,"kind":"epoch"})
    def report_evaluation(value):
        client.post(f"/api/v1/worker/jobs/{external_id}/evaluations",json=_json_safe({"evaluation":value})).raise_for_status()
    def is_cancelled():
        response=client.get(f"/api/v1/worker/jobs/{external_id}/state");response.raise_for_status()
        return bool(response.json().get("cancel_requested"))
    engine_options=_engine_options(config)
    common_options=dict(dataset_object=dataset,dataset_metadata=metadata,dataset_split_indices=split_indices,
        dataset_name=metadata.get("name"),experiment_name=config["name"],output=run_output,artifact_root=artifact_root,
        seed=int(config["seed"]),population_size=int(config["population_size"]),generations=int(config["generations"]),
        epochs=int(config["epochs"]),batch_size=int(config["batch_size"]),device=config["device"],
        max_batches=config.get("max_batches"),
        validation_fraction=float(config.get("validation_fraction",.15)),
        test_fraction=float(config.get("test_fraction",.15)),
        stratified_split=bool(config.get("stratified_split",True)),
        constraints=config.get("constraints") or {},
        evaluation_budget=int(config["evaluation_budget"]),algorithm=algorithm,objectives=config["objectives"],
        input_shape=(3,*image_size),num_classes=int(metadata["num_classes"]),max_depth=int(config["max_depth"]),
        max_channels=int(config["max_channels"]),max_width=int(config["max_width"]),
        explain=bool(config.get("explain",True)),split_seed=split_seed,
        compare_baseline=bool(config.get("compare_baseline")),final_retrain_epochs=int(config.get("final_retrain_epochs") or 0),
        strategy_decision=decision,progress_callback=report_progress,cancellation_check=is_cancelled,
        architecture_memory_path=os.getenv("EVOLVE_ARCHITECTURE_MEMORY"),
        memory_reuse_ratio=float(config.get("memory_reuse_ratio",0)),
        surrogate_model_path=os.getenv("EVOLVE_SURROGATE_MODEL_PATH") if config.get("surrogate_candidate_pool_size") else None,
        surrogate_candidate_pool_size=int(config.get("surrogate_candidate_pool_size",0)),
        robustness_config=({"enabled":True,"severities":[.2,.5]} if config.get("phase4_robustness") else None),
        calibration_config=({"enabled":True} if config.get("phase4_calibration") else None))
    common_options.update(engine_options)
    common_options.update(epoch_callback=report_epoch,evaluation_callback=report_evaluation)
    if config.get("resume_from") and not config.get("adaptive_search"):
        resumed=_resumable(job.get("resume_evaluations"),config["resume_from"])
        # A fresh derived seed explores new designs; the data split stays the same.
        common_options.update(resumed_evaluations=resumed,search_seed=int(config["seed"])+1000)
    if config.get("adaptive_search"):
        if not controller_path:raise RuntimeError("Adaptive search requires EVOLVE_META_CONTROLLER_PATH on the compute worker")
        from .nas.meta_controller import MetaSearchController
        from .nas.phase3_adaptive import run_adaptive_experiment
        controller=MetaSearchController.load(controller_path)
        classes=metadata["classes"]
        problem={"problem_id":external_id,"dataset":{"path":str(root),"name":metadata.get("name",root.name),
            "class_names":classes,"input_shape":[3,*image_size]},
            "search_space":{"max_depth":config["max_depth"],"max_channels":config["max_channels"],
                "max_width":config["max_width"],"min_conv":1,"max_conv":3,
                "channel_options":[8,16,32,64],"layer_types":["conv2d","maxpool2d","linear"],
                "min_depth":2,"hidden_width_options":[16,32,64],"kernel_options":[3],
                "activation_options":["relu","gelu"],"dropout_rates":[0.0,0.2]},
            "objectives":config["objectives"],"algorithms":["genetic_algorithm","random_search",
                "hill_climbing","simulated_annealing","nsga2"],
            "training":{"epochs":config["epochs"],"batch_size":config["batch_size"],"max_batches":config.get("max_batches"),
                "validation_fraction":config.get("validation_fraction",.15),"test_fraction":config.get("test_fraction",.15)},
            "split":{"validation_fraction":config.get("validation_fraction",.15),"test_fraction":config.get("test_fraction",.15),"seed":config["seed"]},
            "constraints":config.get("constraints",{}),
            "hardware":{"device":config["device"]}}
        adaptive_options={"input_shape":(3,*image_size),"num_classes":int(metadata["num_classes"]),
            "max_depth":int(config["max_depth"]),"max_channels":int(config["max_channels"]),
            "max_width":int(config["max_width"]),"objectives":config["objectives"],
            "validation_fraction":float(config.get("validation_fraction",.15)),
            "test_fraction":float(config.get("test_fraction",.15)),
            "stratified_split":bool(config.get("stratified_split",True)),
            "constraints":config.get("constraints") or {},
            "architecture_memory_path":os.getenv("EVOLVE_ARCHITECTURE_MEMORY"),
            "memory_reuse_ratio":float(config.get("memory_reuse_ratio",0)),
            "explain":bool(config.get("explain",True)),"split_seed":split_seed,
            "surrogate_model_path":os.getenv("EVOLVE_SURROGATE_MODEL_PATH") if config.get("surrogate_candidate_pool_size") else None,
            "surrogate_candidate_pool_size":int(config.get("surrogate_candidate_pool_size",0)),
            "robustness_config":({"enabled":True,"severities":[.2,.5]} if config.get("phase4_robustness") else None),
            "calibration_config":({"enabled":True} if config.get("phase4_calibration") else None),
            "epoch_callback":report_epoch,"evaluation_callback":report_evaluation,
            **engine_options}
        result=run_adaptive_experiment(problem,controller,output=run_output,seed=int(config["seed"]),
            evaluation_budget=int(config["evaluation_budget"]),dataset_object=dataset,dataset_metadata=metadata,
            dataset_split_indices=split_indices,runner_options=adaptive_options,
            progress_callback=report_progress,cancellation_check=is_cancelled)
        if result.get("status")=="completed" and result.get("final_test_metrics"):
            result["final_test_metrics"]["selected_strategy_protocol"]="adaptive"
    else:
        result=run_experiment(**common_options)
    if result.get("status")!="completed":raise RuntimeError("NAS engine did not complete the experiment")
    if config.get("resume_from"):result["resumed_from"]=config["resume_from"]
    local_artifact=Path(result["artifact_dir"]);best_id=result["best_architecture_id"]
    manifest={}
    files_to_upload=[("best_checkpoint",result.get("exported_checkpoint") or f"{best_id}.pt"),("best_architecture","best_architecture.json")]
    onnx_status="not_attempted"
    try:
        import json
        from .nas.builder import build_model
        from .nas.genome import Genome
        genome=Genome.from_dict(json.loads((local_artifact/"best_architecture.json").read_text(encoding="utf-8")))
        model=build_model(genome).cpu().eval()
        state=torch.load(local_artifact/(result.get("exported_checkpoint") or f"{best_id}.pt"),map_location="cpu",weights_only=False)
        model.load_state_dict(state.get("state_dict",state))
        onnx_path=local_artifact/"best_model.onnx"
        torch.onnx.export(model,torch.zeros((1,3,*image_size)),str(onnx_path),opset_version=17,
            input_names=["images"],output_names=["logits"],dynamic_axes={"images":{0:"batch"},"logits":{0:"batch"}},dynamo=False)
        files_to_upload.append(("best_onnx",onnx_path.name));onnx_status="exported"
    except ImportError as exc:
        onnx_status=f"unavailable: {exc.name or 'onnx exporter dependency'}"
    except Exception as exc:
        onnx_status=f"failed: {type(exc).__name__}: {exc}"
    result["onnx_export_status"]=onnx_status
    for key,filename in files_to_upload:
        source=local_artifact/filename
        if not source.is_file():continue
        with source.open("rb") as stream:
            uploaded=client.post(f"/api/v1/worker/jobs/{external_id}/artifacts/{filename}",files={"file":(filename,stream,"application/octet-stream")})
        uploaded.raise_for_status();manifest[key]=uploaded.json()["uri"]
    review=result.get("review") or {}
    if review.get("generated"):
        for filename in review.get("files",[]):
            with (local_artifact/"review"/filename).open("rb") as stream:
                client.post(f"/api/v1/worker/jobs/{external_id}/artifacts/{filename}",
                    files={"file":(filename,stream,"application/octet-stream")}).raise_for_status()
    # Local worker paths are not valid on the API host and must not leak into API records.
    for item in result.get("evaluations",[]):
        metrics=item.get("metrics") or {}
        if "checkpoint_path" in metrics:metrics["checkpoint_path"]=None
    result["artifacts"]=manifest;result["local_artifacts_available_on_worker"]=False
    result["artifact_dir"]=None
    client.post(f"/api/v1/worker/jobs/{external_id}/complete",json=_json_safe({"result":result})).raise_for_status()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--api-url");parser.add_argument("--worker-id");parser.add_argument("--poll-seconds",type=float,default=4);parser.add_argument("--once",action="store_true")
    args=parser.parse_args();run_worker(args.api_url,worker_id=args.worker_id,poll_seconds=args.poll_seconds,once=args.once)
