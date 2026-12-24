"""EVOLVE-NET HTTP API. NAS execution stays in the existing engine/worker."""
from __future__ import annotations
import hashlib
import math
import os, uuid, shutil
import io, json, zipfile
from datetime import timedelta, timezone
from statistics import median
from pathlib import Path
from fastapi import BackgroundTasks, Depends, FastAPI, File, Header, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import select, text, update
from sqlalchemy.orm import Session
from ..database import get_session
from ..db_models import ArchitectureRecord, DatasetRecord, ExperimentGroup, ExperimentRecord, WorkerRecord, WorkerToken, utcnow
from ..nas.dataset_audit import inspect_image_folder
from ..nas.objectives import resolve_objectives
from .schemas import CompletionPayload, DatasetRegister, DatasetRename, ExperimentCreate, ExperimentGroupCreate, ExperimentAnnotation, EvaluationUpdate, FailurePayload, ProgressUpdate, WorkerClaim, WorkerHeartbeat, WorkerTokenCreate
from ..nas.dataset_upload import compact_dataset_metadata, store_uploaded_zip
from ..nas.bundle import runtime_files
from .security import current_user
from .workers import (LOCAL_IDENTITIES, MAX_TOKENS, dataset_key, hash_token, identify_worker, job_filter, new_token,
    record_id, serves, shared_serves_everyone, zip_dataset)
from starlette.background import BackgroundTask
from .notify import send_run_email
from .evidence import compare_strategies
from .groups import aggregate, rollup, run_measurements

app=FastAPI(title="EVOLVE-NET API",version="1.0.0",description="Experiment management and research analytics. Searches run on compute workers.")
origins=[v.strip() for v in os.getenv("EVOLVE_CORS_ORIGINS","http://localhost:5173,http://127.0.0.1:5173").split(",") if v.strip()]
app.add_middleware(CORSMiddleware,allow_origins=origins,allow_credentials=True,allow_methods=["GET","POST","PUT","PATCH","DELETE","OPTIONS"],allow_headers=["Authorization","Content-Type","X-Worker-Token"])
P="/api/v1"
WORKER_OFFLINE_SECONDS=20
# A live worker reports every few seconds, so this much silence means the job was abandoned.
ABANDONED_JOB_SECONDS=60
ACTIVE=("running","cancel_requested")

def uid(user): return user["sub"]
def dataset_root(): return Path(os.getenv("EVOLVE_DATASET_ROOT","datasets")).resolve()
def redact_private_paths(value):
    if isinstance(value,dict):return {key:redact_private_paths(item) for key,item in value.items() if key not in {"path","source","dataset_path"} and not key.endswith("_path")}
    if isinstance(value,list):return [redact_private_paths(item) for item in value]
    return value
def safe_dataset_path(raw):
    root=dataset_root();path=Path(raw)
    if not path.is_absolute():path=root/path
    path=path.resolve()
    if path!=root and root not in path.parents:raise HTTPException(400,detail="Dataset path must stay under EVOLVE_DATASET_ROOT")
    if not path.is_dir():raise HTTPException(404,detail="Dataset folder not found")
    return path
def dataset_json(row):
    metadata=redact_private_paths(row.metadata_json or {})
    return {"id":row.id,"name":row.name,"metadata":metadata,"created_at":row.created_at}
def user_dataset_root():return Path(os.getenv("EVOLVE_USER_DATASET_ROOT",str(Path(os.getenv("EVOLVE_ARTIFACT_DIR","artifacts")).resolve().parent/"user-datasets"))).resolve()
def experiment_json(row,full=False):
    error=row.error
    dataset_path=(row.config_json or {}).get("dataset_path")
    if error and dataset_path:error=error.replace(str(dataset_path),"<dataset>")
    result={"id":row.id,"name":row.name,"dataset_id":row.dataset_id,"algorithm":row.algorithm,"status":row.status,"config":redact_private_paths(row.config_json or {}),"progress":row.progress_json,"error":error,"cancel_requested":bool(row.cancel_requested),"group_id":row.group_id,"notes":row.notes or "","tags":row.tags_json or [],"resumable_evaluations":len(resumable(row)),"created_at":row.created_at,"updated_at":row.updated_at}
    if full:
        public=redact_private_paths(row.result_json or {})
        if public.get("artifacts"):
            public["artifacts"]={key:Path(value).name if isinstance(value,str) else value for key,value in public["artifacts"].items()}
        result["result"]=public
    elif row.result_json:
        stored=redact_private_paths(row.result_json or {})
        result["result"]={key:stored.get(key) for key in ("best_architecture_id","best_validation_accuracy","dataset","hardware","initial_strategy_decision","strategy_history","transitions","convergence_history") if key in stored}
        result["result"]["evaluation_count"]=len(stored.get("evaluations",[]))
        result["result"]["search_doctor_diagnostics"]=(stored.get("search_doctor_diagnostics") or [])[:50]
        result["result"]["final_test_metrics"]=stored.get("final_test_metrics")
    return result
def resumable(row):
    """Finished candidates of a stopped run that a retry can reuse."""
    if row.status not in {"failed","cancelled"} or (row.config_json or {}).get("adaptive_search"):return []
    return [item for item in (row.partial_evaluations_json or []) if item.get("status")=="completed" and item.get("genome") and item.get("metrics")]
def seconds_since(moment):
    if moment.tzinfo is None:moment=moment.replace(tzinfo=timezone.utc)
    return (utcnow()-moment).total_seconds()
def record_worker(session,identity,worker_id,hardware=None,capabilities=None):
    key=record_id(identity,worker_id);worker=session.get(WorkerRecord,key)
    if worker is None:
        worker=WorkerRecord(id=key,hardware_json={},capabilities_json=[]);session.add(worker)
    worker.owner_id=identity["owner"]
    if hardware is not None:worker.hardware_json=hardware
    if capabilities is not None:worker.capabilities_json=capabilities
    worker.last_seen=utcnow()
def worker_summary(session,user_id):
    """Only workers that would run this user's jobs."""
    visible=WorkerRecord.owner_id==user_id
    if user_id in LOCAL_IDENTITIES or shared_serves_everyone():visible=visible|WorkerRecord.owner_id.is_(None)
    workers=session.scalars(select(WorkerRecord).where(visible).order_by(WorkerRecord.last_seen.desc()).limit(100)).all()
    online=[item for item in workers if seconds_since(item.last_seen)<=WORKER_OFFLINE_SECONDS]
    latest=workers[0] if workers else None
    return {"hardware":latest.hardware_json if latest else {},"online":bool(online),"online_count":len(online),
        "last_seen":latest.last_seen.isoformat() if latest else None,
        "seconds_since_seen":round(seconds_since(latest.last_seen)) if latest else None}
def owned(session,ident,user):
    row=session.get(ExperimentRecord,ident)
    if row is None or row.owner_id!=uid(user):raise HTTPException(404,detail="Experiment not found")
    return row
def worker_auth(x_worker_token:str|None=Header(default=None,alias="X-Worker-Token"),session:Session=Depends(get_session)):
    identity=identify_worker(x_worker_token,session);session.commit();return identity

@app.get("/health")
def health():return {"status":"ok","service":"evolve-net-api","version":app.version}
@app.get("/ready")
def ready(session:Session=Depends(get_session)):
    try:session.execute(text("SELECT 1"))
    except Exception as exc:raise HTTPException(503,detail=f"Database is not ready: {type(exc).__name__}")
    return {"status":"ready","database":"connected"}
@app.get(P+"/config")
def config(session:Session=Depends(get_session),user=Depends(current_user)):
    worker=worker_summary(session,uid(user))
    return {"schema_version":"evolve-config-1.1","auth_method":user["auth_method"],"algorithms":["random_search","genetic_algorithm","hill_climbing","simulated_annealing","nsga2"],"objectives":["accuracy","loss","latency","model_size","memory","flops","robustness"],"devices":["auto","cpu","cuda"],"compute_worker":worker}

def token_json(row):
    return {"id":row.id,"name":row.name,"created_at":row.created_at,"last_used_at":row.last_used_at}
@app.get(P+"/worker-tokens")
def list_worker_tokens(session:Session=Depends(get_session),user=Depends(current_user)):
    rows=session.scalars(select(WorkerToken).where(WorkerToken.owner_id==uid(user)).order_by(WorkerToken.created_at.desc())).all()
    return {"items":[token_json(row) for row in rows]}
@app.post(P+"/worker-tokens",status_code=201)
def create_worker_token(body:WorkerTokenCreate,session:Session=Depends(get_session),user=Depends(current_user)):
    existing=session.scalars(select(WorkerToken.id).where(WorkerToken.owner_id==uid(user))).all()
    if len(existing)>=MAX_TOKENS:raise HTTPException(409,detail=f"You already have {MAX_TOKENS} worker keys. Remove one first.")
    token=new_token()
    row=WorkerToken(owner_id=uid(user),name=body.name,token_hash=hash_token(token))
    session.add(row);session.commit();session.refresh(row)
    # The only time the key itself is ever returned.
    return {**token_json(row),"token":token}
@app.delete(P+"/worker-tokens/{token_id}",status_code=204)
def delete_worker_token(token_id:str,session:Session=Depends(get_session),user=Depends(current_user)):
    row=session.get(WorkerToken,token_id)
    if row is None or row.owner_id!=uid(user):raise HTTPException(404,detail="Worker key not found")
    session.delete(row);session.commit();return Response(status_code=204)

@app.get(P+"/datasets")
def list_datasets(session:Session=Depends(get_session),user=Depends(current_user)):
    rows=session.scalars(select(DatasetRecord).where(DatasetRecord.owner_id==uid(user)).order_by(DatasetRecord.created_at.desc())).all()
    return {"items":[dataset_json(row) for row in rows]}
@app.post(P+"/datasets/inspect")
def inspect_dataset(body:DatasetRegister,user=Depends(current_user)):
    try:
        report=inspect_image_folder(safe_dataset_path(body.path));return redact_private_paths(compact_dataset_metadata(report))
    except ValueError as exc:raise HTTPException(422,detail=str(exc))
@app.post(P+"/datasets",status_code=201)
def register_dataset(body:DatasetRegister,session:Session=Depends(get_session),user=Depends(current_user)):
    root=safe_dataset_path(body.path)
    try:metadata=inspect_image_folder(root)
    except ValueError as exc:raise HTTPException(422,detail=str(exc))
    if metadata["validation_status"]!="valid":raise HTTPException(422,detail={"message":"Dataset failed validation","report":redact_private_paths(compact_dataset_metadata(metadata))})
    row=DatasetRecord(owner_id=uid(user),name=body.name,path=str(root),metadata_json={**metadata,"description":body.description or metadata.get("description")})
    session.add(row);session.commit();session.refresh(row);return dataset_json(row)
@app.post(P+"/datasets/upload",status_code=201)
def upload_dataset(name:str=Query(min_length=1,max_length=200),file:UploadFile=File(...),session:Session=Depends(get_session),user=Depends(current_user)):
    name=name.strip()
    if not name:raise HTTPException(422,detail="Dataset name cannot be empty")
    if not file.filename or Path(file.filename).suffix.lower()!=".zip":raise HTTPException(415,detail="Choose a ZIP archive containing an image-folder classification dataset")
    try:
        path,metadata,size=store_uploaded_zip(file.file,uid(user),name,user_dataset_root())
    except ValueError as exc:raise HTTPException(422,detail=redact_private_paths(exc.args[0]) if exc.args else "Dataset upload validation failed")
    except OSError as exc:raise HTTPException(507,detail=f"Dataset storage failed: {type(exc).__name__}")
    row=DatasetRecord(owner_id=uid(user),name=name,path=str(path),metadata_json={**metadata,"description":"Uploaded image-folder classification dataset","storage":"private_upload","upload_size_bytes":size,"processing_status":"ready"})
    try:
        session.add(row);session.commit();session.refresh(row)
    except Exception:
        session.rollback();shutil.rmtree(path.parent,ignore_errors=True);raise
    return dataset_json(row)
@app.post(P+"/datasets/sample")
def sample_dataset(session:Session=Depends(get_session),user=Depends(current_user)):
    """Create the built-in shapes dataset once per user, through the same checks as an upload."""
    from ..nas.sample_dataset import sample_zip
    for row in session.scalars(select(DatasetRecord).where(DatasetRecord.owner_id==uid(user))).all():
        if (row.metadata_json or {}).get("sample") and Path(row.path).is_dir():return dataset_json(row)
    name="Sample shapes"
    try:path,metadata,size=store_uploaded_zip(sample_zip(),uid(user),name,user_dataset_root())
    except ValueError as exc:raise HTTPException(422,detail=redact_private_paths(exc.args[0]) if exc.args else "Sample dataset could not be created")
    except OSError as exc:raise HTTPException(507,detail=f"Dataset storage failed: {type(exc).__name__}")
    row=DatasetRecord(owner_id=uid(user),name=name,path=str(path),metadata_json={**metadata,"description":"Built-in practice images: circles, crosses, squares and triangles","storage":"private_upload","upload_size_bytes":size,"processing_status":"ready","sample":True})
    session.add(row);session.commit();session.refresh(row);return dataset_json(row)
@app.get(P+"/datasets/{dataset_id}")
def get_dataset(dataset_id:str,session:Session=Depends(get_session),user=Depends(current_user)):
    row=session.get(DatasetRecord,dataset_id)
    if row is None or row.owner_id!=uid(user):raise HTTPException(404,detail="Dataset not found")
    return dataset_json(row)
@app.put(P+"/datasets/{dataset_id}")
def rename_dataset(dataset_id:str,body:DatasetRename,session:Session=Depends(get_session),user=Depends(current_user)):
    row=session.get(DatasetRecord,dataset_id)
    if row is None or row.owner_id!=uid(user):raise HTTPException(404,detail="Dataset not found")
    row.name=body.name;session.commit();session.refresh(row);return dataset_json(row)
@app.delete(P+"/datasets/{dataset_id}",status_code=204)
def delete_dataset(dataset_id:str,session:Session=Depends(get_session),user=Depends(current_user)):
    row=session.get(DatasetRecord,dataset_id)
    if row is None or row.owner_id!=uid(user):raise HTTPException(404,detail="Dataset not found")
    experiments=session.scalars(select(ExperimentRecord).where(ExperimentRecord.dataset_id==dataset_id)).all()
    if experiments:raise HTTPException(409,detail="This dataset is linked to saved experiments and cannot be deleted")
    stored=Path(row.path).resolve();upload_root=user_dataset_root()
    if row.metadata_json.get("storage")=="private_upload":
        if upload_root not in stored.parents:raise HTTPException(409,detail="Dataset storage path is outside the managed upload area")
        shutil.rmtree(stored.parent,ignore_errors=True)
    session.delete(row);session.commit();return Response(status_code=204)

def new_experiment(body,session,user):
    """Validate a request and build its (unsaved) queued record."""
    dataset=session.get(DatasetRecord,body.dataset_id)
    if dataset is None or dataset.owner_id!=uid(user):raise HTTPException(404,detail="Dataset not found")
    try:resolve_objectives(body.objectives)
    except ValueError as exc:raise HTTPException(422,detail=str(exc))
    if body.algorithm!="nsga2" and len(body.objectives)>1:raise HTTPException(422,detail="Multiple objectives require NSGA-II")
    if "robustness" in body.objectives and not body.phase4_robustness:raise HTTPException(422,detail="Enable robustness evaluation to optimize robustness")
    cuda_memory_requested="memory" in body.objectives or "peak_cuda_memory_allocated_bytes" in body.constraints
    if cuda_memory_requested and body.device!="cuda":raise HTTPException(422,detail="CUDA memory objective or limit requires CUDA execution to avoid unavailable measurements")
    if not dataset.metadata_json.get("partitioned"):
        active_splits=1+int(body.validation_fraction>0)+int(body.test_fraction>0)
        small={name:count for name,count in (dataset.metadata_json.get("class_counts") or {}).items() if count<active_splits}
        if small:raise HTTPException(422,detail={"message":f"Each class needs at least {active_splits} images for the selected data split","classes":small})
    if body.population_size>body.evaluation_budget:raise HTTPException(422,detail="Population size cannot exceed evaluation budget")
    if body.memory_reuse_ratio and not os.getenv("EVOLVE_ARCHITECTURE_MEMORY"):raise HTTPException(422,detail="EVOLVE_ARCHITECTURE_MEMORY must be configured for memory reuse")
    row=ExperimentRecord(id=str(uuid.uuid4()),owner_id=uid(user),dataset_id=dataset.id,name=body.name,algorithm=body.algorithm,status="queued",config_json={**body.model_dump(),"dataset_path":dataset.path},progress_json={"evaluations_completed":0,"evaluation_budget":body.evaluation_budget,"message":"Waiting for a compute worker"})
    return row
@app.post(P+"/experiments",status_code=202)
def create_experiment(body:ExperimentCreate,session:Session=Depends(get_session),user=Depends(current_user)):
    row=new_experiment(body,session,user)
    row.notify_email=user.get("email")
    session.add(row);session.commit();session.refresh(row);return experiment_json(row)
def owned_group(session,ident,user):
    group=session.get(ExperimentGroup,ident)
    if group is None or group.owner_id!=uid(user):raise HTTPException(404,detail="Experiment group not found")
    return group
def group_json(session,group):
    rows=session.scalars(select(ExperimentRecord).where(ExperimentRecord.group_id==group.id,ExperimentRecord.owner_id==group.owner_id)).all()
    runs=sorted(({"experiment_id":row.id,"seed":(row.config_json or {}).get("seed"),"status":row.status,
        **(run_measurements(row.result_json) if row.status=="completed" else {})} for row in rows),key=lambda run:group.seeds_json.index(run["seed"]) if run["seed"] in group.seeds_json else 0)
    completed=[run for run in runs if run["status"]=="completed"]
    return {"id":group.id,"name":group.name,"seeds":group.seeds_json,"split_seed":group.base_config_json.get("split_seed"),
        "config":redact_private_paths(group.base_config_json),"created_at":group.created_at,
        "status":rollup([run["status"] for run in runs]) if runs else "failed",
        "completed_count":len(completed),"run_count":len(runs),"runs":runs,"aggregates":aggregate(completed)}
@app.post(P+"/experiment-groups",status_code=202)
def create_group(body:ExperimentGroupCreate,session:Session=Depends(get_session),user=Depends(current_user)):
    split_seed=body.config.seed if body.config.split_seed is None else body.config.split_seed
    base=body.config.model_copy(update={"split_seed":split_seed})
    group=ExperimentGroup(id=str(uuid.uuid4()),owner_id=uid(user),name=base.name,base_config_json=base.model_dump(),seeds_json=list(body.seeds))
    rows=[]
    for seed in body.seeds:
        row=new_experiment(base.model_copy(update={"seed":seed,"name":f"{base.name[:180]} (seed {seed})"}),session,user)
        row.group_id=group.id;row.notify_email=user.get("email");rows.append(row)
    session.add(group);session.add_all(rows);session.commit();session.refresh(group)
    return group_json(session,group)
@app.get(P+"/experiment-groups")
def list_groups(session:Session=Depends(get_session),user=Depends(current_user)):
    groups=session.scalars(select(ExperimentGroup).where(ExperimentGroup.owner_id==uid(user)).order_by(ExperimentGroup.created_at.desc()).limit(50)).all()
    return {"items":[group_json(session,group) for group in groups]}
@app.get(P+"/experiment-groups/{group_id}")
def get_group(group_id:str,session:Session=Depends(get_session),user=Depends(current_user)):
    return group_json(session,owned_group(session,group_id,user))
@app.post(P+"/experiment-groups/{group_id}/cancel")
def cancel_group(group_id:str,session:Session=Depends(get_session),user=Depends(current_user)):
    group=owned_group(session,group_id,user)
    for row in session.scalars(select(ExperimentRecord).where(ExperimentRecord.group_id==group.id,ExperimentRecord.owner_id==group.owner_id)).all():
        if row.status=="queued":row.status="cancelled"
        elif row.status=="running":row.cancel_requested=1;row.status="cancel_requested"
        row.updated_at=utcnow()
    session.commit();return group_json(session,group)
def dataset_change_warning(row,dataset):
    """Compare the fingerprint recorded by a run with the files on disk now."""
    recorded=((row.result_json or {}).get("dataset") or {}).get("dataset_fingerprint") or (dataset.metadata_json or {}).get("dataset_fingerprint")
    if not recorded:return None
    try:current=inspect_image_folder(Path(dataset.path)).get("dataset_fingerprint")
    except Exception:return "The dataset files could not be read, so it is not possible to confirm they are unchanged."
    return None if current==recorded else "The dataset has changed since this run, so results may differ."
@app.post(P+"/experiments/{experiment_id}/rerun",status_code=202)
def rerun_experiment(experiment_id:str,confirm:bool=False,session:Session=Depends(get_session),user=Depends(current_user)):
    original=owned(session,experiment_id,user)
    dataset=session.get(DatasetRecord,original.dataset_id)
    if dataset is None or dataset.owner_id!=uid(user):raise HTTPException(404,detail="The dataset used by this run no longer exists")
    warning=dataset_change_warning(original,dataset)
    if warning and not confirm:raise HTTPException(409,detail=warning)
    config=dict(original.config_json);config["rerun_of"]=original.id;config.pop("retry_of",None);config.pop("resume_from",None)
    row=ExperimentRecord(id=str(uuid.uuid4()),owner_id=original.owner_id,dataset_id=original.dataset_id,
        name=f"{original.name[:190]} (re-run)",algorithm=original.config_json.get("algorithm",original.algorithm),status="queued",config_json=config,
        progress_json={"evaluations_completed":0,"evaluation_budget":config.get("evaluation_budget"),"message":"Re-run queued"})
    session.add(row);session.commit();session.refresh(row);return experiment_json(row)
@app.get(P+"/experiments")
def list_experiments(status:str|None=None,limit:int=Query(50,ge=1,le=200),offset:int=Query(0,ge=0),session:Session=Depends(get_session),user=Depends(current_user)):
    stmt=select(ExperimentRecord).where(ExperimentRecord.owner_id==uid(user))
    if status:stmt=stmt.where(ExperimentRecord.status==status)
    rows=session.scalars(stmt.order_by(ExperimentRecord.created_at.desc()).offset(offset).limit(limit)).all()
    return {"items":[experiment_json(row) for row in rows],"limit":limit,"offset":offset}
@app.get(P+"/experiments/{experiment_id}")
def get_experiment(experiment_id:str,session:Session=Depends(get_session),user=Depends(current_user)):
    return experiment_json(owned(session,experiment_id,user),True)
@app.post(P+"/experiments/{experiment_id}/cancel")
def cancel_experiment(experiment_id:str,session:Session=Depends(get_session),user=Depends(current_user)):
    row=owned(session,experiment_id,user)
    if row.status=="queued":row.status="cancelled"
    elif row.status=="running":row.cancel_requested=1;row.status="cancel_requested"
    row.updated_at=utcnow();session.commit();session.refresh(row);return experiment_json(row)

@app.post(P+"/experiments/{experiment_id}/retry",status_code=202)
def retry_experiment(experiment_id:str,resume:bool=True,session:Session=Depends(get_session),user=Depends(current_user)):
    original=owned(session,experiment_id,user)
    if original.status not in {"failed","cancelled"}:raise HTTPException(409,detail="Only failed or cancelled experiments can be retried")
    config=dict(original.config_json);config["retry_of"]=original.id;config.pop("resume_from",None)
    reusable=resumable(original) if resume else []
    if reusable:config["resume_from"]=original.id
    row=ExperimentRecord(id=str(uuid.uuid4()),owner_id=original.owner_id,dataset_id=original.dataset_id,
        name=f"{original.name} (retry)",algorithm=original.algorithm,status="queued",config_json=config,
        progress_json={"evaluations_completed":0,"evaluation_budget":config.get("evaluation_budget"),"message":f"Retry queued, continuing from {len(reusable)} finished candidates" if reusable else "Retry queued"},
        notify_email=original.notify_email,tags_json=original.tags_json,partial_evaluations_json=list(reusable) or None)
    session.add(row);session.commit();session.refresh(row);return experiment_json(row)

@app.patch(P+"/experiments/{experiment_id}")
def annotate_experiment(experiment_id:str,body:ExperimentAnnotation,session:Session=Depends(get_session),user=Depends(current_user)):
    row=owned(session,experiment_id,user)
    if body.notes is not None:row.notes=body.notes
    if body.tags is not None:row.tags_json=body.tags
    session.commit();session.refresh(row);return experiment_json(row)

@app.get(P+"/experiments/{experiment_id}/architectures")
def list_architectures(experiment_id:str,session:Session=Depends(get_session),user=Depends(current_user)):
    owned(session,experiment_id,user);rows=session.scalars(select(ArchitectureRecord).where(ArchitectureRecord.experiment_id==experiment_id)).all()
    return {"items":[{"architecture_id":r.id,"genome":r.genome_json,"metrics":r.metrics_json,"status":r.status,"generation":r.generation,"lineage":r.lineage_json} for r in rows]}
@app.get(P+"/architectures")
def list_owned_architectures(pareto_only:bool=False,limit:int=Query(500,ge=1,le=5000),session:Session=Depends(get_session),user=Depends(current_user)):
    experiments=session.scalars(select(ExperimentRecord).where(ExperimentRecord.owner_id==uid(user)).order_by(ExperimentRecord.created_at.desc()).limit(200)).all()
    allowed={row.id:row for row in experiments};pareto={}
    if pareto_only:
        allowed={ident:row for ident,row in allowed.items() if row.status=="completed"}
        pareto={ident:set((row.result_json or {}).get("observed_pareto_front",[])) for ident,row in allowed.items()}
    if not allowed:return {"items":[]}
    rows=session.scalars(select(ArchitectureRecord).where(ArchitectureRecord.experiment_id.in_(allowed)).order_by(ArchitectureRecord.created_at.desc()).limit(limit)).all()
    items=[]
    for row in rows:
        experiment=allowed[row.experiment_id];architecture_id=row.id.split(":",1)[-1]
        if pareto_only and architecture_id not in pareto.get(row.experiment_id,set()):continue
        items.append({"architecture_id":architecture_id,"experiment_id":row.experiment_id,"experiment":experiment.name,"experiment_name":experiment.name,"algorithm":experiment.algorithm,"genome":row.genome_json,"metrics":row.metrics_json,"status":row.status,"generation":row.generation,"lineage":row.lineage_json})
    return {"items":items}
@app.get(P+"/experiments/{experiment_id}/pareto")
def pareto_front(experiment_id:str,session:Session=Depends(get_session),user=Depends(current_user)):
    row=owned(session,experiment_id,user);result=row.result_json or {};ids=set(result.get("observed_pareto_front",[]))
    return {"items":[item for item in result.get("evaluations",[]) if item.get("architecture_id") in ids],"objectives":(row.config_json or {}).get("objectives",[])}
@app.get(P+"/analytics/summary")
def analytics_summary(session:Session=Depends(get_session),user=Depends(current_user)):
    rows=session.scalars(select(ExperimentRecord).where(ExperimentRecord.owner_id==uid(user))).all()
    counts={state:sum(row.status==state for row in rows) for state in ("queued","running","cancel_requested","completed","failed","cancelled")}
    values=[]
    for row in rows:
        accuracy=((row.result_json or {}).get("final_test_metrics") or {}).get("accuracy")
        if isinstance(accuracy,(int,float)):values.append({"experiment_id":row.id,"name":row.name,"algorithm":row.algorithm,"test_accuracy":accuracy})
    grouped={}
    for item in values:grouped.setdefault(item["algorithm"],[]).append(item["test_accuracy"])
    return {"counts":counts,"total":len(rows),"best_results":sorted(values,key=lambda x:x["test_accuracy"],reverse=True)[:10],"algorithm_comparison":{key:{"count":len(v),"mean_test_accuracy":sum(v)/len(v)} for key,v in grouped.items()}}

@app.get(P+"/analytics/strategy-comparison")
def strategy_comparison(dataset_id:str,session:Session=Depends(get_session),user=Depends(current_user)):
    dataset=session.get(DatasetRecord,dataset_id)
    if dataset is None or dataset.owner_id!=uid(user):raise HTTPException(404,detail="Dataset not found")
    rows=session.scalars(select(ExperimentRecord).where(ExperimentRecord.owner_id==uid(user),ExperimentRecord.dataset_id==dataset_id,
        ExperimentRecord.status=="completed").order_by(ExperimentRecord.created_at.desc()).limit(500)).all()
    runs=[]
    for row in rows:
        accuracy=((row.result_json or {}).get("final_test_metrics") or {}).get("accuracy")
        config=row.config_json or {}
        if isinstance(accuracy,(int,float)):
            runs.append({"id":row.id,"algorithm":row.algorithm,"config":config,"seed":config.get("seed"),"test_accuracy":accuracy})
    return {"dataset_id":dataset_id,"run_count":len(runs),**compare_strategies(runs)}

@app.get(P+"/analytics/timing")
def evaluation_timing(dataset_id:str,device:str="auto",session:Session=Depends(get_session),user=Depends(current_user)):
    """Median measured evaluation cost from the caller's own completed runs, per pixel, image and epoch."""
    dataset=session.get(DatasetRecord,dataset_id)
    if dataset is None or dataset.owner_id!=uid(user):raise HTTPException(404,detail="Dataset not found")
    rows=session.scalars(select(ExperimentRecord).where(ExperimentRecord.owner_id==uid(user),ExperimentRecord.status=="completed").order_by(ExperimentRecord.created_at.desc()).limit(50)).all()
    same=[row for row in rows if row.dataset_id==dataset_id]
    for scope,group in (("dataset",same),("account",rows)):
        rates,runs,hardware=[],set(),None
        for row in group:
            for rate,used in _evaluation_rates(row,device):
                rates.append(rate);runs.add(row.id);hardware=hardware or used
        if rates:return {"seconds_per_pixel_image_epoch":median(rates),"based_on_runs":len(runs),"scope":scope,"hardware":hardware}
    return {"seconds_per_pixel_image_epoch":None,"based_on_runs":0,"scope":"none","hardware":None}
def _evaluation_rates(row,device):
    config=row.config_json or {};result=row.result_json or {};split=(result.get("dataset") or {}).get("split") or {}
    cap=config.get("max_batches");size=config.get("batch_size") or 0
    images=sum(min(split.get(part) or 0,cap*size) if cap else (split.get(part) or 0) for part in ("train","validation"))
    pixels=(config.get("input_height") or 0)*(config.get("input_width") or 0)
    if not images or not pixels:return
    for item in result.get("evaluations",[]):
        metrics=item.get("metrics") or {}
        seconds=metrics.get("evaluation_duration_seconds") or metrics.get("training_seconds")
        epochs=len(metrics.get("training_history") or metrics.get("history") or []) or config.get("epochs")
        if item.get("status")!="completed" or not seconds or not epochs:continue
        if device in ("cpu","cuda") and metrics.get("device") not in (None,device):continue
        yield seconds/(epochs*images*pixels),metrics.get("gpu_model") or metrics.get("device")

@app.post(P+"/worker/jobs/claim")
def claim_job(body:WorkerClaim,background:BackgroundTasks,session:Session=Depends(get_session),identity:dict=Depends(worker_auth)):
    record_worker(session,identity,body.worker_id,body.hardware,body.capabilities);session.commit()
    lease_seconds=max(60,int(os.getenv("EVOLVE_WORKER_LEASE_SECONDS","3600")))
    stale_before=utcnow()-timedelta(seconds=lease_seconds)
    stale=session.scalars(select(ExperimentRecord).where(ExperimentRecord.status.in_(ACTIVE),ExperimentRecord.heartbeat_at<stale_before)).all()
    for expired in stale:
        expired.status="cancelled" if expired.cancel_requested else "failed"
        expired.error=None if expired.cancel_requested else f"Compute worker lease expired after {lease_seconds}s without progress"
        expired.updated_at=utcnow()
    # A worker runs one job at a time: asking for a new one means it lost any job it still holds.
    abandoned=session.scalars(select(ExperimentRecord).where(ExperimentRecord.status.in_(ACTIVE),ExperimentRecord.worker_id==body.worker_id,job_filter(identity,ExperimentRecord.owner_id),
        ExperimentRecord.heartbeat_at<utcnow()-timedelta(seconds=ABANDONED_JOB_SECONDS))).all()
    for lost in abandoned:
        lost.status="cancelled" if lost.cancel_requested else "failed"
        lost.error=None if lost.cancel_requested else "The compute worker stopped before this run finished"
        lost.updated_at=utcnow()
    if stale or abandoned:
        session.commit()
        for row_ in {item.id:item for item in [*stale,*abandoned]}.values():background.add_task(send_run_email,row_.notify_email,row_.name,row_.status)
    candidates=session.scalars(select(ExperimentRecord).where(ExperimentRecord.status=="queued",job_filter(identity,ExperimentRecord.owner_id)).order_by(ExperimentRecord.created_at).limit(100)).all()
    row=next((candidate for candidate in candidates if candidate.config_json.get("device")!="cuda" or "cuda" in body.capabilities),None)
    if row is None:return Response(status_code=204)
    claimed=session.execute(update(ExperimentRecord).where(ExperimentRecord.id==row.id,ExperimentRecord.status=="queued").values(status="running",worker_id=body.worker_id,heartbeat_at=utcnow(),updated_at=utcnow()))
    if claimed.rowcount!=1:session.rollback();return Response(status_code=204)
    session.commit();session.refresh(row);dataset=session.get(DatasetRecord,row.dataset_id)
    job={"job_id":row.id,"dataset_path":dataset.path,"dataset_metadata":dataset.metadata_json,"config":row.config_json,
        "resume_evaluations":row.partial_evaluations_json if row.config_json.get("resume_from") else []}
    if identity["owner"] is not None:
        # A user's own computer gets no server paths; it downloads the images instead.
        job.update(dataset_path=None,dataset_key=dataset_key(dataset),dataset_metadata=redact_private_paths(dataset.metadata_json),
            config=redact_private_paths(row.config_json))
    return job
def _job(session,job_id,identity):
    row=session.get(ExperimentRecord,job_id)
    if row is None or not serves(identity,row.owner_id):raise HTTPException(404,detail="Job not found")
    return row
@app.get(P+"/worker/jobs/{job_id}/dataset")
def worker_dataset(job_id:str,session:Session=Depends(get_session),identity:dict=Depends(worker_auth)):
    row=_job(session,job_id,identity)
    if row.status not in ACTIVE:raise HTTPException(409,detail="Job is not active")
    dataset=session.get(DatasetRecord,row.dataset_id)
    if dataset is None or dataset.owner_id!=row.owner_id or not Path(dataset.path).is_dir():raise HTTPException(404,detail="Dataset files are unavailable")
    archive=zip_dataset(dataset.path)
    return FileResponse(archive,media_type="application/zip",filename="dataset.zip",background=BackgroundTask(os.unlink,archive))
@app.get(P+"/worker/jobs/{job_id}/state")
def worker_state(job_id:str,session:Session=Depends(get_session),identity:dict=Depends(worker_auth)):
    row=_job(session,job_id,identity);return {"status":row.status,"cancel_requested":bool(row.cancel_requested),"progress":row.progress_json}
@app.post(P+"/worker/jobs/{job_id}/progress")
def worker_progress(job_id:str,body:ProgressUpdate,session:Session=Depends(get_session),identity:dict=Depends(worker_auth)):
    row=_job(session,job_id,identity)
    if row.status not in {"running","cancel_requested"}:raise HTTPException(409,detail="Job is not active")
    progress=dict(body.progress);previous=dict(row.progress_json or {})
    if progress.pop("kind",None)=="epoch":
        row.progress_json={**previous,**progress};row.heartbeat_at=utcnow();row.updated_at=utcnow()
        if row.worker_id:record_worker(session,identity,row.worker_id)
        session.commit();return {"accepted":True}
    events=list(previous.get("events",[]))
    if previous.get("candidate_accuracies"):progress["candidate_accuracies"]=previous["candidate_accuracies"]
    events.append({key:progress.get(key) for key in ("evaluations_completed","evaluation_budget","message","active_strategy","segment_index") if key in progress})
    events[-1]["timestamp"]=utcnow().isoformat();progress["events"]=events[-100:]
    row.progress_json=progress;row.heartbeat_at=utcnow();row.updated_at=utcnow();session.commit();return {"accepted":True}
@app.post(P+"/worker/jobs/{job_id}/heartbeat")
def worker_heartbeat(job_id:str,body:WorkerHeartbeat,session:Session=Depends(get_session),identity:dict=Depends(worker_auth)):
    row=_job(session,job_id,identity)
    if row.status not in ACTIVE or row.worker_id!=body.worker_id:raise HTTPException(409,detail="Job is not active")
    row.heartbeat_at=utcnow();record_worker(session,identity,body.worker_id);session.commit();return {"accepted":True}
@app.post(P+"/worker/jobs/{job_id}/evaluations")
def worker_evaluation(job_id:str,body:EvaluationUpdate,session:Session=Depends(get_session),identity:dict=Depends(worker_auth)):
    """Keep each finished candidate as it arrives, so a stopped run can be continued."""
    row=_job(session,job_id,identity)
    if row.status not in ACTIVE:raise HTTPException(409,detail="Job is not active")
    item=redact_private_paths(body.evaluation)
    saved=[old for old in (row.partial_evaluations_json or []) if old.get("architecture_id")!=item.get("architecture_id")]
    if len(saved)>=10000:raise HTTPException(413,detail="Too many evaluations")
    row.partial_evaluations_json=[*saved,item]
    accuracy=(item.get("metrics") or {}).get("validation_accuracy")
    if isinstance(accuracy,(int,float)):
        progress=dict(row.progress_json or {});progress["candidate_accuracies"]=[*progress.get("candidate_accuracies",[]),accuracy][-500:];row.progress_json=progress
    row.heartbeat_at=utcnow();session.commit();return {"accepted":True}
def uploaded_artifacts(job_id,claimed):
    folder=Path(os.getenv("EVOLVE_ARTIFACT_DIR","artifacts")).resolve()/"api-runs"/job_id
    found={}
    for key,value in (claimed or {}).items():
        name=str(value).replace("\\","/").rsplit("/",1)[-1]
        if name not in {"",".",".."} and (folder/name).is_file():found[key]=str(folder/name)
    return found
@app.post(P+"/worker/jobs/{job_id}/complete")
def worker_complete(job_id:str,body:CompletionPayload,background:BackgroundTasks,session:Session=Depends(get_session),identity:dict=Depends(worker_auth)):
    row=_job(session,job_id,identity)
    if row.status not in {"running","cancel_requested"}:raise HTTPException(409,detail="Job is not active")
    body.result["artifacts"]=uploaded_artifacts(job_id,body.result.get("artifacts"))
    row.result_json=body.result;row.status="completed";row.error=None;row.updated_at=utcnow()
    if body.result.get("search_algorithm")=="adaptive":row.algorithm="adaptive"
    architecture_records={}
    for item in body.result.get("evaluations",[]):
        if item.get("genome"):
            architecture_records[item.get("architecture_id")]=item
    for architecture_id,item in architecture_records.items():
        session.merge(ArchitectureRecord(id=f"{job_id}:{architecture_id}",experiment_id=job_id,genome_json=item["genome"],metrics_json=item.get("metrics") or {},status=item.get("status","unknown"),generation=item.get("generation"),lineage_json=(body.result.get("architecture_lineage") or {}).get(architecture_id,{})))
    row.partial_evaluations_json=None;session.commit();background.add_task(send_run_email,row.notify_email,row.name,row.status)
    return experiment_json(row,True)
@app.post(P+"/worker/jobs/{job_id}/fail")
def worker_fail(job_id:str,body:FailurePayload,background:BackgroundTasks,session:Session=Depends(get_session),identity:dict=Depends(worker_auth)):
    row=_job(session,job_id,identity);row.status="failed";row.error=body.error;row.updated_at=utcnow();session.commit();background.add_task(send_run_email,row.notify_email,row.name,row.status);return experiment_json(row)
@app.post(P+"/worker/jobs/{job_id}/cancelled")
def worker_cancelled(job_id:str,background:BackgroundTasks,session:Session=Depends(get_session),identity:dict=Depends(worker_auth)):
    row=_job(session,job_id,identity);row.status="cancelled";row.updated_at=utcnow();session.commit();background.add_task(send_run_email,row.notify_email,row.name,row.status);return experiment_json(row)
@app.post(P+"/worker/jobs/{job_id}/artifacts/{filename}")
async def worker_artifact(job_id:str,filename:str,file:UploadFile=File(...),session:Session=Depends(get_session),identity:dict=Depends(worker_auth)):
    row=_job(session,job_id,identity)
    if row.status not in {"running","cancel_requested"}:raise HTTPException(409,detail="Job is not active")
    if Path(filename).name!=filename or filename in {".",".."} or Path(filename).suffix.lower() not in {".pt",".json",".onnx",".svg",".png",".txt"}:raise HTTPException(400,detail="Unsupported artifact name or type")
    data=await file.read(512*1024*1024+1)
    if len(data)>512*1024*1024:raise HTTPException(413,detail="Artifact exceeds 512 MiB")
    root=Path(os.getenv("EVOLVE_ARTIFACT_DIR","artifacts")).resolve()/"api-runs"/job_id
    root.mkdir(parents=True,exist_ok=True);target=root/filename;target.write_bytes(data)
    return {"filename":filename,"size_bytes":len(data),"uri":str(target)}
@app.get(P+"/experiments/{experiment_id}/export")
def export_model(experiment_id:str,format:str="pytorch",session:Session=Depends(get_session),user=Depends(current_user)):
    if format not in {"pytorch","onnx","bundle"}:raise HTTPException(422,detail="format must be pytorch, onnx, or bundle")
    row=owned(session,experiment_id,user);artifacts=(row.result_json or {}).get("artifacts") or {}
    if format=="bundle":
        if row.status!="completed" or not artifacts.get("best_checkpoint") or not artifacts.get("best_architecture"):
            raise HTTPException(404,detail="A complete model bundle is unavailable")
        root=Path(os.getenv("EVOLVE_ARTIFACT_DIR","artifacts")).resolve()
        checkpoint=Path(artifacts["best_checkpoint"]).resolve();architecture=Path(artifacts["best_architecture"]).resolve()
        if any(root not in path.parents or not path.is_file() for path in (checkpoint,architecture)):
            raise HTTPException(404,detail="Model bundle artifacts are unavailable")
        result=row.result_json or {}
        config=row.config_json or {}
        genome_shape=json.loads(architecture.read_text(encoding="utf-8")).get("input_shape") or [3,config.get("input_height"),config.get("input_width")]
        temperature=usable_temperature(result.get("calibration_metrics"))
        metadata={"experiment_id":row.id,"experiment_name":row.name,"dataset":result.get("dataset"),
            "configuration":redact_private_paths(row.config_json or {}),"best_architecture_id":result.get("best_architecture_id"),
            "validation_metrics":next((item.get("metrics") for item in result.get("evaluations",[])
                if item.get("architecture_id")==result.get("best_architecture_id")),None),
            "final_test_metrics":result.get("final_test_metrics"),"final_retrain":redact_private_paths(result.get("final_retrain")),
            "classes":(result.get("dataset") or {}).get("classes",[]),
            "input":{"height":genome_shape[1],"width":genome_shape[2],"color_mode":"RGB","tensor_range":[0,1],
                "resampling":"Pillow default resize","temperature":temperature or 1.0,"calibrated":temperature is not None},
            "files":{"checkpoint":"model.pt","architecture":"best_architecture.json","metadata":"model_metadata.json","run":"predict.py"}}
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as archive:
            archive.write(checkpoint,"model.pt");archive.write(architecture,"best_architecture.json")
            archive.writestr("model_metadata.json",json.dumps(redact_private_paths(metadata),indent=2,default=str))
            for name,text_content in runtime_files():archive.writestr(name,text_content)
        return Response(content=buffer.getvalue(),media_type="application/zip",
            headers={"Content-Disposition":f'attachment; filename="evolve-net-{row.id[:8]}-model-bundle.zip"'})
    key="best_checkpoint" if format=="pytorch" else "best_onnx"
    if row.status!="completed" or not artifacts.get(key):raise HTTPException(404,detail="Requested model export is unavailable")
    path=Path(artifacts[key]).resolve();root=Path(os.getenv("EVOLVE_ARTIFACT_DIR","artifacts")).resolve()
    if root not in path.parents or not path.is_file():raise HTTPException(404,detail="Model artifact is unavailable")
    return FileResponse(path,filename=path.name)
def usable_temperature(calibration):
    """Fitted temperature, or None when missing or pinned at a search bound (too little evidence to trust)."""
    fit=(calibration or {}).get("calibration_fit") or {}
    temperature=float(fit.get("temperature") or 0)
    if not str(fit.get("status","")).startswith("fitted") or not 0.0501<temperature<19.99:return None
    return temperature
def review_thresholds(scores):
    """Heuristic low-confidence rule on the sorted class scores."""
    ordered=sorted(scores,reverse=True)
    top=ordered[0];margin=top-ordered[1] if len(ordered)>1 else top
    entropy=-sum(value*math.log(value) for value in ordered if value>0)
    return {"top_confidence":top,"margin":margin,"entropy":entropy,"needs_review":top<0.6 or margin<0.2,
        "review_rule":"Heuristic: flagged when the top score is under 60% or within 20 points of the runner-up."}
@app.get(P+"/experiments/{experiment_id}/artifacts/{filename}")
def review_artifact(experiment_id:str,filename:str,session:Session=Depends(get_session),user=Depends(current_user)):
    row=owned(session,experiment_id,user);listed=((row.result_json or {}).get("review") or {}).get("files") or []
    missing=HTTPException(404,detail="Artifact is unavailable")
    if filename not in listed or Path(filename).name!=filename or Path(filename).suffix.lower() not in {".png",".json"}:raise missing
    folder=Path(os.getenv("EVOLVE_ARTIFACT_DIR","artifacts")).resolve()/"api-runs"/row.id
    path=(folder/filename).resolve()
    if path.parent!=folder or not path.is_file():raise missing
    return FileResponse(path,headers={"Cache-Control":"private, max-age=3600"})
@app.post(P+"/inference/{experiment_id}")
async def inference(experiment_id:str,file:UploadFile=File(...),session:Session=Depends(get_session),user=Depends(current_user)):
    row=owned(session,experiment_id,user);result=row.result_json or {};artifacts=result.get("artifacts") or {}
    checkpoint=Path(artifacts.get("best_checkpoint",""));genome_file=Path(artifacts.get("best_architecture",""))
    artifact_root=Path(os.getenv("EVOLVE_ARTIFACT_DIR","artifacts")).resolve()
    if row.status!="completed" or artifact_root not in checkpoint.resolve().parents or artifact_root not in genome_file.resolve().parents or not checkpoint.is_file() or not genome_file.is_file():raise HTTPException(404,detail="Inference model is unavailable")
    data=await file.read(12*1024*1024+1)
    if len(data)>12*1024*1024:raise HTTPException(413,detail="Image exceeds 12 MiB")
    if file.content_type not in {"image/jpeg","image/png","image/webp","image/bmp"}:raise HTTPException(415,detail="Upload a JPEG, PNG, WebP, or BMP image")
    try:
        import io,json,torch
        from PIL import Image
        from ..nas.builder import build_model
        from ..nas.genome import Genome, validate_genome
        genome=Genome.from_dict(json.loads(genome_file.read_text(encoding="utf-8")));height,width=genome.input_shape[1:]
        with Image.open(io.BytesIO(data)) as image:image=image.convert("RGB").resize((width,height))
        tensor=torch.frombuffer(bytearray(image.tobytes()),dtype=torch.uint8).reshape(height,width,3).permute(2,0,1).float()[None]/255
        validate_genome(genome)
        if max(genome.input_shape)>512 or genome.num_classes>10000:raise ValueError("Model is too large to serve")
        model=build_model(genome);state=torch.load(checkpoint,map_location="cpu",weights_only=True);model.load_state_dict(state.get("state_dict",state));model.eval()
        fitted=usable_temperature(result.get("calibration_metrics"))
        calibrated=fitted is not None;temperature=fitted or 1.0
        with torch.inference_mode():scores=torch.softmax(model(tensor)/temperature,1)[0].tolist()
        classes=(result.get("dataset") or {}).get("classes",[])
        return {"predictions":[{"class_name":classes[i] if i<len(classes) else str(i),"score":score,"metric_kind":"temperature_scaled_score" if calibrated else "raw_softmax_score"} for i,score in sorted(enumerate(scores),key=lambda pair:pair[1],reverse=True)],"calibrated":calibrated,"temperature":temperature,**review_thresholds(scores),
            "warning":"Scores are temperature scaled using validation images. They are estimates, not guarantees." if calibrated else "Raw softmax scores are not calibrated probabilities."}
    except ImportError as exc:raise HTTPException(503,detail="Model inference is unavailable in the lightweight API image; build the PyTorch-enabled API image to enable it") from exc
    except Exception as exc:raise HTTPException(422,detail=f"Inference failed: {type(exc).__name__}")
def model_report_path():
    return Path(os.getenv("EVOLVE_MODEL_REPORT_PATH") or Path(os.getenv("EVOLVE_EXPERIMENT_DIR","experiments"))/"system-models"/"model_report.json")
def _artifact_changed(section):
    """True when the model file on this machine no longer matches the one the report describes."""
    stored=section.get("artifact_path");expected=section.get("sha256")
    if not stored or not expected or not Path(stored).is_file():return False
    digest=hashlib.sha256()
    with open(stored,"rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):digest.update(block)
    return digest.hexdigest()!=expected
@app.get(P+"/system-models")
def system_models(user=Depends(current_user)):
    path=model_report_path()
    if not path.is_file():raise HTTPException(404,detail="Report not generated yet. Run `python scripts/evaluate_system_models.py`")
    try:report=json.loads(path.read_text(encoding="utf-8"))
    except (OSError,ValueError):raise HTTPException(503,detail="The model report could not be read. Generate it again.")
    stale=any(_artifact_changed(report.get(name) or {}) for name in ("controller","surrogate"))
    return {**redact_private_paths(report),"stale":stale}
@app.get(P+"/research/algorithms")
def algorithm_catalog(user=Depends(current_user)):
    return {"items":[{"id":"random_search","multi_objective":False},{"id":"genetic_algorithm","multi_objective":False},{"id":"hill_climbing","multi_objective":False},{"id":"simulated_annealing","multi_objective":False},{"id":"nsga2","multi_objective":True}]}
