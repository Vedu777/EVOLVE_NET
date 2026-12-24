"""Who a compute worker is, and whose jobs it may run."""
import hashlib
import os
import secrets
import tempfile
import zipfile
from pathlib import Path

from sqlalchemy import select

from ..db_models import WorkerToken, utcnow
from .security import worker_identity

# Sign-ins that exist only on the machine or deployment running the API.
LOCAL_IDENTITIES=("api-token-user","local-development-user")
TOKEN_PREFIX="evw_"
MAX_TOKENS=10


def hash_token(token):
    return hashlib.sha256(token.encode()).hexdigest()


def new_token():
    return TOKEN_PREFIX+secrets.token_urlsafe(32)


def identify_worker(token,session):
    """A personal key belongs to one user; otherwise it must be the deployment's shared key."""
    if token and token.startswith(TOKEN_PREFIX):
        record=session.scalars(select(WorkerToken).where(WorkerToken.token_hash==hash_token(token))).first()
        if record:
            record.last_used_at=utcnow();return {"owner":record.owner_id}
    worker_identity(token)
    return {"owner":None}


def shared_serves_everyone():
    return os.getenv("EVOLVE_SHARED_WORKER_SERVES_ALL")=="1"


def serves(identity,owner_id):
    if identity["owner"] is not None:return identity["owner"]==owner_id
    return shared_serves_everyone() or owner_id in LOCAL_IDENTITIES


def job_filter(identity,column):
    """SQL condition matching `serves`."""
    if identity["owner"] is not None:return column==identity["owner"]
    if shared_serves_everyone():return column.is_not(None)
    return column.in_(LOCAL_IDENTITIES)


def record_id(identity,worker_id):
    """Two users may both have a computer called the same thing."""
    if identity["owner"] is None:return worker_id
    return f"{hash_token(identity['owner'])[:16]}:{worker_id}"[:160]


def dataset_key(dataset):
    fingerprint=(dataset.metadata_json or {}).get("dataset_fingerprint") or ""
    return hash_token(f"{dataset.id}:{fingerprint}")[:32]


def zip_dataset(root):
    """Pack a dataset folder for a worker on another computer. Links that leave the folder are skipped."""
    root=Path(root).resolve()
    handle,name=tempfile.mkstemp(suffix=".zip");os.close(handle)
    with zipfile.ZipFile(name,"w",zipfile.ZIP_STORED) as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file() and root in path.resolve().parents:archive.write(path,path.relative_to(root).as_posix())
    return name
