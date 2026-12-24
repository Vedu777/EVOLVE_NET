"""API-token and worker-token validation."""
import hmac
import os

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

bearer=HTTPBearer(auto_error=False)


async def current_user(request: Request, credentials: HTTPAuthorizationCredentials | None=Depends(bearer)):
    token=credentials.credentials if credentials else ""
    configured=os.getenv("EVOLVE_API_TOKEN","")
    if configured and token and hmac.compare_digest(token,configured):
        return {"sub":"api-token-user","auth_method":"api_token"}
    if not token and os.getenv("EVOLVE_ENV","development")=="development" and request.client and request.client.host in {"127.0.0.1","::1","testclient"}:
        return {"sub":"local-development-user","auth_method":"loopback_development"}
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,detail="A valid bearer token is required",
        headers={"WWW-Authenticate":"Bearer"})


def worker_identity(worker_token: str | None=None):
    expected=os.getenv("EVOLVE_WORKER_TOKEN","")
    supplied=worker_token or ""
    if not expected:
        raise HTTPException(status_code=503,detail="External worker access is not configured")
    if not supplied or not hmac.compare_digest(supplied,expected):
        raise HTTPException(status_code=401,detail="Invalid worker credentials")
    return {"sub":"external-worker"}
