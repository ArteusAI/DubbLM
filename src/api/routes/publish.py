"""Publishing routes (ИИ Борщ integration)."""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Query
from starlette.concurrency import run_in_threadpool

from ..config import get_settings
from ..services.borsch_publisher import (
    BorschAuthError,
    BorschPublishError,
    get_publish_state,
    publish_project_to_borsch,
    validate_borsch_token,
)

router = APIRouter(prefix="/projects", tags=["publish"])

# In-memory publish jobs (process-local; cleared on restart). Large uploads can
# take many minutes, so the HTTP request only starts a job and the browser
# polls its progress.
BORSCH_JOBS: Dict[str, Dict[str, Any]] = {}
BORSCH_JOB_TTL = 6 * 3600  # keep finished jobs around for six hours
_BORSCH_JOBS_LOCK = threading.Lock()


def _gc_borsch_jobs() -> None:
    now = time.time()
    with _BORSCH_JOBS_LOCK:
        expired = [
            job_id
            for job_id, job in BORSCH_JOBS.items()
            if now - float(job.get("updated_at") or 0) > BORSCH_JOB_TTL
        ]
        for job_id in expired:
            BORSCH_JOBS.pop(job_id, None)


def _job_payload(job: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "jobId": job.get("jobId"),
        "projectId": job.get("projectId"),
        "status": job.get("status") or "queued",
        "phase": job.get("phase") or "preparing",
        "progress": round(float(job.get("progress") or 0.0), 1),
        "uploadedBytes": int(job.get("uploadedBytes") or 0),
        "totalBytes": int(job.get("totalBytes") or 0),
        "result": job.get("result"),
        "error": job.get("error"),
        "code": job.get("code"),
        "errorStatus": job.get("errorStatus"),
        "updatedAt": job.get("updated_at"),
    }


def _find_running_job(project_id: str) -> Optional[Dict[str, Any]]:
    with _BORSCH_JOBS_LOCK:
        for job in BORSCH_JOBS.values():
            if job.get("projectId") != project_id:
                continue
            if job.get("status") in ("queued", "running"):
                return _job_payload(job)
    return None


def _run_borsch_publish(job_id: str, project_id: str, admin_token: str) -> None:
    with _BORSCH_JOBS_LOCK:
        job = BORSCH_JOBS.get(job_id)
        if not job:
            return
        job.update(status="running", phase="preparing", updated_at=time.time())

    def on_progress(event: Dict[str, Any]) -> None:
        with _BORSCH_JOBS_LOCK:
            current = BORSCH_JOBS.get(job_id)
            if not current:
                return
            current.update(
                status="running",
                phase=event.get("phase") or current.get("phase"),
                progress=event.get("percent", current.get("progress")),
                uploadedBytes=event.get("uploadedBytes", current.get("uploadedBytes")),
                totalBytes=event.get("totalBytes", current.get("totalBytes")),
                updated_at=time.time(),
            )

    try:
        result = publish_project_to_borsch(
            project_id,
            admin_token,
            on_progress=on_progress,
        )
    except BorschAuthError as exc:
        with _BORSCH_JOBS_LOCK:
            job = BORSCH_JOBS.get(job_id)
            if job:
                job.update(
                    status="failed",
                    error=str(exc),
                    code=exc.code,
                    errorStatus=exc.status_code,
                    updated_at=time.time(),
                )
    except BorschPublishError as exc:
        with _BORSCH_JOBS_LOCK:
            job = BORSCH_JOBS.get(job_id)
            if job:
                job.update(
                    status="failed",
                    error=str(exc),
                    code=exc.code,
                    errorStatus=exc.status_code,
                    updated_at=time.time(),
                )
    except Exception as exc:  # pragma: no cover - defensive
        with _BORSCH_JOBS_LOCK:
            job = BORSCH_JOBS.get(job_id)
            if job:
                job.update(
                    status="failed",
                    error=str(exc),
                    updated_at=time.time(),
                )
    else:
        with _BORSCH_JOBS_LOCK:
            job = BORSCH_JOBS.get(job_id)
            if job:
                job.update(
                    status="done",
                    phase="done",
                    progress=100.0,
                    result=result,
                    updated_at=time.time(),
                )


def _token_header(
    x_borsch_admin_token: str | None = Header(default=None, alias="X-Borsch-Admin-Token"),
) -> str | None:
    token = (x_borsch_admin_token or "").strip()
    return token or None


@router.get("/{project_id}/publish/borsch")
async def get_borsch_publish_state(
    project_id: str,
    x_borsch_admin_token: str | None = Header(default=None, alias="X-Borsch-Admin-Token"),
):
    """Return whether the project was published and refresh processing status."""
    settings = get_settings()
    if not settings.borsch_publish_enabled:
        return {"enabled": False, "published": False}
    try:
        return await run_in_threadpool(
            get_publish_state,
            project_id,
            _token_header(x_borsch_admin_token),
        )
    except BorschPublishError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.post("/{project_id}/publish/borsch", status_code=202)
async def publish_borsch(
    project_id: str,
    background_tasks: BackgroundTasks,
    force: bool = Query(False),
    x_borsch_admin_token: str | None = Header(default=None, alias="X-Borsch-Admin-Token"),
):
    """Upload the dubbed video to ИИ Борщ and start generating its metadata.

    The upload runs in the background; poll ``/publish/borsch/jobs/{job_id}``
    for progress.
    """
    settings = get_settings()
    if not settings.borsch_publish_enabled:
        raise HTTPException(status_code=404, detail="ИИ Борщ publishing is disabled")

    token = _token_header(x_borsch_admin_token)
    if not token:
        raise HTTPException(status_code=401, detail="borsch_admin_token_required")

    try:
        validate_borsch_token(token)
    except BorschAuthError as exc:
        raise HTTPException(status_code=401, detail="borsch_invalid_token") from exc
    except BorschPublishError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    running = _find_running_job(project_id)
    if running:
        return running

    if not force:
        try:
            existing = await run_in_threadpool(get_publish_state, project_id, token)
            if existing.get("published"):
                return {
                    "jobId": None,
                    "projectId": project_id,
                    "status": "done",
                    "phase": "done",
                    "progress": 100.0,
                    "uploadedBytes": 0,
                    "totalBytes": 0,
                    "result": existing,
                    "error": None,
                }
        except BorschPublishError as exc:
            if exc.status_code != 404:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    _gc_borsch_jobs()
    job_id = uuid.uuid4().hex
    now = time.time()
    with _BORSCH_JOBS_LOCK:
        BORSCH_JOBS[job_id] = {
            "jobId": job_id,
            "projectId": project_id,
            "status": "queued",
            "phase": "preparing",
            "progress": 0.0,
            "uploadedBytes": 0,
            "totalBytes": 0,
            "result": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        payload = _job_payload(BORSCH_JOBS[job_id])

    background_tasks.add_task(_run_borsch_publish, job_id, project_id, token)
    return payload


@router.get("/{project_id}/publish/borsch/jobs/{job_id}")
async def get_borsch_publish_job(project_id: str, job_id: str):
    """Return the progress of a background publish job."""
    with _BORSCH_JOBS_LOCK:
        job = BORSCH_JOBS.get(job_id)
        if not job or job.get("projectId") != project_id:
            raise HTTPException(status_code=404, detail="Publish job not found")
        return _job_payload(job)
