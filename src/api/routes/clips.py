"""API routes for AI narrative clips and hook trailer generation."""

from __future__ import annotations

import logging
import mimetypes
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..database.models import NarrativeClipJob, Project, ProjectStatus, generate_narrative_clip_job_id
from ..database.session import get_db
from ..services.narrative_clips.models import (
    DEFAULT_BRAND_NAME,
    DEFAULT_CLIPS_MODEL,
    GenerateClipsOptions,
)
from ..services.narrative_clips.service import resolve_brand_url
from ..services.project_manager import ProjectManager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/projects", tags=["clips"])

_ALLOWED_EXTENSIONS = {".mp4", ".srt", ".jpg", ".jpeg", ".png", ".md", ".zip"}
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,120}$")
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class GenerateClipsRequest(BaseModel):
    clipCount: int = Field(default=3, ge=1, le=5)
    includeHook: bool = Field(default=True)
    format: Literal["original", "horizontal", "vertical"] = Field(default="original")
    model: str = Field(default=DEFAULT_CLIPS_MODEL, min_length=1, max_length=160)
    focus: str = Field(default="", max_length=500)
    branding: bool = Field(default=True)
    brandName: str = Field(default=DEFAULT_BRAND_NAME, max_length=60)
    brandUrl: str = Field(default="", max_length=200)


def _dispatch_clip_task(job_id: str) -> str:
    """Enqueue the Celery worker task without top-level heavy imports."""
    from ..workers.celery_app import celery_app

    async_res = celery_app.send_task(
        "src.api.workers.tasks.generate_narrative_clips",
        args=[job_id],
        queue="heavy",
    )
    return str(async_res.id)


def _revoke_clip_task(task_id: str) -> None:
    """Best-effort revocation of an active Celery task."""
    from ..workers.celery_app import celery_app

    celery_app.control.revoke(task_id, terminate=True, signal="SIGTERM")


@router.post("/{project_id}/clips/generate")
async def start_narrative_clips_job(
    project_id: str,
    body: GenerateClipsRequest,
    db: Session = Depends(get_db),
):
    """Create and enqueue an AI narrative clips + hook generation job."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.status != ProjectStatus.DUBBED:
        raise HTTPException(
            status_code=400,
            detail="Проект должен быть полностью озвучен перед нарезкой клипов.",
        )

    # Return active job if one is already in flight for this project
    active = (
        db.query(NarrativeClipJob)
        .filter(
            NarrativeClipJob.project_id == project_id,
            NarrativeClipJob.status.in_(["queued", "running"]),
        )
        .order_by(NarrativeClipJob.created_at.desc())
        .first()
    )
    if active:
        return active.to_dict()

    opts = GenerateClipsOptions.from_dict(body.model_dump())
    opts.brand_url = resolve_brand_url(project, opts.brand_url)

    job = NarrativeClipJob(
        id=generate_narrative_clip_job_id(),
        project_id=project_id,
        status="queued",
        phase="preparing",
        progress=0.0,
        message="Задача поставлена в очередь…",
        options=opts.to_dict(),
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    try:
        task_id = _dispatch_clip_task(job.id)
        job.celery_task_id = task_id
        db.commit()
        db.refresh(job)
    except Exception as exc:
        logger.exception("Failed to dispatch narrative clips task for %s: %s", project_id, exc)
        job.status = "failed"
        job.phase = "failed"
        job.error = f"Не удалось поставить задачу в очередь Celery: {exc}"
        db.commit()
        raise HTTPException(status_code=503, detail=job.error) from exc

    return job.to_dict()


@router.get("/{project_id}/clips/jobs/latest")
async def get_latest_narrative_clips_job(
    project_id: str,
    db: Session = Depends(get_db),
):
    """Return the most recent non-cancelled narrative clips job for a project."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    job = (
        db.query(NarrativeClipJob)
        .filter(
            NarrativeClipJob.project_id == project_id,
            NarrativeClipJob.status != "cancelled",
        )
        .order_by(NarrativeClipJob.created_at.desc())
        .first()
    )
    return {
        "job": job.to_dict() if job else None,
        "defaultModel": DEFAULT_CLIPS_MODEL,
        "defaultBrandUrl": resolve_brand_url(project),
        "defaultBrandName": DEFAULT_BRAND_NAME,
    }


@router.get("/{project_id}/clips/jobs/{job_id}")
async def get_narrative_clips_job(
    project_id: str,
    job_id: str,
    db: Session = Depends(get_db),
):
    """Poll status, progress, and generated manifest of a narrative clips job."""
    job = (
        db.query(NarrativeClipJob)
        .filter(
            NarrativeClipJob.id == job_id,
            NarrativeClipJob.project_id == project_id,
        )
        .first()
    )
    if not job:
        raise HTTPException(status_code=404, detail="Clips job not found")
    return job.to_dict()


def _stream_file_range(file_path: Path, media_type: str, range_header: str) -> StreamingResponse:
    file_size = file_path.stat().st_size
    m = _RANGE_RE.match(range_header.strip())
    if not m:
        raise HTTPException(status_code=416, detail="Invalid Range header")
    start_str, end_str = m.groups()
    if start_str == "" and end_str == "":
        raise HTTPException(status_code=416, detail="Empty Range header")

    if start_str == "":
        suffix = int(end_str)
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(start_str)
        end = int(end_str) if end_str else file_size - 1

    if start >= file_size or end < start:
        raise HTTPException(status_code=416, detail="Range Not Satisfiable")
    end = min(end, file_size - 1)
    content_length = end - start + 1

    def iter_bytes():
        chunk_size = 512 * 1024
        with file_path.open("rb") as f:
            f.seek(start)
            remaining = content_length
            while remaining > 0:
                chunk = f.read(min(chunk_size, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(content_length),
    }
    return StreamingResponse(iter_bytes(), status_code=206, media_type=media_type, headers=headers)


@router.get("/{project_id}/clips/jobs/{job_id}/files/{filename}")
async def get_narrative_clip_file(
    project_id: str,
    job_id: str,
    filename: str,
    request: Request,
    download: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    """Serve a generated clip MP4 (with HTTP Range support), SRT, thumbnail, README, or ZIP."""
    if not _SAFE_FILENAME_RE.match(filename) or Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    ext = Path(filename).suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file type")

    job = (
        db.query(NarrativeClipJob)
        .filter(
            NarrativeClipJob.id == job_id,
            NarrativeClipJob.project_id == project_id,
        )
        .first()
    )
    if not job:
        raise HTTPException(status_code=404, detail="Clips job not found")

    pm = ProjectManager(project_id)
    base_dir = (pm.clips_dir / job_id).resolve()
    target = (base_dir / filename).resolve()
    if not str(target).startswith(str(base_dir)) or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Clip file not found")

    media_type = {
        ".mp4": "video/mp4",
        ".srt": "application/x-subrip; charset=utf-8",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".md": "text/markdown; charset=utf-8",
        ".zip": "application/zip",
    }.get(ext) or (mimetypes.guess_type(filename)[0] or "application/octet-stream")

    range_header = request.headers.get("range")
    if ext == ".mp4" and range_header and not download:
        return _stream_file_range(target, media_type, range_header)

    if download:
        return FileResponse(
            path=str(target),
            media_type=media_type,
            filename=filename,
        )

    return FileResponse(
        path=str(target),
        media_type=media_type,
        headers={"Accept-Ranges": "bytes"},
    )


@router.delete("/{project_id}/clips/jobs/{job_id}")
async def cancel_or_delete_narrative_clips_job(
    project_id: str,
    job_id: str,
    db: Session = Depends(get_db),
):
    """Cancel an active narrative clips job or remove a finished job's artifacts."""
    job = (
        db.query(NarrativeClipJob)
        .filter(
            NarrativeClipJob.id == job_id,
            NarrativeClipJob.project_id == project_id,
        )
        .first()
    )
    if not job:
        raise HTTPException(status_code=404, detail="Clips job not found")

    was_active = job.status in ("queued", "running")
    job.status = "cancelled"
    job.phase = "cancelled"
    job.message = "Генерация отменена"
    job.completed_at = datetime.now(timezone.utc)
    job.updated_at = datetime.now(timezone.utc)
    db.commit()

    if was_active and job.celery_task_id:
        try:
            _revoke_clip_task(job.celery_task_id)
        except Exception as exc:
            logger.warning("Failed to revoke Celery task %s: %s", job.celery_task_id, exc)

    pm = ProjectManager(project_id)
    job_dir = pm.clips_dir / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)

    return {"ok": True, "jobId": job_id, "status": "cancelled"}
