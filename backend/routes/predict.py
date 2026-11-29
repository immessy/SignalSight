"""POST /predict and /predict-clip. Plain `def` so inference runs in the threadpool."""
import os
import threading
import time
from contextlib import contextmanager

from fastapi import APIRouter, Depends, File, Request, UploadFile
from sqlmodel import Session

from backend import inference, pipeline
from backend.auth import get_current_user
from backend.config import settings
from backend.db import Prediction, User, get_session
from backend.errors import AppError
from backend.limiter import limiter
from backend.validation import check_content_length, clip_kind, image_kind, read_limited

router = APIRouter(tags=["predict"])

# Only N scans run at once; the rest wait in line. On a 512 MB host, 5 parallel scans used ~640 MB
# and crashed the server (502s). One at a time keeps memory near 300 MB and is no slower on 0.1 CPU.
MAX_CONCURRENT_SCANS = int(os.getenv("MAX_CONCURRENT_SCANS", "1"))
SCAN_WAIT_SECONDS = float(os.getenv("SCAN_WAIT_SECONDS", "120"))
_scan_slots = threading.BoundedSemaphore(MAX_CONCURRENT_SCANS)


@contextmanager
def scan_slot():
    if not _scan_slots.acquire(timeout=SCAN_WAIT_SECONDS):
        raise AppError(503, "server_busy")
    try:
        yield
    finally:
        _scan_slots.release()


def _save(session: Session, user: User, kind: str, result: dict, latency_ms: int) -> int:
    row = Prediction(user_id=user.id, kind=kind, state=result["state"], confidence=result["confidence"],
                     latency_ms=latency_ms, thumbnail=result.pop("thumbnail"))
    session.add(row)
    session.commit()
    session.refresh(row)
    return row.id


@router.post("/predict")
@limiter.limit(settings.rate_limit_predict)
def predict_image(request: Request, file: UploadFile = File(...),
                  user: User = Depends(get_current_user), session: Session = Depends(get_session)):
    start = time.perf_counter()
    check_content_length(request, settings.max_image_bytes)
    data = read_limited(file, settings.max_image_bytes)
    image_kind(data)
    with scan_slot():
        result = pipeline.analyse_image(data)
    del data
    latency_ms = int((time.perf_counter() - start) * 1000)
    pid = _save(session, user, "image", result, latency_ms)
    return {"prediction_id": pid, **result, "latency_ms": latency_ms, "is_stub": inference.IS_STUB}


@router.post("/predict-clip")
@limiter.limit(settings.rate_limit_predict)
def predict_clip(request: Request, file: UploadFile = File(...),
                 user: User = Depends(get_current_user), session: Session = Depends(get_session)):
    start = time.perf_counter()
    check_content_length(request, settings.max_clip_bytes)
    data = read_limited(file, settings.max_clip_bytes)
    kind = clip_kind(data)
    with scan_slot():
        result = pipeline.analyse_clip(data, "." + kind, settings.max_clip_seconds)
    del data
    latency_ms = int((time.perf_counter() - start) * 1000)
    pid = _save(session, user, "clip", result, latency_ms)
    return {"prediction_id": pid, **result, "latency_ms": latency_ms, "is_stub": inference.IS_STUB}
