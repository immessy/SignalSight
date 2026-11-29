from fastapi import APIRouter

from backend import inference

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    return {"status": "ok", "model": "stub" if inference.IS_STUB else "real"}
