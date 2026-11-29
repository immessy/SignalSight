from fastapi import APIRouter, Depends
from sqlmodel import Session, col, delete, select

from backend.auth import get_current_user
from backend.db import Feedback, Prediction, User, get_session, iso
from backend.errors import AppError

router = APIRouter(tags=["history"])
HISTORY_LIMIT = 100  # newest 100 only, so the response never grows without bound


@router.get("/history")
def list_history(user: User = Depends(get_current_user), session: Session = Depends(get_session)):
    rows = session.exec(
        select(Prediction).where(Prediction.user_id == user.id)
        .order_by(col(Prediction.created_at).desc(), col(Prediction.id).desc())
        .limit(HISTORY_LIMIT)
    ).all()
    return [{"id": r.id, "kind": r.kind, "state": r.state, "confidence": r.confidence,
             "latency_ms": r.latency_ms, "created_at": iso(r.created_at), "thumbnail": r.thumbnail}
            for r in rows]


@router.delete("/history/{prediction_id}")
def delete_history(prediction_id: int, user: User = Depends(get_current_user),
                   session: Session = Depends(get_session)):
    row = session.get(Prediction, prediction_id)
    if row is None or row.user_id != user.id:
        raise AppError(404, "not_found", "That history item was not found.")
    session.exec(delete(Feedback).where(Feedback.prediction_id == prediction_id))
    session.delete(row)
    session.commit()
    return {"ok": True}
