from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from backend.auth import get_current_user
from backend.db import Feedback, Prediction, User, get_session, utcnow
from backend.errors import AppError

router = APIRouter(tags=["feedback"])


class FeedbackIn(BaseModel):
    prediction_id: int
    is_correct: bool
    note: Optional[str] = Field(default=None, max_length=500)


@router.post("/feedback")
def give_feedback(body: FeedbackIn, user: User = Depends(get_current_user),
                  session: Session = Depends(get_session)):
    pred = session.get(Prediction, body.prediction_id)
    if pred is None or pred.user_id != user.id:
        raise AppError(404, "not_found", "That prediction was not found.")
    row = session.exec(select(Feedback).where(Feedback.prediction_id == body.prediction_id)).first()
    if row is None:
        row = Feedback(prediction_id=body.prediction_id, user_id=user.id,
                       is_correct=body.is_correct, note=body.note)
    else:  # one feedback per prediction: update it
        row.is_correct, row.note, row.created_at = body.is_correct, body.note, utcnow()
    session.add(row)
    session.commit()
    return {"ok": True}
