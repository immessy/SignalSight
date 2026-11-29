from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlmodel import Session, select

from backend.auth import _DUMMY_HASH, check_password_rules, create_token, hash_password, normalise_email, verify_password
from backend.config import settings
from backend.db import User, get_session
from backend.errors import AppError
from backend.limiter import limiter

router = APIRouter(prefix="/auth", tags=["auth"])


class Credentials(BaseModel):
    email: str
    password: str


class TokenOut(BaseModel):
    token: str
    token_type: str = "bearer"


@router.post("/register", status_code=201, response_model=TokenOut)
@limiter.limit(settings.rate_limit_auth)
def register(request: Request, body: Credentials, session: Session = Depends(get_session)):
    email = normalise_email(body.email)
    check_password_rules(body.password)
    if session.exec(select(User).where(User.email == email)).first():
        raise AppError(409, "email_taken")
    user = User(email=email, password_hash=hash_password(body.password))
    session.add(user)
    session.commit()
    session.refresh(user)
    return JSONResponse(status_code=201, content={"token": create_token(user.id), "token_type": "bearer"})


@router.post("/login", response_model=TokenOut)
@limiter.limit(settings.rate_limit_auth)
def login(request: Request, body: Credentials, session: Session = Depends(get_session)):
    email = (body.email or "").strip().lower()
    user = session.exec(select(User).where(User.email == email)).first()
    ok = verify_password(body.password, user.password_hash if user else _DUMMY_HASH)
    if user is None or not ok:
        raise AppError(401, "unauthorized", "Email or password is wrong.")
    return {"token": create_token(user.id), "token_type": "bearer"}
