"""Password hashing (bcrypt), JWT tokens (PyJWT) and the current-user dependency."""
from __future__ import annotations

import os
import re
from datetime import timedelta

import bcrypt
import jwt
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlmodel import Session

from backend.config import settings
from backend.db import User, get_session, utcnow
from backend.errors import AppError

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
ALGORITHM = "HS256"
_bearer = HTTPBearer(auto_error=False)


def normalise_email(email: str) -> str:
    email = (email or "").strip().lower()
    if not EMAIL_RE.match(email) or len(email) > 254:
        raise AppError(400, "bad_request", "Enter a valid email address.")
    return email


def check_password_rules(password: str) -> None:
    n = len((password or "").encode("utf-8"))
    if n < 8:
        raise AppError(400, "bad_request", "Password must be at least 8 characters.")
    if n > 72:
        raise AppError(400, "bad_request", "Password is too long. Use at most 72 characters.")


BCRYPT_ROUNDS = int(os.getenv("BCRYPT_ROUNDS", "10"))  # 10 is OWASP's minimum; 12 takes ~3 s on a 0.1-CPU host


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(BCRYPT_ROUNDS)).decode("utf-8")


# Used when the email is unknown, so a failed login takes the same time either way
# (otherwise response time reveals which emails have accounts).
_DUMMY_HASH = bcrypt.hashpw(b"dummy-password", bcrypt.gensalt(BCRYPT_ROUNDS)).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:  # e.g. password over 72 bytes
        return False


def create_token(user_id: int) -> str:
    now = utcnow()
    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(minutes=settings.access_token_expire_minutes),
    }
    return jwt.encode(payload, settings.secret_key, algorithm=ALGORITHM)


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
    session: Session = Depends(get_session),
) -> User:
    if creds is None or creds.scheme.lower() != "bearer":
        raise AppError(401, "unauthorized", "Please log in to continue.")
    try:
        payload = jwt.decode(creds.credentials, settings.secret_key, algorithms=[ALGORITHM])
        user_id = int(payload["sub"])
    except jwt.ExpiredSignatureError:
        raise AppError(401, "unauthorized", "Your session has expired. Please log in again.")
    except (jwt.PyJWTError, KeyError, ValueError):
        raise AppError(401, "unauthorized", "Please log in again.")
    user = session.get(User, user_id)
    if user is None:  # e.g. DB reset on Hugging Face restart
        raise AppError(401, "unauthorized", "Your account was not found. Please register or log in again.")
    return user
