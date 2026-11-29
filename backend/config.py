"""Settings loaded from environment variables (and .env for local dev)."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    secret_key: str
    access_token_expire_minutes: int
    db_path: str
    model_dir: str
    max_image_mb: float
    max_clip_mb: float
    max_clip_seconds: float
    cors_origins: list[str]
    rate_limit_auth: str
    rate_limit_predict: str

    @property
    def max_image_bytes(self) -> int:
        return int(self.max_image_mb * 1024 * 1024)

    @property
    def max_clip_bytes(self) -> int:
        return int(self.max_clip_mb * 1024 * 1024)


def load_settings() -> Settings:
    origins = os.getenv("CORS_ORIGINS", "http://localhost:7860,http://127.0.0.1:7860")
    return Settings(
        secret_key=os.getenv("SECRET_KEY", ""),
        access_token_expire_minutes=int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "90")),
        db_path=os.getenv("DB_PATH", "./data/app.db"),
        model_dir=os.getenv("MODEL_DIR", "model_weights"),
        max_image_mb=float(os.getenv("MAX_IMAGE_MB", "5")),
        max_clip_mb=float(os.getenv("MAX_CLIP_MB", "20")),
        max_clip_seconds=float(os.getenv("MAX_CLIP_SECONDS", "15")),
        cors_origins=[o.strip() for o in origins.split(",") if o.strip()],
        rate_limit_auth=os.getenv("RATE_LIMIT_AUTH", "10/minute"),
        rate_limit_predict=os.getenv("RATE_LIMIT_PREDICT", "30/minute"),
    )


def check_secret_key(key: str) -> None:
    """Refuse to start with a missing or weak SECRET_KEY."""
    if not key or len(key) < 32 or key.lower().startswith("change-me"):
        raise RuntimeError(
            "SECRET_KEY is missing or weak. Set a random string of at least 32 characters "
            "(e.g. python -c \"import secrets; print(secrets.token_urlsafe(48))\")."
        )


settings = load_settings()
