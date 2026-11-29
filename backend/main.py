"""SignalSight FastAPI app: routers, error handlers, static frontend."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend import inference
from backend.config import check_secret_key, settings
from backend.db import init_db
from backend.errors import register_handlers
from backend.limiter import limiter
from backend.routes import auth, feedback, health, history, predict

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("signalsight")

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

# Basic browser hardening. CSP: only our own scripts/styles; images may be data:/blob: (results, thumbnails).
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; "
        "media-src 'self' blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    ),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    check_secret_key(settings.secret_key)
    init_db(settings.db_path)
    inference.load_models(settings.model_dir)
    log.info("Started. model=%s", "stub" if inference.IS_STUB else "real")
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="SignalSight API", version="1.1", lifespan=lifespan)
    app.state.limiter = limiter
    register_handlers(app)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            if k == "Content-Security-Policy" and request.url.path.startswith(("/docs", "/redoc")):
                continue  # Swagger UI loads its JS/CSS from a CDN
            response.headers.setdefault(k, v)
        ms = int((time.perf_counter() - start) * 1000)
        log.info("%s %s %s %dms", request.method, request.url.path, response.status_code, ms)
        return response

    for r in (health.router, auth.router, predict.router, history.router, feedback.router):
        app.include_router(r)

    # Mounted last so API routes win. Unknown paths fall through to a 404 {error, hint}.
    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app


app = create_app()
