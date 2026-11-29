"""One error shape for every failure: {"error": code, "hint": text}."""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("signalsight")

HINTS = {
    "bad_request": "The request was not understood. Check the fields and try again.",
    "unauthorized": "Please log in again.",
    "not_found": "That item was not found.",
    "method_not_allowed": "This action is not allowed here.",
    "email_taken": "An account with this email already exists. Try logging in instead.",
    "file_too_large": "The file is too large. Use a smaller photo or a shorter clip.",
    "unsupported_type": "Unsupported file. Upload a JPG or PNG photo, or an MP4, MOV or WebM clip.",
    "no_signal_found": "No traffic signal found. Move closer, hold the phone steady and keep the signal in frame.",
    "low_confidence": "The signal could not be read clearly. Move closer, avoid glare and try again.",
    "clip_too_long": "The clip is too long. Record a shorter clip.",
    "clip_unreadable": "The clip could not be read. Record again in a common format (H.264 / 'Most Compatible' on iPhone).",
    "rate_limited": "Too many requests. Wait a minute and try again.",
    "server_busy": "The server is busy with other scans. Please try again in a few seconds.",
    "server_error": "Something went wrong on our side. Please try again.",
}

STATUS_TO_CODE = {
    400: "bad_request",
    401: "unauthorized",
    403: "unauthorized",
    404: "not_found",
    405: "method_not_allowed",
    413: "file_too_large",
    415: "unsupported_type",
    429: "rate_limited",
    503: "server_busy",
}


class AppError(Exception):
    def __init__(self, status: int, code: str, hint: str | None = None):
        self.status = status
        self.code = code
        self.hint = hint or HINTS.get(code, HINTS["server_error"])
        super().__init__(code)


def error_response(status: int, code: str, hint: str | None = None, headers=None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": code, "hint": hint or HINTS.get(code, HINTS["server_error"])},
        headers=headers,
    )


def register_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError):
        return error_response(exc.status, exc.code, exc.hint)

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        fields = sorted({str(e.get("loc", ["", "?"])[-1]) for e in exc.errors()})
        hint = "Missing or invalid field(s): " + ", ".join(fields) + "." if fields else None
        return error_response(400, "bad_request", hint)

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        code = STATUS_TO_CODE.get(exc.status_code, "server_error" if exc.status_code >= 500 else "bad_request")
        status = exc.status_code if exc.status_code < 500 else 500
        return error_response(status, code, headers=getattr(exc, "headers", None))

    @app.exception_handler(RateLimitExceeded)
    async def _rate(request: Request, exc: RateLimitExceeded):
        return error_response(429, "rate_limited")

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        log.exception("Unhandled error on %s", request.url.path)
        return error_response(500, "server_error")
