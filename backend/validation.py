"""Upload checks: size limits while reading, and file type by magic bytes."""
from __future__ import annotations

from fastapi import Request, UploadFile

from backend.errors import AppError

CHUNK = 1024 * 1024
MULTIPART_SLACK = 64 * 1024  # multipart headers/boundaries on top of the file itself
MP4_BOXES = {b"ftyp", b"moov", b"mdat", b"wide", b"free"}


def check_content_length(request: Request, limit: int) -> None:
    raw = request.headers.get("content-length")
    if raw and raw.isdigit() and int(raw) > limit + MULTIPART_SLACK:
        raise AppError(413, "file_too_large")


def read_limited(file: UploadFile, limit: int) -> bytes:
    """Read in 1 MB chunks and stop as soon as the limit is passed."""
    parts, total = [], 0
    while True:
        chunk = file.file.read(CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise AppError(413, "file_too_large")
        parts.append(chunk)
    data = b"".join(parts)
    if not data:
        raise AppError(400, "bad_request", "The uploaded file is empty.")
    return data


def image_kind(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:4] == b"\x89PNG":
        return "png"
    raise AppError(415, "unsupported_type", "Unsupported file. Upload a JPG or PNG photo.")


def clip_kind(data: bytes) -> str:
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    if len(data) >= 8 and data[4:8] in MP4_BOXES:
        return "mp4"
    raise AppError(415, "unsupported_type", "Unsupported file. Upload an MP4, MOV or WebM clip.")
