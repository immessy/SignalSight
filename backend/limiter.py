"""slowapi limiter keyed on the real client IP (HF Spaces sits behind a proxy)."""
from __future__ import annotations

from fastapi import Request
from slowapi import Limiter


def client_ip(request: Request) -> str:
    # The host's proxy (Render / HF) APPENDS the real client IP, so use the LAST entry.
    # The first entries can be set by the client and would let anyone dodge the rate limit.
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


limiter = Limiter(key_func=client_ip)
