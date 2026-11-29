"""Shared helpers for benchmark.py and reliability.py."""
from __future__ import annotations

import json
import statistics
import tempfile
from pathlib import Path

import cv2
import httpx
import numpy as np

EVAL = Path(__file__).resolve().parent.parent / "evaluation"
EVAL.mkdir(exist_ok=True)


def login(client: httpx.Client, email: str, password: str) -> str:
    r = client.post("/auth/login", json={"email": email, "password": password})
    if r.status_code == 401:  # first run: create the test account
        r = client.post("/auth/register", json={"email": email, "password": password})
    r.raise_for_status()
    return r.json()["token"]


def sample_image(path: str | None) -> bytes:
    if path:
        return Path(path).read_bytes()
    img = np.random.default_rng(0).integers(0, 255, (960, 1280, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def sample_clip(path: str | None, seconds: int = 5) -> bytes:
    if path:
        return Path(path).read_bytes()
    img = np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    tmp = Path(tempfile.mkdtemp()) / "clip.mp4"
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 15, (640, 480))
    for _ in range(seconds * 15):
        vw.write(img)
    vw.release()
    return tmp.read_bytes()


def stats(ms: list[float]) -> dict:
    if not ms:
        return {"n": 0}
    s = sorted(ms)
    p95 = s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]
    return {"n": len(s), "median_ms": round(statistics.median(s)), "p95_ms": round(p95),
            "min_ms": round(s[0]), "max_ms": round(s[-1])}


def save(name: str, data: dict) -> None:
    (EVAL / name).write_text(json.dumps(data, indent=2))
    print(f"wrote evaluation/{name}")
