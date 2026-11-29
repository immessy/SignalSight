import os
import tempfile
import uuid

import cv2
import numpy as np
import pytest

_TMP = tempfile.mkdtemp(prefix="signalsight-test-")
os.environ.update({
    "SECRET_KEY": "test-secret-key-that-is-long-enough-1234567890",
    "DB_PATH": os.path.join(_TMP, "test.db"),
    "MODEL_DIR": os.path.join(_TMP, "no-weights"),  # forces the stub
    "MAX_IMAGE_MB": "5",
    "MAX_CLIP_MB": "20",
    "MAX_CLIP_SECONDS": "5",
    "RATE_LIMIT_AUTH": "1000/minute",
    "RATE_LIMIT_PREDICT": "1000/minute",
})

from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


def register(client, email=None, password="password123"):
    email = email or f"u{uuid.uuid4().hex[:10]}@test.com"
    r = client.post("/auth/register", json={"email": email, "password": password})
    assert r.status_code == 201, r.text
    return email, r.json()["token"]


@pytest.fixture
def token(client):
    return register(client)[1]


def auth(token):
    return {"Authorization": f"Bearer {token}"}


# ---------- generated media ----------

def colourful_image(w=320, h=240, seed=1):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    cv2.circle(img, (w // 2, h // 3), 20, (0, 255, 0), -1)
    return img


def encode(img, ext=".jpg"):
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return buf.tobytes()


def make_clip(path, seconds, fps=10, frame=None):
    frame = colourful_image(160, 120) if frame is None else frame
    h, w = frame.shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened()
    for _ in range(int(seconds * fps)):
        vw.write(frame)
    vw.release()
    with open(path, "rb") as f:
        return f.read()


@pytest.fixture
def short_clip(tmp_path):
    return make_clip(str(tmp_path / "short.mp4"), seconds=3)


@pytest.fixture
def long_clip(tmp_path):
    return make_clip(str(tmp_path / "long.mp4"), seconds=8)
