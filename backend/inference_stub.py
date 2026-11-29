"""Model interface for SignalSight.

STUB VERSION. Person A replaces the internals with the real pipeline
(YOLOv8n ONNX detector + MobileNetV2 ONNX state classifier) and sets IS_STUB = False.
The function signatures and output shape must NOT change.

predict() returns a list of dicts sorted by det_score descending. An empty
list means no traffic light was found:

    {"box": [x1, y1, x2, y2],   # ints, pixel coords in the input image
     "det_score": float,
     "state": "red" | "yellow" | "green",
     "confidence": float,
     "probs": {"red": f, "yellow": f, "green": f}}

Stub conventions (used by the tests):
  - all-black image  -> no detections
  - flat grey image  -> one detection with confidence 0.40
  - anything else    -> one detection, state and confidence derived from pixels
"""
from __future__ import annotations

import hashlib

import numpy as np

STATES = ("red", "yellow", "green")
IS_STUB = True


def load_models(model_dir: str = "model_weights") -> None:
    """Called once at app startup. The real version creates onnxruntime sessions."""
    return None


def _make(state_idx: int, conf: float, box: list[int], det_score: float = 0.9) -> dict:
    probs = {s: round((1.0 - conf) / 2.0, 4) for s in STATES}
    probs[STATES[state_idx]] = round(conf, 4)
    return {
        "box": [int(v) for v in box],
        "det_score": float(det_score),
        "state": STATES[state_idx],
        "confidence": round(float(conf), 4),
        "probs": probs,
    }


def predict(image_bgr: np.ndarray) -> list[dict]:
    h, w = image_bgr.shape[:2]
    if h < 32 or w < 32:
        return []

    mean = float(image_bgr.mean())
    std = float(image_bgr.std())
    if mean < 5:  # black image -> nothing found
        return []

    bw, bh = max(8, w // 12), max(16, h // 6)
    cx, cy = w // 2, h // 3
    box = [cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2]

    if std < 3:  # flat grey image -> low confidence path
        return [_make(0, 0.40, box)]

    digest = hashlib.md5(image_bgr[::16, ::16].tobytes()).digest()
    state_idx = digest[0] % 3
    conf = 0.70 + (digest[1] % 30) / 100.0  # 0.70 .. 0.99
    return [_make(state_idx, conf, box)]
