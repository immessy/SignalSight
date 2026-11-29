"""Checks the real ONNX pipeline against the model interface in backend/inference.py.
Runs only when model_weights/ has detector.onnx and classifier.onnx."""
from pathlib import Path

import numpy as np
import pytest

WEIGHTS = Path(__file__).resolve().parents[2] / "model_weights"
pytestmark = pytest.mark.skipif(
    not all((WEIGHTS / f).is_file() and (WEIGHTS / f).stat().st_size > 1_000_000 for f in ("detector.onnx", "classifier.onnx")),
    reason="real model weights not present (or only Git LFS pointers)")


def test_real_interface():
    from backend import inference
    inference.load_models(str(WEIGHTS))
    try:
        assert inference.IS_STUB is False
        rng = np.random.default_rng(0)
        for img in [rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8), np.zeros((480, 640, 3), np.uint8)]:
            out = inference.predict(img)
            assert isinstance(out, list)
            assert [d["det_score"] for d in out] == sorted([d["det_score"] for d in out], reverse=True)
            for d in out:
                assert set(d) == {"box", "det_score", "state", "confidence", "probs"}
                assert all(isinstance(v, int) for v in d["box"]) and len(d["box"]) == 4
                assert d["state"] in {"red", "yellow", "green"} and 0 <= d["confidence"] <= 1
                assert set(d["probs"]) == {"red", "yellow", "green"}
    finally:
        inference.IS_STUB = True  # other tests use the stub
