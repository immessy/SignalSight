"""Model interface for SignalSight (real pipeline, onnxruntime only).

Stage 1 - detector: YOLOv8n (COCO-pretrained, class 9 "traffic light"), exported to ONNX.
Stage 2 - classifier: MobileNetV2 fine-tuned on LISA traffic-light crops -> red / yellow / green.

If the .onnx files are missing, falls back to the stub (inference_stub.py) and IS_STUB stays True,
so tests and local dev work without weights. /health shows which one is active.

predict() returns a list of dicts sorted by det_score descending (empty list = nothing found):
    {"box": [x1, y1, x2, y2], "det_score": float, "state": "red"|"yellow"|"green",
     "confidence": float, "probs": {"red": f, "yellow": f, "green": f}}
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
import numpy as np

from backend import inference_stub

log = logging.getLogger("signalsight")

STATES = ("red", "yellow", "green")  # classifier output order (must match training)
IS_STUB = True

DET_FILE = "detector.onnx"            # fine-tuned on LISA + CCF (dash-cam): good at small, far lights
COCO_FILE = "detector_coco.onnx"      # COCO-pretrained: good at large, close-up lights (phone photos)
CLS_FILE = "classifier.onnx"
DET_SIZE = 640
COCO_TRAFFIC_LIGHT = 9
DET_CONF = float(os.getenv("DET_CONF", "0.25"))
COCO_CONF = float(os.getenv("COCO_CONF", "0.40"))  # stricter: the COCO model makes more false positives on street scenes
NMS_IOU = 0.45
MIN_BOX_PX = 4
CLS_SIZE = 96      # must match training notebook
CROP_PAD = 0.15    # must match training notebook

_det = None
_cls = None
_det_size = DET_SIZE
_coco = None  # optional second detector (session, input size)


def load_models(model_dir: str = "model_weights") -> None:
    global _det, _cls, IS_STUB, _det_size, _coco
    det_path, cls_path = Path(model_dir) / DET_FILE, Path(model_dir) / CLS_FILE
    if not (det_path.is_file() and cls_path.is_file()):
        log.warning("Model files not found in %s; using STUB model", model_dir)
        IS_STUB = True
        return
    if min(det_path.stat().st_size, cls_path.stat().st_size) < 1_000_000:
        log.error("Model files in %s look like Git LFS pointers (run `git lfs pull`); using STUB model", model_dir)
        IS_STUB = True
        return
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Small hosts (Render free = 0.1 CPU) report the host's many cores; too many threads thrash.
    threads = int(os.getenv("ORT_THREADS", "1"))
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    # Free hosts have 512 MB RAM: don't keep a growing memory arena between requests.
    opts.enable_cpu_mem_arena = os.getenv("ORT_MEM_ARENA", "0") == "1"
    opts.enable_mem_pattern = False
    providers = ["CPUExecutionProvider"]
    _det = ort.InferenceSession(str(det_path), opts, providers=providers)
    _cls = ort.InferenceSession(str(cls_path), opts, providers=providers)
    shape = _det.get_inputs()[0].shape  # [1, 3, H, W]; fine-tuned model may use 960
    _det_size = shape[2] if isinstance(shape[2], int) else DET_SIZE
    coco_path = Path(model_dir) / COCO_FILE
    if coco_path.is_file() and coco_path.stat().st_size >= 1_000_000:
        c = ort.InferenceSession(str(coco_path), opts, providers=providers)
        cs = c.get_inputs()[0].shape
        _coco = (c, cs[2] if isinstance(cs[2], int) else DET_SIZE)
    else:
        _coco = None
    IS_STUB = False
    log.info("Loaded real models from %s", model_dir)


# ---------- shared preprocessing (the training notebook uses the same crop logic) ----------

def crop_light(image_bgr: np.ndarray, box, pad: float = CROP_PAD, size: int = CLS_SIZE) -> np.ndarray:
    """Pad the box, crop, resize to size x size, return RGB float32 CHW in [0, 1]."""
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, int(round(x1 - pad * bw)))
    y1 = max(0, int(round(y1 - pad * bh)))
    x2 = min(w, int(round(x2 + pad * bw)))
    y2 = min(h, int(round(y2 + pad * bh)))
    crop = image_bgr[y1:y2, x1:x2]
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return crop.transpose(2, 0, 1)


def _letterbox(img: np.ndarray, size: int = DET_SIZE):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


def _raw_detect(sess, size: int, image_bgr: np.ndarray, conf: float):
    """One detector pass: candidate boxes [x, y, w, h] in original pixels and their scores."""
    canvas, r, left, top = _letterbox(image_bgr, size)
    x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]  # (4 + n_classes, N)
    # COCO model: 80 classes, use "traffic light" (9). Fine-tuned single-class model: use 0.
    cls_idx = COCO_TRAFFIC_LIGHT if out.shape[0] == 84 else 0
    scores = out[4 + cls_idx]
    keep = scores >= conf
    if not np.any(keep):
        return [], []
    cx, cy, bw, bh = out[0][keep], out[1][keep], out[2][keep], out[3][keep]
    rects = [[float((a - c / 2 - left) / r), float((b - d / 2 - top) / r), float(c / r), float(d / r)]
             for a, b, c, d in zip(cx, cy, bw, bh)]
    return rects, scores[keep].astype(float).tolist()


def _detect(image_bgr: np.ndarray) -> list[tuple[list[int], float]]:
    """Run the fine-tuned detector (and the COCO one, if present), merge with class-agnostic NMS."""
    h, w = image_bgr.shape[:2]
    rects, scores = _raw_detect(_det, _det_size, image_bgr, DET_CONF)
    if _coco is not None:
        r2, s2 = _raw_detect(_coco[0], _coco[1], image_bgr, COCO_CONF)
        rects, scores = rects + r2, scores + s2
    if not rects:
        return []
    idx = cv2.dnn.NMSBoxes(rects, scores, DET_CONF, NMS_IOU)
    results = []
    for i in np.array(idx).flatten():
        bx, by, bwi, bhi = rects[i]
        box = [int(max(0, bx)), int(max(0, by)), int(min(w, bx + bwi)), int(min(h, by + bhi))]
        if box[2] - box[0] >= MIN_BOX_PX and box[3] - box[1] >= MIN_BOX_PX:
            results.append((box, float(scores[i])))
    return results


def _classify(image_bgr: np.ndarray, boxes: list[list[int]]) -> np.ndarray:
    batch = np.stack([crop_light(image_bgr, b) for b in boxes]).astype(np.float32)
    probs = _cls.run(None, {_cls.get_inputs()[0].name: batch})[0]  # (N, 3) softmax
    return probs


def predict(image_bgr: np.ndarray) -> list[dict]:
    if IS_STUB:
        return inference_stub.predict(image_bgr)
    dets = _detect(image_bgr)
    if not dets:
        return []
    probs = _classify(image_bgr, [b for b, _ in dets])
    out = []
    for (box, det_score), p in zip(dets, probs):
        k = int(np.argmax(p))
        out.append({
            "box": [int(v) for v in box],
            "det_score": round(det_score, 4),
            "state": STATES[k],
            "confidence": round(float(p[k]), 4),
            "probs": {s: round(float(p[i]), 4) for i, s in enumerate(STATES)},
        })
    out.sort(key=lambda d: d["det_score"], reverse=True)
    return out
