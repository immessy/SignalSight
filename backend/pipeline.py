"""Image/clip processing around inference.predict: decode, rules, voting, annotation."""
from __future__ import annotations

import base64
import io
import os
import tempfile
from collections import Counter

import cv2
import numpy as np
from PIL import Image

from backend import inference
from backend.errors import AppError

MAX_SIDE = 1600
MAX_PIXELS = 40_000_000
THUMB_SIDE = 160
MAX_CLIP_FRAMES = 15
STATES = ("red", "yellow", "green")
BOX_COLOURS = {"red": (0, 0, 255), "yellow": (0, 215, 255), "green": (0, 200, 0)}  # BGR


# ---------- image helpers ----------

def decode_image(data: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
    except Image.DecompressionBombError:
        raise AppError(413, "file_too_large", "The image has too many pixels. Use a normal phone photo.")
    except Exception:
        raise AppError(415, "unsupported_type", "The image could not be read. Upload a JPG or PNG photo.")
    if w * h > MAX_PIXELS:
        raise AppError(413, "file_too_large", "The image has too many pixels. Use a normal phone photo.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise AppError(415, "unsupported_type", "The image could not be read. Upload a JPG or PNG photo.")
    return downscale(img, MAX_SIDE)


def downscale(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return img
    return cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def to_data_url(img: np.ndarray, quality: int = 80) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def thumbnail(img: np.ndarray) -> str:
    return to_data_url(downscale(img, THUMB_SIDE), quality=70)


def headline(dets: list[dict]) -> dict | None:
    """Detection maximising det_score * box_area."""
    def score(d):
        x1, y1, x2, y2 = d["box"]
        return d["det_score"] * max(0, x2 - x1) * max(0, y2 - y1)
    return max(dets, key=score) if dets else None


def message_for(state: str, confidence: float) -> tuple[str, str]:
    """Return (level, message) or raise low_confidence."""
    pct = round(confidence * 100)
    if confidence >= 0.80:
        return "ok", f"Signal appears {state} ({pct}%). Verify before crossing."
    if confidence >= 0.50:
        return "unclear", f"Unclear. Possibly {state} ({pct}%)."
    raise AppError(422, "low_confidence")


def annotate(img: np.ndarray, dets: list[dict], best: dict | None) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    thick = max(2, round(max(h, w) / 400))
    font_scale = max(0.5, max(h, w) / 1000)
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        colour = BOX_COLOURS.get(d["state"], (255, 255, 255))
        t = thick * 2 if d is best else thick
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, t)
        label = f"{d['state'].upper()} {round(d['confidence'] * 100)}%"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        ty = y1 - 6 if y1 - th - 10 > 0 else min(h - 2, y2 + th + 8)
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 6, ty + base), (0, 0, 0), -1)
        cv2.putText(out, label, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


def det_public(d: dict) -> dict:
    return {"box": [int(v) for v in d["box"]], "state": d["state"],
            "confidence": round(float(d["confidence"]), 4), "det_score": round(float(d["det_score"]), 4)}


# ---------- image ----------

def analyse_image(data: bytes) -> dict:
    img = decode_image(data)
    dets = inference.predict(img)
    best = headline(dets)
    if best is None:
        raise AppError(422, "no_signal_found")
    conf = float(best["confidence"])
    level, message = message_for(best["state"], conf)
    annotated = annotate(img, dets, best)
    return {
        "state": best["state"], "confidence": round(conf, 4), "level": level, "message": message,
        "detections": [det_public(d) for d in dets],
        "annotated_image": to_data_url(annotated), "thumbnail": thumbnail(annotated),
    }


# ---------- clip ----------

def _sample_frames(path: str, max_seconds: float) -> list[np.ndarray]:
    """Return ~1 frame per second (max 15). Raise clip_too_long / clip_unreadable."""
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise AppError(422, "clip_unreadable")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        meta_ok = 0 < fps < 1000 and count > 0
        if meta_ok and count / fps > max_seconds + 0.25:
            raise AppError(422, "clip_too_long")
        step_fps = fps if 0 < fps < 1000 else 30.0

        frames, idx, next_t = [], 0, 0.0
        while True:
            if not cap.grab():
                break
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0
            t = pos_ms / 1000.0 if pos_ms > 0 else idx / step_fps
            if t > max_seconds + 0.25:
                raise AppError(422, "clip_too_long")
            if t + 1e-6 >= next_t and len(frames) < MAX_CLIP_FRAMES:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    frames.append(frame)
                    next_t += 1.0
            idx += 1
            if meta_ok and len(frames) >= MAX_CLIP_FRAMES:
                break  # duration already validated from metadata
        if not frames:
            raise AppError(422, "clip_unreadable")
        return frames
    finally:
        cap.release()


def analyse_clip(data: bytes, suffix: str, max_seconds: float) -> dict:
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        frames = _sample_frames(path, max_seconds)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

    per_frame = []  # (frame, dets, best)
    for frame in frames:
        frame = downscale(frame, MAX_SIDE)
        dets = inference.predict(frame)
        best = headline(dets)
        if best is not None:
            per_frame.append((frame, dets, best))

    if not per_frame:
        raise AppError(422, "no_signal_found")

    votes = Counter(b["state"] for _, _, b in per_frame)
    top_state, top_votes = max(votes.items(), key=lambda kv: (kv[1], -STATES.index(kv[0])))
    agreement = top_votes / len(per_frame)
    winners = [p for p in per_frame if p[2]["state"] == top_state]
    conf = float(np.mean([p[2]["confidence"] for p in winners]))

    if agreement < 0.60:
        state, level = "uncertain", "unclear"
        message = "Frames disagree. Try a steadier, closer clip."
    else:
        if conf < 0.50:
            raise AppError(422, "low_confidence")
        state = top_state
        level, message = message_for(state, conf)

    frame, dets, best = max(winners, key=lambda p: p[2]["confidence"])
    annotated = annotate(frame, dets, best)
    return {
        "state": state, "confidence": round(conf, 4), "level": level, "message": message,
        "frames_analyzed": len(frames), "frames_with_signal": len(per_frame),
        "votes": {s: votes.get(s, 0) for s in STATES}, "agreement": round(agreement, 4),
        "annotated_image": to_data_url(annotated), "thumbnail": thumbnail(annotated),
    }
