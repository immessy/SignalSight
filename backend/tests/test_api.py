import numpy as np
import pytest

from backend.tests.conftest import auth, colourful_image, encode, register

IMAGE_FIELDS = {"prediction_id", "state", "confidence", "level", "message", "detections",
                "annotated_image", "latency_ms", "is_stub"}
CLIP_FIELDS = {"prediction_id", "state", "confidence", "level", "message", "frames_analyzed",
               "frames_with_signal", "votes", "agreement", "annotated_image", "latency_ms", "is_stub"}


def assert_error(r, status, code):
    assert r.status_code == status, r.text
    body = r.json()
    assert set(body) == {"error", "hint"}, body
    assert body["error"] == code
    assert body["hint"]


def upload_image(client, token, data, name="photo.jpg", mime="image/jpeg"):
    return client.post("/predict", files={"file": (name, data, mime)}, headers=auth(token))


def upload_clip(client, token, data, name="clip.mp4", mime="video/mp4"):
    return client.post("/predict-clip", files={"file": (name, data, mime)}, headers=auth(token))


# ---------- health / generic errors ----------

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": "stub"}


def test_docs_lists_every_endpoint(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ["/auth/register", "/auth/login", "/predict", "/predict-clip", "/history",
              "/history/{prediction_id}", "/feedback", "/health"]:
        assert p in paths


def test_unknown_route_404(client):
    assert_error(client.get("/does-not-exist"), 404, "not_found")


def test_frontend_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "SignalSight" in r.text


# ---------- auth ----------

def test_register_and_login(client):
    email, _ = register(client)
    r = client.post("/auth/login", json={"email": email.upper(), "password": "password123"})
    assert r.status_code == 200
    assert r.json()["token_type"] == "bearer" and r.json()["token"]


def test_duplicate_email_409(client):
    email, _ = register(client)
    r = client.post("/auth/register", json={"email": email, "password": "password123"})
    assert_error(r, 409, "email_taken")


def test_wrong_password_401(client):
    email, _ = register(client)
    r = client.post("/auth/login", json={"email": email, "password": "wrongpass1"})
    assert_error(r, 401, "unauthorized")


def test_no_token_401(client):
    assert_error(client.get("/history"), 401, "unauthorized")


def test_bad_token_401(client):
    assert_error(client.get("/history", headers=auth("not.a.token")), 401, "unauthorized")


def test_short_password_400(client):
    r = client.post("/auth/register", json={"email": "a@b.com", "password": "short"})
    assert_error(r, 400, "bad_request")


def test_password_over_72_bytes_400(client):
    r = client.post("/auth/register", json={"email": "long@b.com", "password": "x" * 73})
    assert_error(r, 400, "bad_request")


def test_invalid_email_400(client):
    r = client.post("/auth/register", json={"email": "not-an-email", "password": "password123"})
    assert_error(r, 400, "bad_request")


def test_validation_error_is_400_not_422(client):
    assert_error(client.post("/auth/register", json={"email": "x@y.com"}), 400, "bad_request")
    assert_error(client.post("/auth/login", content=b"{not json", headers={"Content-Type": "application/json"}),
                 400, "bad_request")


# ---------- /predict ----------

def test_valid_image_200(client, token):
    r = upload_image(client, token, encode(colourful_image()))
    assert r.status_code == 200, r.text
    body = r.json()
    assert IMAGE_FIELDS <= set(body)
    assert body["state"] in {"red", "yellow", "green"}
    assert body["level"] in {"ok", "unclear"}
    assert 0.5 <= body["confidence"] <= 1
    assert "safe" not in body["message"].lower()
    assert body["annotated_image"].startswith("data:image/jpeg;base64,")
    assert body["is_stub"] is True
    d = body["detections"][0]
    assert set(d) == {"box", "state", "confidence", "det_score"} and all(isinstance(v, int) for v in d["box"])


def test_png_image_200(client, token):
    r = upload_image(client, token, encode(colourful_image(), ".png"), "p.png", "image/png")
    assert r.status_code == 200, r.text


def test_fake_jpg_415(client, token):
    assert_error(upload_image(client, token, b"this is not an image at all" * 10), 415, "unsupported_type")


def test_corrupt_jpg_with_magic_415(client, token):
    assert_error(upload_image(client, token, b"\xff\xd8\xff" + b"\x00" * 500), 415, "unsupported_type")


def test_oversized_image_413(client, token):
    data = b"\xff\xd8\xff" + b"\x00" * (6 * 1024 * 1024)
    assert_error(upload_image(client, token, data), 413, "file_too_large")


def test_black_image_no_signal_422(client, token):
    black = np.zeros((240, 320, 3), np.uint8)
    assert_error(upload_image(client, token, encode(black, ".png"), "b.png", "image/png"), 422, "no_signal_found")


def test_grey_image_low_confidence_422(client, token):
    grey = np.full((240, 320, 3), 128, np.uint8)
    assert_error(upload_image(client, token, encode(grey, ".png"), "g.png", "image/png"), 422, "low_confidence")


def test_missing_file_400(client, token):
    assert_error(client.post("/predict", headers=auth(token)), 400, "bad_request")


def test_predict_needs_token(client):
    r = client.post("/predict", files={"file": ("a.jpg", encode(colourful_image()), "image/jpeg")})
    assert_error(r, 401, "unauthorized")


def test_large_image_is_downscaled(client, token):
    r = upload_image(client, token, encode(colourful_image(2400, 1800)))
    assert r.status_code == 200
    assert max(max(d["box"]) for d in r.json()["detections"]) <= 1600


# ---------- /predict-clip ----------

def test_valid_clip_200(client, token, short_clip):
    r = upload_clip(client, token, short_clip)
    assert r.status_code == 200, r.text
    body = r.json()
    assert CLIP_FIELDS <= set(body)
    assert body["frames_analyzed"] == 3 and body["frames_with_signal"] == 3
    assert sum(body["votes"].values()) == 3
    # stub state comes from a pixel hash, and video compression changes pixels per frame
    assert body["agreement"] == round(max(body["votes"].values()) / 3, 4)
    assert body["state"] in {"red", "yellow", "green", "uncertain"}
    assert body["annotated_image"].startswith("data:image/jpeg;base64,")


def test_agreeing_clip_ok(client, token, tmp_path, monkeypatch):
    from backend import inference
    from backend.tests.conftest import make_clip

    monkeypatch.setattr(inference, "predict", lambda img: [
        {"box": [10, 10, 40, 80], "det_score": 0.9, "state": "red", "confidence": 0.9, "probs": {}}])
    r = upload_clip(client, token, make_clip(str(tmp_path / "c.mp4"), 4))
    body = r.json()
    assert r.status_code == 200, r.text
    assert body["state"] == "red" and body["level"] == "ok" and body["agreement"] == 1.0
    assert body["votes"] == {"red": 4, "yellow": 0, "green": 0}


def test_clip_too_long_422(client, token, long_clip):
    assert_error(upload_clip(client, token, long_clip), 422, "clip_too_long")


def test_corrupt_clip_422(client, token):
    data = b"\x00\x00\x00\x18ftypmp42" + b"\x00garbage" * 2000
    assert_error(upload_clip(client, token, data), 422, "clip_unreadable")


def test_clip_wrong_type_415(client, token):
    assert_error(upload_clip(client, token, encode(colourful_image())), 415, "unsupported_type")


def test_black_clip_no_signal(client, token, tmp_path):
    from backend.tests.conftest import make_clip
    data = make_clip(str(tmp_path / "black.mp4"), 2, frame=np.zeros((120, 160, 3), np.uint8))
    assert_error(upload_clip(client, token, data), 422, "no_signal_found")


def test_disagreeing_clip_uncertain(client, token, tmp_path, monkeypatch):
    from backend import inference
    states = iter(["red", "green", "yellow", "red", "green"] * 5)

    def fake_predict(img):
        return [{"box": [10, 10, 40, 80], "det_score": 0.9, "state": next(states),
                 "confidence": 0.9, "probs": {}}]
    monkeypatch.setattr(inference, "predict", fake_predict)
    from backend.tests.conftest import make_clip
    r = upload_clip(client, token, make_clip(str(tmp_path / "c.mp4"), 3))
    assert r.status_code == 200, r.text
    assert r.json()["state"] == "uncertain" and r.json()["level"] == "unclear"


# ---------- history / feedback ----------

def test_history_only_own_items(client):
    _, t1 = register(client)
    _, t2 = register(client)
    p1 = upload_image(client, t1, encode(colourful_image(seed=5))).json()["prediction_id"]
    p2 = upload_image(client, t1, encode(colourful_image(seed=6))).json()["prediction_id"]
    h1 = client.get("/history", headers=auth(t1)).json()
    assert [i["id"] for i in h1] == [p2, p1]  # newest first
    assert set(h1[0]) == {"id", "kind", "state", "confidence", "latency_ms", "created_at", "thumbnail"}
    assert h1[0]["thumbnail"].startswith("data:image/jpeg;base64,")
    assert client.get("/history", headers=auth(t2)).json() == []


def test_failed_prediction_not_saved(client, token):
    upload_image(client, token, encode(np.zeros((240, 320, 3), np.uint8), ".png"), "b.png", "image/png")
    assert client.get("/history", headers=auth(token)).json() == []


def test_delete_own_200_other_404(client):
    _, t1 = register(client)
    _, t2 = register(client)
    pid = upload_image(client, t1, encode(colourful_image())).json()["prediction_id"]
    assert_error(client.delete(f"/history/{pid}", headers=auth(t2)), 404, "not_found")
    r = client.delete(f"/history/{pid}", headers=auth(t1))
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert client.get("/history", headers=auth(t1)).json() == []
    assert_error(client.delete(f"/history/{pid}", headers=auth(t1)), 404, "not_found")


def test_feedback_saved_and_upserted(client, token):
    from sqlmodel import Session, select

    from backend import db
    pid = upload_image(client, token, encode(colourful_image())).json()["prediction_id"]
    r = client.post("/feedback", json={"prediction_id": pid, "is_correct": True}, headers=auth(token))
    assert r.status_code == 200 and r.json() == {"ok": True}
    r = client.post("/feedback", json={"prediction_id": pid, "is_correct": False, "note": "was red"},
                    headers=auth(token))
    assert r.status_code == 200
    with Session(db.engine) as s:
        rows = s.exec(select(db.Feedback).where(db.Feedback.prediction_id == pid)).all()
    assert len(rows) == 1 and rows[0].is_correct is False and rows[0].note == "was red"
    # deleting the prediction removes its feedback
    client.delete(f"/history/{pid}", headers=auth(token))
    with Session(db.engine) as s:
        assert s.exec(select(db.Feedback).where(db.Feedback.prediction_id == pid)).all() == []


def test_feedback_on_others_prediction_404(client):
    _, t1 = register(client)
    _, t2 = register(client)
    pid = upload_image(client, t1, encode(colourful_image())).json()["prediction_id"]
    r = client.post("/feedback", json={"prediction_id": pid, "is_correct": True}, headers=auth(t2))
    assert_error(r, 404, "not_found")


def test_feedback_bad_body_400(client, token):
    assert_error(client.post("/feedback", json={"is_correct": "maybe"}, headers=auth(token)), 400, "bad_request")


# ---------- unit: rules ----------

@pytest.mark.parametrize("conf,level", [(0.95, "ok"), (0.80, "ok"), (0.79, "unclear"), (0.50, "unclear")])
def test_message_rules(conf, level):
    from backend.pipeline import message_for
    lv, msg = message_for("red", conf)
    assert lv == level and "red" in msg and "safe" not in msg.lower()


def test_message_rules_low():
    from backend.errors import AppError
    from backend.pipeline import message_for
    with pytest.raises(AppError):
        message_for("red", 0.49)


def test_headline_uses_score_times_area():
    from backend.pipeline import headline
    small_sure = {"box": [0, 0, 10, 10], "det_score": 0.99, "state": "red", "confidence": 0.9}
    big = {"box": [0, 0, 50, 50], "det_score": 0.5, "state": "green", "confidence": 0.9}
    assert headline([small_sure, big]) is big


def test_weak_secret_key_rejected():
    from backend.config import check_secret_key
    for bad in ["", "short", "change-me-to-a-long-random-string-xxxxxxxxxxxxx"]:
        with pytest.raises(RuntimeError):
            check_secret_key(bad)


def test_clip_temp_file_deleted(client, token, short_clip, tmp_path, monkeypatch):
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "t"))
    (tmp_path / "t").mkdir()
    upload_clip(client, token, short_clip)
    upload_clip(client, token, b"\x00\x00\x00\x18ftypmp42" + b"junk" * 100)
    assert list((tmp_path / "t").iterdir()) == []


def test_security_headers(client):
    r = client.get("/")
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert "default-src 'self'" in r.headers["Content-Security-Policy"]
    assert "Content-Security-Policy" not in client.get("/docs").headers


def test_rate_limit_key_uses_last_forwarded_ip():
    from starlette.requests import Request
    from backend.limiter import client_ip
    req = Request({"type": "http", "headers": [(b"x-forwarded-for", b"6.6.6.6, 1.2.3.4")], "client": ("10.0.0.1", 1)})
    assert client_ip(req) == "1.2.3.4"


def test_concurrent_scans_all_succeed(client, token):
    from concurrent.futures import ThreadPoolExecutor
    data = encode(colourful_image())
    with ThreadPoolExecutor(5) as ex:
        codes = list(ex.map(lambda _: upload_image(client, token, data).status_code, range(5)))
    assert codes == [200] * 5


def test_server_busy_503(client, token, monkeypatch):
    from backend.routes import predict
    monkeypatch.setattr(predict, "SCAN_WAIT_SECONDS", 0.01)
    predict._scan_slots.acquire()
    try:
        assert_error(upload_image(client, token, encode(colourful_image())), 503, "server_busy")
    finally:
        predict._scan_slots.release()
