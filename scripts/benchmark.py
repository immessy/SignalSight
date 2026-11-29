"""Latency benchmark: 20 image runs + 20 clip runs against any base URL.

    python scripts/benchmark.py --url https://<space>.hf.space --email bench@test.com --password benchpass123 \
        --image samples/red.jpg --clip samples/green.mp4

Cold start (first /health and first /predict after start or sleep) is recorded separately.
Writes evaluation/latency.json and evaluation/latency.md. Use --image/--clip with real signal
photos/clips; without them, generated media is used (the real model will then mostly answer 422).
"""
import argparse
import time

import httpx

from common import login, sample_clip, sample_image, save, stats


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, (time.perf_counter() - t) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--email", required=True)
    ap.add_argument("--password", required=True)
    ap.add_argument("--image")
    ap.add_argument("--clip")
    ap.add_argument("--runs", type=int, default=20)
    a = ap.parse_args()

    img, clip = sample_image(a.image), sample_clip(a.clip)
    with httpx.Client(base_url=a.url.rstrip("/"), timeout=120) as c:
        r, health_ms = timed(lambda: c.get("/health"))
        model = r.json().get("model")
        token = login(c, a.email, a.password)
        h = {"Authorization": f"Bearer {token}"}
        post_img = lambda: c.post("/predict", files={"file": ("p.jpg", img, "image/jpeg")}, headers=h)
        post_clip = lambda: c.post("/predict-clip", files={"file": ("c.mp4", clip, "video/mp4")}, headers=h)

        r, first_img_ms = timed(post_img)
        cold = {"health_ms": round(health_ms), "first_image_ms": round(first_img_ms), "first_image_status": r.status_code}

        results = {}
        for kind, fn in [("image", post_img), ("clip", post_clip)]:
            ms, server_ms, codes = [], [], {}
            for _ in range(a.runs):
                r, t = timed(fn)
                ms.append(t)
                codes[r.status_code] = codes.get(r.status_code, 0) + 1
                if r.status_code == 200:
                    server_ms.append(r.json()["latency_ms"])
            results[kind] = {"end_to_end": stats(ms), "server_reported": stats(server_ms), "status_codes": codes}
            print(kind, results[kind])

    out = {"url": a.url, "model": model, "cold_start": cold, **results}
    save("latency.json", out)
    rows = ["| Request | Runs | Median (ms) | p95 (ms) | Server median (ms) | Status codes |", "|---|---|---|---|---|---|"]
    for k in ("image", "clip"):
        e, s = results[k]["end_to_end"], results[k]["server_reported"]
        rows.append(f"| {k} | {e['n']} | {e['median_ms']} | {e['p95_ms']} | {s.get('median_ms', '-')} | {results[k]['status_codes']} |")
    rows.append(f"\nCold start: /health {cold['health_ms']} ms, first image {cold['first_image_ms']} ms. Model: {model}. URL: {a.url}")
    (save.__globals__["EVAL"] / "latency.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
