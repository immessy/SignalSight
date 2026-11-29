"""Reliability: 50 sequential + 5-concurrent image requests; counts failures.

    python scripts/reliability.py --url https://<space>.hf.space --email bench@test.com --password benchpass123 --image samples/red.jpg

A failure = network error, timeout or 5xx. 4xx answers (e.g. 422 no_signal_found, 429 rate_limited)
are handled responses and counted separately. Note: RATE_LIMIT_PREDICT (default 30/minute) will
return 429s during this test; raise it on the server while testing, or read 429s as "limiter works".
Writes evaluation/reliability.json, then merges everything into evaluation/RESULTS.md.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from common import EVAL, login, sample_image, save, stats


def one(c, h, img):
    t = time.perf_counter()
    try:
        r = c.post("/predict", files={"file": ("p.jpg", img, "image/jpeg")}, headers=h)
        return r.status_code, (time.perf_counter() - t) * 1000
    except httpx.HTTPError:
        return "error", (time.perf_counter() - t) * 1000


def summarise(res):
    codes = {}
    for code, _ in res:
        codes[str(code)] = codes.get(str(code), 0) + 1
    failures = sum(n for k, n in codes.items() if k == "error" or k.startswith("5"))
    return {"requests": len(res), "failures": failures, "success_rate": round(1 - failures / max(1, len(res)), 4),
            "status_codes": codes, "latency": stats([ms for _, ms in res])}


def write_results_md():
    lat = json.loads((EVAL / "latency.json").read_text()) if (EVAL / "latency.json").exists() else None
    rel = json.loads((EVAL / "reliability.json").read_text())
    lines = ["# Test results", ""]
    if lat:
        lines += ["## Latency", "", f"URL: {lat['url']} · model: {lat['model']}", "",
                  "| Request | Median (ms) | p95 (ms) |", "|---|---|---|"]
        for k in ("image", "clip"):
            e = lat[k]["end_to_end"]
            lines.append(f"| {k} | {e['median_ms']} | {e['p95_ms']} |")
        cs = lat["cold_start"]
        lines += ["", f"Cold start (recorded separately): /health {cs['health_ms']} ms, first image {cs['first_image_ms']} ms.", ""]
    lines += ["## Reliability", "", "| Test | Requests | Failures | Success rate | Status codes |", "|---|---|---|---|---|"]
    for k in ("sequential", "concurrent_5"):
        r = rel[k]
        lines.append(f"| {k} | {r['requests']} | {r['failures']} | {r['success_rate']:.1%} | {r['status_codes']} |")
    (EVAL / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("wrote evaluation/RESULTS.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--email", required=True)
    ap.add_argument("--password", required=True)
    ap.add_argument("--image")
    ap.add_argument("--sequential", type=int, default=50)
    ap.add_argument("--concurrent", type=int, default=5)
    ap.add_argument("--concurrent-total", type=int, default=25)
    a = ap.parse_args()
    img = sample_image(a.image)
    with httpx.Client(base_url=a.url.rstrip("/"), timeout=120,
                      limits=httpx.Limits(max_connections=a.concurrent)) as c:
        h = {"Authorization": f"Bearer {login(c, a.email, a.password)}"}
        seq = [one(c, h, img) for _ in range(a.sequential)]
        with ThreadPoolExecutor(a.concurrent) as ex:
            conc = list(ex.map(lambda _: one(c, h, img), range(a.concurrent_total)))
    out = {"url": a.url, "sequential": summarise(seq), "concurrent_5": summarise(conc)}
    print(json.dumps(out, indent=2))
    save("reliability.json", out)
    write_results_md()


if __name__ == "__main__":
    main()
