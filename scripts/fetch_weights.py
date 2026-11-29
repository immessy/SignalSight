"""Make sure model_weights/ has the real .onnx files, not Git LFS pointer stubs.

Some hosts (e.g. Render) may check out the repo without Git LFS, leaving ~130-byte pointer files.
This script, run during `docker build`, downloads the real files from GitHub's LFS media URL.
Set WEIGHTS_BASE_URL to use another location.
"""
import os
import sys
import urllib.request
from pathlib import Path

BASE = os.getenv("WEIGHTS_BASE_URL",
                 "https://media.githubusercontent.com/media/immessy/SignalSight/main/model_weights")
DIR = Path(__file__).resolve().parent.parent / "model_weights"
FILES = ["detector.onnx", "detector_coco.onnx", "classifier.onnx"]
MIN_BYTES = 1_000_000

for name in FILES:
    path = DIR / name
    if path.is_file() and path.stat().st_size >= MIN_BYTES:
        print(f"{name}: ok ({path.stat().st_size / 1e6:.1f} MB)")
        continue
    url = f"{BASE}/{name}"
    print(f"{name}: missing or LFS pointer, downloading {url}")
    DIR.mkdir(exist_ok=True)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    if tmp.stat().st_size < MIN_BYTES:
        sys.exit(f"{name}: download too small ({tmp.stat().st_size} bytes) - check WEIGHTS_BASE_URL")
    tmp.replace(path)
    print(f"{name}: downloaded ({path.stat().st_size / 1e6:.1f} MB)")
