# SignalSight 🚦

**Read a traffic signal from a photo or short video, for blind, low-vision, high-power-glasses and colour-blind pedestrians and cyclists.**

SignalSight is a web app. You point your phone at a traffic signal, take a photo or a 2–5 second clip, and the app tells you whether the signal looks **red, yellow or green**. It says this in words, shows which lamp is lit (top, middle or bottom), and can read the result aloud.

> ⚠️ **SignalSight is an assistive aid, not a safety system.** It can be wrong. It never says "safe to cross". Always check the signal and traffic yourself.

CDS301 Deep Learning project, Sai University (B.Tech).

- **Live app:** https://signalsight-kb0e.onrender.com
- **API docs:** `/docs` on the live app

---

## Contents
1. [The problem](#the-problem)
2. [How it works](#how-it-works)
3. [Model results](#model-results)
4. [Features](#features)
5. [Repository layout](#repository-layout)
6. [Run it locally](#run-it-locally)
7. [Configuration](#configuration)
8. [API](#api)
9. [Training the models](#training-the-models)
10. [Testing and measurements](#testing-and-measurements)
11. [Deployment](#deployment)
12. [Privacy, security and ethics](#privacy-security-and-ethics)
13. [Limitations and next steps](#limitations-and-next-steps)
14. [Data and model credits](#data-and-model-credits)

---

## The problem
Reading a traffic signal is hard for many people: **blind** people cannot see it at all (India has about 4.8 million, plus 29 million with moderate or severe visual impairment); **low-vision** people see only a blur at a distance; people with **high myopia** (high-power glasses, heading towards ~1 billion worldwide by 2050) struggle with distant signals at night, in glare or without their glasses; and about **1 in 12 men** have colour-vision deficiency and find it hard to tell red from green. SignalSight reads the answer aloud automatically, so it works without looking at the screen. Existing help (audible crossing signals) is missing at most junctions.

A simple colour rule is not enough: glare, night lighting, LED flicker, blur, and different signal designs break it. In our tests, a hand-written HSV colour rule reached only **76.6% accuracy on daytime images**, while the deep-learning classifier reached **99.4%**.

## How it works

```
Phone browser ──► FastAPI backend ──► validate file ──► preprocess (resize, sample clip frames)
                                                              │
                         ┌────────────────────────────────────┘
                         ▼
              1. Detectors: YOLOv8n fine-tuned (small/far lights)
                 + YOLOv8n COCO (large/close lights), merged → boxes
              2. Classifier: MobileNetV2 (fine-tuned) → red / yellow / green per box
                         │
                         ▼
        pick headline light (largest × most confident) → confidence rules → message
        (clips: 1 frame per second, majority vote, agreement check)
                         │
                         ▼
        annotated image + result ──► SQLite (result + 160 px thumbnail only) ──► browser
```

- **Two-stage model.** Detectors find every traffic light, then a small classifier reads each one. Each model does one job well and all run fast on a free CPU.
- **Two detectors, merged.** The fine-tuned detector was trained on dash-cam images, where lights are small and far away, so it missed large close-up lights in phone photos. The original COCO-pretrained YOLOv8n is good at those. Both run and their boxes are merged (non-maximum suppression); the COCO model uses a stricter threshold (0.40) to limit false positives.
- **Both models run with onnxruntime** (no PyTorch on the server), so the app runs on a small free CPU server.
- **Confidence rules.** 80% or more → "Signal appears red (91%). Verify before crossing." 50–80% → "Unclear. Possibly red (70%)." Below 50% → asked to try again.
- **Clips.** Up to 15 frames (1 per second) are checked. If fewer than 60% of frames agree, the answer is "uncertain".

## Model results
All numbers are on **held-out test data that the models never saw in training**. LISA test data are whole separate video sequences, not random frames, so near-duplicate frames cannot leak between train and test.

**State classifier (MobileNetV2)**, 7,406 test crops:

| Test set | MobileNetV2 accuracy / macro-F1 | HSV colour-rule baseline accuracy / macro-F1 |
|---|---|---|
| All | **0.990 / 0.978** | 0.918 / 0.905 |
| LISA (US, day + night) | **0.992 / 0.981** | 0.915 / 0.910 |
| LISA daytime only | **0.994** | 0.766 |
| CCF BDCI (dash-cam, incl. crosswalk signals) | **0.978 / 0.932** | 0.939 / 0.812 |

Weakest class: yellow on CCF (F1 0.83). CCF has very few yellow examples (77 for training).

**Detector (YOLOv8n)**, fine-tuned on LISA + CCF BDCI, tested on held-out frames from each:

| Test set | Detector | AP@0.5 | Precision | Recall | CPU time / frame |
|---|---|---|---|---|---|
| LISA (400 frames) | Pretrained on COCO (640 px) | 0.079 | 0.268 | 0.135 | 108 ms |
| LISA (400 frames) | **Fine-tuned (960 px)** | **0.547** | **0.757** | **0.521** | 247 ms |
| CCF BDCI | Pretrained on COCO (640 px) | 0.182 | 0.692 | 0.151 | 110 ms |
| CCF BDCI | **Fine-tuned (960 px)** | **0.702** | **0.804** | **0.683** | 251 ms |

Fine-tuning raised AP@0.5 about 7× on LISA and 4× on CCF.

Full outputs (confusion matrices, example galleries, training curves): [`evaluation/`](evaluation/).

## Features
- **Log in / create account** (email and password).
- **Scan:** take a photo or record a clip with the phone camera, or upload a file. Photos are resized in the browser before upload, so large phone photos upload quickly.
- **Result screen:**
  - the colour in large text;
  - a lamp diagram showing which position is lit, so it doesn't rely on colour alone;
  - a Clear / Unclear badge, the confidence bar and the message;
  - the photo with each detected light boxed and labelled.
- **Read aloud:** a button, plus an optional setting that reads every result aloud automatically.
- **Clip results:** frame-by-frame votes and the agreement percentage.
- **Feedback:** "Was this right?" yes/no, with an optional note.
- **History:** past results with thumbnails, each of which can be deleted.
- **Clear error messages** that say what to do next (for example: "No traffic signal found. Move closer, hold the phone steady and keep the signal in frame.").
- Mobile-first, high-contrast design; works with screen readers and keyboard.

## Repository layout
```
backend/            FastAPI app
  main.py           app setup, routes, error handlers, serves frontend/
  config.py         settings from environment variables
  db.py             SQLite tables (users, predictions, feedback)
  auth.py           bcrypt passwords, JWT tokens
  validation.py     file type (magic bytes) and size checks
  pipeline.py       image/clip processing, confidence rules, voting, drawing boxes
  inference.py      the two ONNX models (detector + classifier)
  inference_stub.py fake model used by tests when no weights are present
  routes/           auth, predict, history, feedback, health
  tests/            pytest suite (45 tests)
frontend/           index.html, app.css, app.js (plain HTML/CSS/JS, no build step)
model_weights/      detector.onnx (fine-tuned), detector_coco.onnx (pretrained), classifier.onnx (+ .pt checkpoints), Git LFS
training/           Colab notebooks: data preparation, training, evaluation, ONNX export
evaluation/         metrics, confusion matrices, example galleries, data sources
scripts/            benchmark.py (latency), reliability.py (failure rate)
Dockerfile          container used for deployment (Render)
```

## Run it locally
Needs **Python 3.11** and **Git LFS** (to download the model files).

```bash
git lfs install
git clone https://github.com/immessy/SignalSight.git
cd SignalSight
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # Windows: copy .env.example .env
```
Set `SECRET_KEY` in `.env` to a long random string:
`python -c "import secrets; print(secrets.token_urlsafe(48))"`

Start the app:
```bash
uvicorn backend.main:app --reload
```
Open http://127.0.0.1:8000 for the app and http://127.0.0.1:8000/docs for the API docs. `/health` should say `"model": "real"`. If it says `"stub"`, the model files are missing; run `git lfs pull`.

## Configuration
All settings come from environment variables (see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `SECRET_KEY` | (required) | Signs login tokens. At least 32 characters; the app will not start without it. |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | 90 | How long a login lasts |
| `DB_PATH` | `./data/app.db` | SQLite database file |
| `MODEL_DIR` | `model_weights` | Folder with the `.onnx` files |
| `MAX_IMAGE_MB` | 5 | Largest photo upload |
| `MAX_CLIP_MB` | 20 | Largest clip upload |
| `MAX_CLIP_SECONDS` | 15 | Longest clip |
| `CORS_ORIGINS` | `http://localhost:7860,...` | Allowed browser origins (comma-separated) |
| `RATE_LIMIT_AUTH` | `10/minute` | Login/register attempts per IP |
| `RATE_LIMIT_PREDICT` | `30/minute` | Scans per IP |
| `DET_CONF` | 0.25 | Fine-tuned detector confidence threshold |
| `COCO_CONF` | 0.40 | COCO detector confidence threshold |
| `ORT_THREADS` | 1 | onnxruntime threads (keep 1 on Render free) |
| `MAX_CONCURRENT_SCANS` | 1 | Scans processed at the same time; others wait in a queue (keeps memory under 512 MB) |

## API
All routes except `/auth/*` and `/health` need the header `Authorization: Bearer <token>`. Full interactive docs at `/docs`.

| Method and path | Request | Success response |
|---|---|---|
| POST `/auth/register` | JSON `{email, password}` (8–72 characters) | 201 `{token, token_type}` |
| POST `/auth/login` | JSON `{email, password}` | 200 `{token, token_type}` |
| POST `/predict` | form-data `file` (JPG/PNG) | 200 state, confidence, level, message, detections, annotated image |
| POST `/predict-clip` | form-data `file` (MP4/MOV/WebM) | 200 as above + frames, votes, agreement |
| GET `/history` | – | 200 your past results, newest first |
| DELETE `/history/{id}` | – | 200 `{ok: true}` (404 if not yours) |
| POST `/feedback` | JSON `{prediction_id, is_correct, note?}` | 200 `{ok: true}` |
| GET `/health` | – | 200 `{status: "ok", model: "real" or "stub"}` |

Every error has the same shape: `{"error": "<code>", "hint": "<what to do>"}`.

| Status | Code | When |
|---|---|---|
| 400 | `bad_request` | Missing or invalid field |
| 401 | `unauthorized` | Not logged in, expired login, or wrong password |
| 404 | `not_found` | Item does not exist or is not yours |
| 405 | `method_not_allowed` | Wrong HTTP method |
| 409 | `email_taken` | Account already exists |
| 413 | `file_too_large` | File or image too big |
| 415 | `unsupported_type` | Not a real JPG/PNG or MP4/MOV/WebM (checked by file content, not name) |
| 422 | `no_signal_found` | No traffic light detected |
| 422 | `low_confidence` | Confidence below 50% |
| 422 | `clip_too_long` / `clip_unreadable` | Clip over the limit / cannot be decoded |
| 429 | `rate_limited` | Too many requests |
| 503 | `server_busy` | Waited over 2 minutes in the scan queue |
| 500 | `server_error` | Unexpected error (details are logged, not shown) |

## Training the models
Both notebooks run on **free Google Colab (T4 GPU)** and download the datasets from Kaggle with `kagglehub`. See [`training/README.md`](training/README.md).

1. **`SignalSight_Model_Training.ipynb`** (about 40 minutes)
   - Crops every labelled light from LISA and CCF BDCI and splits by video sequence.
   - Fine-tunes MobileNetV2. Augmentation changes brightness, blur and angle, but **never hue**, because a hue shift would turn red into green.
   - Evaluates against the HSV colour-rule baseline and exports `classifier.onnx`.
2. **`SignalSight_Detector_Finetune.ipynb`** (about 1 hour)
   - Fine-tunes YOLOv8n on LISA + CCF BDCI as a single "traffic light" class at 960 px.
   - Compares it with the COCO-pretrained detector on the same test frames, and exports `detector.onnx`.

Training needs PyTorch and Ultralytics. These are installed only in Colab, never on the server.

## Testing and measurements
```bash
pytest -q
```
45 tests cover:
- login and registration, wrong password, missing or expired token;
- valid photo and clip, fake file with a `.jpg` name, oversized file;
- no signal, low confidence, clip too long, corrupt clip;
- history showing only your own items, deleting your own vs someone else's;
- feedback, the `{error, hint}` shape on every error, temp files being deleted, and that the real model matches the interface.

Latency and reliability against the live app (results are written to `evaluation/`):
```bash
python scripts/benchmark.py   --url https://signalsight-kb0e.onrender.com --email bench@test.com --password benchpass123 --image <photo.jpg> --clip <clip.mp4>
python scripts/reliability.py --url https://signalsight-kb0e.onrender.com --email bench@test.com --password benchpass123 --image <photo.jpg>
```
Measured locally (CPU): about **0.2 s per photo**, **1 s per 5-second clip**.

## Deployment
The app runs on **Render** as a Docker web service, built automatically from this GitHub repository.

1. On render.com: **New → Web Service → Public Git Repository**, enter this repository's URL.
2. Language **Docker**, branch `main`, instance type **Free** (or a paid instance for faster answers).
3. Add the environment variable `SECRET_KEY` (use **Generate**).
4. Create the service; when it shows **Live**, open `/health` – it should say `"model":"real"`.

Model files are stored with Git LFS; if a host checks out LFS pointer files instead, the Docker build downloads the real files (`scripts/fetch_weights.py`).

Local Docker run: `docker build -t signalsight .` then `docker run -p 7860:7860 -e SECRET_KEY=<key> signalsight`.

**Cost:** ₹0 on the free tier. A 1 CPU / 2 GB instance ($25/month) answers a photo in about 0.3 s.

## Privacy, security and ethics
- **No original photos or clips are stored.** They are processed in memory. Clips use a temporary file that is always deleted.
- Each saved result keeps only a **160 px thumbnail**, which still shows the scene. You can delete any item.
- Passwords are hashed with bcrypt. Logins use signed tokens that expire.
- Every scan needs a login, and users can only see their own history.
- Uploads are checked by file content, not by name. There are rate limits on login and scanning, and error messages never show internal details.
- The app never says "safe to cross", and an unclear result is always labelled "Unclear".
- **Fairness:** the training data is mostly US (LISA) and Chinese (CCF) signals. Results on Indian signals, unusual designs, or bad weather may be worse. We report day and night results separately.

## Limitations and next steps
- **Hosting:** the free tier is suited to a prototype; a paid instance with a managed database (e.g. PostgreSQL) gives faster answers and persistent accounts.
- **Data:** training data is US (LISA) and Chinese (CCF) signals; adding Indian and close-up phone photos is the next step.
- **Clips from iPhone:** record with Camera → Formats → *Most Compatible* (H.264).
- **Dataset licences** (LISA, CCF BDCI) are for academic use; a commercial version would use licensed or self-collected data.
- **Smart glasses:** run the same model on frames from smart glasses (e.g. via Meta's Wearables Device Access Toolkit) and answer in the wearer's ear.
- **Agentic, always-on mode:** an assistant that watches the camera while the user walks, notices signals by itself and chimes in ("Signal ahead is red" … "Now green") without any tap.

## Data and model credits
- **LISA Traffic Light Dataset**: Jensen, Philipsen, Møgelmose, Moeslund, Trivedi, *"Vision for Looking at Traffic Lights: Issues, Survey, and Perspectives"*, IEEE T-ITS, 2016. Kaggle: `mbornoe/lisa-traffic-light-dataset`.
- **CCF BDCI 2021 traffic-light dataset**: Kaggle mirror `wjybuqi/traffic-light-detection-dataset`.
- **YOLOv8n**: Ultralytics (AGPL-3.0), COCO-pretrained weights, fine-tuned here.
- **MobileNetV2**: Sandler et al., CVPR 2018; torchvision ImageNet weights, fine-tuned here.
- **Software:** FastAPI, onnxruntime, OpenCV, SQLModel, PyTorch (training only).

Details: [`evaluation/data_sources.md`](evaluation/data_sources.md).
