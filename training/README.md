# Training (Colab)

1. Open `SignalSight_Model_Training.ipynb` in Google Colab (File → Upload notebook).
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → Run all. When asked, upload your `kaggle.json`.
   It downloads LISA from Kaggle directly (~4 GB). Do not upload the dataset from your laptop.
4. At the end it downloads `signalsight_outputs.zip` (and copies it to Google Drive).
5. Unzip it into the repo root:
   - `model_weights/detector.onnx`, `classifier.onnx`, `classifier_best.pt`
   - `evaluation/` – metrics JSON, confusion matrices, example galleries, baseline table, data sources
6. Run `pytest -q`. `test_real_model.py` now runs too. Then start the server: `/health` should say `"model": "real"`.

Rough time on free Colab: download 5 min, cropping 5–10 min, training 8 epochs about 15–25 min, detector evaluation 3 min.

Do not change `STATES`, `CLS_SIZE` or `CROP_PAD` in the notebook unless you also change `backend/inference.py`.
Training needs torch/ultralytics, which are installed in Colab only and never in the backend's `requirements.txt`.
