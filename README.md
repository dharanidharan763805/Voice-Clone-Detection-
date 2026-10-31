# 🔊 DeepFake Voice Detection v2

Detects AI-generated (deepfake) speech from **uploaded files**, **in-browser recordings** and a **live microphone stream**.
Extends the original MFCC + CNN / RF / KNN project with stronger features, pretrained speech encoders, honest evaluation and a deployable app.

## What's new vs v1

| Area | v1 | v2 |
|---|---|---|
| Features | MFCC (40) / 318-D means | MFCC + Δ/ΔΔ + **LFCC** + log-mel + spectral stats (352-D), **wav2vec 2.0 embeddings**, 64×188 log-mel image |
| Models | 1D CNN, RF, KNN | **2D CNN** (SpecAugment), RF, KNN, **wav2vec2 + LogReg**, **weighted ensemble** |
| Imbalance | SMOTE | Class-weighted training (no synthetic feature artefacts) |
| Robustness | – | Augmentation: noise, phone band-pass, μ-law codec, gain, pitch, tempo |
| Evaluation | accuracy | **EER, AUC, F1, confusion matrix**, cross-dataset, **noise / phone / codec robustness**, speaker-independent split |
| Explainability | – | **Grad-CAM** (CNN) and **SHAP** feature groups (RF), per-window timeline |
| Interface | notebooks | **Streamlit app** (Upload · Record · Live), **FastAPI** REST + WebSocket |
| Deployment | – | Dockerfile, TFLite / ONNX export, Colab notebook |

## Project layout
```
src/            features, augment, data, train, train_cnn, detector, evaluate, explain, export
app/            streamlit_app.py  (upload + record + live mic)
api/            main.py           (POST /predict, WS /ws/live)
scripts/        make_synthetic_data.py  (pipeline smoke test only)
notebooks/      colab_pipeline.ipynb
models/         trained models are saved here
```

## Check everything works (do this first)
```bash
python scripts/selftest.py          # add --w2v to also test wav2vec 2.0
```
Runs every stage on tiny synthetic data (features, training, CNN, Grad-CAM, SHAP, live-mic frame handling, app)
and prints PASS/FAIL with the traceback for whatever breaks.

## Quick start
```bash
pip install -r requirements.txt      # Linux: also apt install ffmpeg libsndfile1

# 0. (optional) smoke test the pipeline on toy data - accuracy is meaningless here
python scripts/make_synthetic_data.py --out data/synthetic --n 60

# 1. dataset layout:  data/scenefake/real/*.wav   data/scenefake/fake/*.wav
python -m src.train     --data data/scenefake --w2v --aug-copies 1
python -m src.train_cnn --data data/scenefake --epochs 30

# 2. evaluate (use a DIFFERENT dataset for the cross-dataset number)
python -m src.evaluate --data data/other_dataset --name cross_dataset
python -m src.evaluate --data data/scenefake_test --name scenefake --robustness

# 3. app
streamlit run app/streamlit_app.py
```
Drop `--w2v` if you have no GPU / want faster training. Use Colab (`notebooks/colab_pipeline.ipynb`) for GPU.

**Speaker-independent split:** pass `--csv meta.csv --audio-root data/` with columns `path,label,speaker`.

## Live detection - how it works
1. Browser microphone → `streamlit-webrtc` → audio frames.
2. Every `hop` seconds the last **3 s** are scored by the selected models (silence gate skips quiet windows).
3. Scores are smoothed over the last N windows; verdict = REAL / UNCERTAIN / FAKE (±0.10 band around the threshold).

The mic needs **HTTPS or localhost**. For a public demo use Hugging Face Spaces (Docker) or any HTTPS host.
API alternative: `uvicorn api.main:app` → `POST /predict`, `WS /ws/live` (float32 PCM, 16 kHz).

## Deploy
```bash
docker build -t dfv2 . && docker run -p 8501:8501 dfv2
python -m src.export --tflite      # CNN -> models/cnn.tflite
python -m src.export --onnx        # RF/KNN -> ONNX (pip install skl2onnx)
```

## Honest notes
* Same-dataset accuracy (e.g. ~98% on SceneFake) does **not** predict performance on unseen generators, phone audio or noisy rooms - always report the cross-dataset EER and robustness table.
* min t-DCF is not implemented (needs ASVspoof ASV scores/cost files).
* Short windows (3 s) are less reliable than whole utterances; live results are a signal, not proof.
* Detectors must be retrained periodically as new voice-cloning models appear.

## License
MIT (same as the original repository).
