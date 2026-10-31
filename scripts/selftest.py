"""One-command health check for the whole project.

  python scripts/selftest.py            # fast: everything except wav2vec
  python scripts/selftest.py --w2v      # also download + test wav2vec 2.0 (needs internet)

Runs each stage on tiny synthetic data and prints PASS / FAIL with the traceback,
so you know exactly which part (librosa, TensorFlow, Grad-CAM, live mic, app...) breaks.
"""
import argparse
import importlib
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src  # noqa: F401  (must come first: preloads pylibsrtp before TensorFlow, see src/__init__.py)

TMP = Path(tempfile.mkdtemp(prefix="dfv2_selftest_"))
DATA, MODELS = TMP / "data", TMP / "models"
results = []
state = {}


def run(name, fn):
    t = time.time()
    try:
        info = fn()
        results.append((name, "PASS", f"{time.time()-t:.1f}s", info or ""))
    except Exception:
        traceback.print_exc()
        results.append((name, "FAIL", f"{time.time()-t:.1f}s", "see traceback above"))


def sh(*args):
    p = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-3000:])
        raise RuntimeError(f"command failed: {' '.join(args)}")
    return p.stdout


# --------------------------------------------------------------------------- stages
def st_imports():
    out = []
    for m in ["numpy", "scipy", "librosa", "sklearn", "soundfile", "tensorflow",
              "streamlit", "streamlit_webrtc", "av", "shap", "torch", "transformers"]:
        try:
            mod = importlib.import_module(m)
            out.append(f"{m} {getattr(mod, '__version__', '?')}")
        except Exception as e:
            out.append(f"{m} MISSING")
            if m in ("numpy", "scipy", "librosa", "sklearn", "tensorflow", "streamlit"):
                raise ImportError(f"required package missing: {m} ({e})")
    return "; ".join(out)


def st_data():
    sh("scripts/make_synthetic_data.py", "--out", str(DATA), "--n", "16")
    state["files"] = sorted((DATA / "real").glob("*.wav"))
    assert len(state["files"]) == 16


def st_features():
    import numpy as np
    from src import config as C
    from src.features import feature_names, handcrafted_features, load_audio, logmel_image
    y = load_audio(str(state["files"][0]))
    chunk = y[: int(C.CHUNK_SEC * C.SR)]
    v = handcrafted_features(chunk)
    assert v.shape == (len(feature_names()),), f"dim {v.shape} != {len(feature_names())}"
    assert np.isfinite(v).all()
    img = logmel_image(chunk)
    assert img.shape == (C.N_MELS_IMG, C.IMG_FRAMES, 1), img.shape
    state["chunk"] = chunk
    return f"handcrafted={v.shape[0]}-D, image={img.shape}"


def st_train_classical():
    out = sh("-m", "src.train", "--data", str(DATA), "--aug-copies", "1",
             "--chunks-per-file", "1", "--out", str(MODELS))
    assert (MODELS / "rf.joblib").exists() and (MODELS / "knn.joblib").exists()
    return out.strip().splitlines()[-2][:80]


def st_train_cnn():
    sh("-m", "src.train_cnn", "--data", str(DATA), "--epochs", "1", "--aug-copies", "0",
       "--chunks-per-file", "1", "--batch", "8", "--out", str(MODELS))
    assert (MODELS / "cnn.keras").exists()


def st_detector():
    from src.detector import Detector
    det = Detector(MODELS)
    r = det.predict_file(state["files"][0])
    assert 0.0 <= r["prob_fake"] <= 1.0
    assert set(det.available) >= {"rf", "knn", "cnn"}, det.available
    state["det"] = det
    return f"models={det.available}  P(fake)={r['prob_fake']:.2f}"


def st_gradcam():
    from src.explain import gradcam, plot_gradcam
    spec, cam = gradcam(state["det"], state["chunk"])
    assert spec.shape == cam.shape, (spec.shape, cam.shape)
    plot_gradcam(spec, cam)


def st_shap():
    from src.explain import shap_groups
    g = shap_groups(state["det"], state["chunk"])
    assert len(g) > 3
    return f"{len(g)} feature groups"


def st_live():
    import av
    import numpy as np
    from src.live import WEBRTC_OK, LiveProcessor
    if not WEBRTC_OK:
        raise ImportError("streamlit-webrtc not importable")
    proc = LiveProcessor(state["det"], hop=0.2, start_thread=False)
    rng = np.random.default_rng(0)
    for _ in range(220):                                    # ~4.4 s of 48 kHz stereo s16
        pcm = (rng.standard_normal(960 * 2) * 3000).astype(np.int16)[None]   # packed stereo
        fr = av.AudioFrame.from_ndarray(pcm, format="s16", layout="stereo")
        fr.sample_rate = 48000
        proc.recv(fr)
    p = proc.score_once()
    assert isinstance(p, float) and 0 <= p <= 1, f"score_once returned {p!r}"
    proc.on_ended()
    return f"48 kHz stereo frames -> P(fake)={p:.2f}"


def st_app():
    from types import SimpleNamespace
    from unittest import mock

    from streamlit.testing.v1 import AppTest

    # streamlit-webrtc needs a real Streamlit server session (browser); AppTest has none,
    # so stub the widget with a "not playing" context. Everything else is the real app.
    fake_ctx = SimpleNamespace(state=SimpleNamespace(playing=False), audio_processor=None)
    with mock.patch("streamlit_webrtc.webrtc_streamer", return_value=fake_ctx):
        at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=180)
        at.run()
        if at.exception:
            raise RuntimeError(f"app raised on first run: {[e.value for e in at.exception]}")
        at.sidebar.text_input[0].set_value(str(MODELS)).run()
        if at.exception:
            raise RuntimeError(f"app raised after loading models: {[e.value for e in at.exception]}")
    return "app renders (real upload/live widgets need a browser: streamlit run app/streamlit_app.py)"


def st_w2v():
    import numpy as np
    try:
        import torch  # noqa: F401
    except Exception as e:
        raise ImportError("--w2v needs PyTorch: pip install torch transformers "
                          "(CPU build: pip install torch --index-url https://download.pytorch.org/whl/cpu)") from e
    from src.features import Wav2VecEmbedder
    e = Wav2VecEmbedder().embed(state["chunk"])
    assert e.ndim == 1 and np.isfinite(e).all()
    return f"embedding dim={e.shape[0]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w2v", action="store_true")
    a = ap.parse_args()

    run("imports & versions", st_imports)
    if results[-1][1] == "FAIL":
        print("\nInstall requirements first:  pip install -r requirements.txt")
        return summary()
    run("synthetic data", st_data)
    run("feature extraction (librosa)", st_features)
    run("train RF + KNN", st_train_classical)
    run("train 2D CNN (TensorFlow)", st_train_cnn)
    run("detector / ensemble inference", st_detector)
    if "det" in state:
        run("Grad-CAM", st_gradcam)
        run("SHAP", st_shap)
        run("live-mic processor (webrtc frames)", st_live)
        run("Streamlit app (headless)", st_app)
    if a.w2v:
        run("wav2vec 2.0 embeddings", st_w2v)
    summary()


def summary():
    print("\n" + "=" * 78)
    for name, status, t, info in results:
        print(f"{status:<5} {name:<38} {t:>7}  {info}")
    print("=" * 78)
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(0 if all(r[1] == "PASS" for r in results) else 1)


if __name__ == "__main__":
    main()
