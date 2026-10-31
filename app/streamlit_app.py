"""DeepFake Voice Detector - upload, record and LIVE microphone detection.

Run:  streamlit run app/streamlit_app.py
"""
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import config as C
from src.detector import Detector
from src.features import load_audio

st.set_page_config(page_title="DeepFake Voice Detector", page_icon="🔊", layout="wide")


# ----------------------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Loading models...")
def get_detector(model_dir: str):
    return Detector(model_dir)


def verdict(p, thr, band=0.05):
    """(label, colour) with an 'uncertain' band of +-band around the threshold (band=0 -> no uncertain zone)."""
    if p >= thr + band:
        return "FAKE / AI-GENERATED", "#d62728"
    if p <= thr - band:
        return "REAL / HUMAN", "#2ca02c"
    return "UNCERTAIN", "#ff9f1c"


def banner(text, colour, p):
    st.markdown(
        f"<div style='padding:14px 18px;border-radius:10px;background:{colour}22;"
        f"border:2px solid {colour};text-align:center'>"
        f"<span style='font-size:26px;font-weight:700;color:{colour}'>{text}</span><br>"
        f"<span style='font-size:15px'>fake probability: <b>{p*100:.1f}%</b></span></div>",
        unsafe_allow_html=True)


def load_uploaded(f):
    suffix = Path(getattr(f, "name", "audio.wav")).suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(f.getvalue())
        path = tmp.name
    return load_audio(path)


def analyze(y, det, names, thr, hop, band=0.05):
    with st.spinner("Analysing..."):
        res = det.predict_waveform(y, C.SR, hop_sec=hop, names=names, threshold=thr, max_chunks=120)
    p = res["prob_fake"]
    text, colour = verdict(p, thr, band)
    banner(text, colour, p)

    c1, c2 = st.columns(2)
    with c1:
        st.caption("Per-model fake probability")
        st.bar_chart(pd.Series(res["per_model"], name="P(fake)"), height=220)
        # each model is calibrated so that 0.5 is ITS OWN decision point (see Detector.calibrate)
        st.dataframe(pd.DataFrame({
            "model": list(res["per_model"]),
            "P(fake)": [f"{v:.2f}" for v in res["per_model"].values()],
            "verdict": ["FAKE" if v >= 0.5 else "REAL" for v in res["per_model"].values()],
        }), hide_index=True, use_container_width=True)
    with c2:
        st.caption("Timeline (fake probability per 3-second window)")
        fig, ax = plt.subplots(figsize=(6, 2.6))
        t = np.array(res["chunk_starts"]) + C.CHUNK_SEC / 2
        ax.plot(t, res["chunk_probs"], marker="o", lw=1.5)
        ax.axhline(thr, ls="--", c="gray", lw=1)
        ax.set_ylim(0, 1); ax.set_xlabel("seconds"); ax.set_ylabel("P(fake)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Waveform / spectrogram"):
        import librosa.display
        fig, ax = plt.subplots(1, 2, figsize=(11, 2.8))
        ax[0].plot(np.arange(len(y)) / C.SR, y, lw=0.5); ax[0].set_title("waveform")
        S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=C.SR, n_mels=64), ref=np.max)
        librosa.display.specshow(S, sr=C.SR, x_axis="time", y_axis="mel", ax=ax[1])
        ax[1].set_title("log-mel")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with st.expander("Why? (explainability)"):
        worst = int(np.argmax(res["chunk_probs"]))
        chunk = res["chunks"][worst]
        st.write(f"Most suspicious window: {res['chunk_starts'][worst]:.1f}s - "
                 f"{res['chunk_starts'][worst] + C.CHUNK_SEC:.1f}s")
        if "cnn" in det.available and st.button("Show Grad-CAM (CNN)"):
            from src.explain import gradcam, plot_gradcam
            spec, cam = gradcam(det, chunk)
            st.pyplot(plot_gradcam(spec, cam))
        if "rf" in det.available and st.button("Show SHAP (Random Forest)"):
            try:
                from src.explain import shap_groups
                g = shap_groups(det, chunk)
                st.caption("Positive = pushes towards FAKE, negative = towards REAL")
                st.bar_chart(pd.Series(g, name="SHAP"))
            except ImportError:
                st.warning("pip install shap")


# ----------------------------------------------------------------------------- live audio
from src.live import LiveProcessor, WEBRTC_OK

if WEBRTC_OK:
    from streamlit_webrtc import WebRtcMode, webrtc_streamer


# ----------------------------------------------------------------------------- UI
st.title("🔊 DeepFake Voice Detector")
st.caption("Upload an audio file, record a clip, or run live detection on your microphone.")

with st.sidebar:
    st.header("Settings")
    model_dir = st.text_input("Model folder", str(C.MODEL_DIR))
    try:
        det = get_detector(model_dir)
    except Exception as e:
        st.error(str(e))
        st.stop()
    names = st.multiselect("Models to use", det.available,
                           default=[n for n in det.available if n != "cnn"])  # cnn: not validated in the ensemble
    thr = st.slider("Decision threshold (P(fake))", 0.10, 0.90, 0.50, 0.05)
    band = st.slider("Uncertain band (+-)", 0.0, 0.20, 0.05, 0.01,
                     help="0 = below threshold is REAL, above is FAKE, no uncertain zone")
    hop = st.slider("Timeline / live hop (seconds)", 0.5, 3.0, 1.0, 0.5)
    st.markdown("---")
    st.caption("Accuracy depends on training data. Short clips, noise and unseen "
               "deepfake generators reduce reliability - treat results as a signal, not proof.")

tab_up, tab_rec, tab_live = st.tabs(["📁 Upload", "🎙️ Record & analyse", "🔴 Live detection"])

with tab_up:
    f = st.file_uploader("Audio file", type=["wav", "mp3", "flac", "ogg", "m4a"])
    if f is not None:
        st.audio(f)
        analyze(load_uploaded(f), det, names, thr, hop, band)

with tab_rec:
    if hasattr(st, "audio_input"):
        rec = st.audio_input("Record a voice clip (3+ seconds works best)")
        if rec is not None:
            analyze(load_uploaded(rec), det, names, thr, hop, band)
    else:
        st.info("Upgrade Streamlit (>=1.39) to enable in-browser recording.")

with tab_live:
    if not WEBRTC_OK:
        st.warning("Install live-mic support:  pip install streamlit-webrtc av")
    else:
        smooth = st.slider("Smoothing (average of last N windows)", 1, 10, 4)
        st.caption("Click START, allow the microphone, and speak / play audio near it. "
                   "The first result appears after ~3 seconds.")
        ctx = webrtc_streamer(
            key="live-deepfake",
            mode=WebRtcMode.SENDONLY,
            audio_processor_factory=lambda: LiveProcessor(det, names, hop),
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            media_stream_constraints={"audio": True, "video": False},
            async_processing=True,
        )
        ph_banner, ph_chart, ph_models, ph_note = st.empty(), st.empty(), st.empty(), st.empty()
        while ctx.state.playing:
            proc = ctx.audio_processor
            if proc is not None:
                vals = [p for _, p in list(proc.history) if p is not None]
                if vals:
                    p = float(np.mean(vals[-smooth:]))
                    text, colour = verdict(p, thr, band)
                    with ph_banner.container():
                        banner(text, colour, p)
                    ph_chart.line_chart(vals, height=200)
                    if proc.per_model:
                        ph_models.bar_chart(pd.Series(proc.per_model, name="P(fake)"), height=160)
                elif list(proc.history):
                    ph_note.info("Silence detected - waiting for speech...")
                else:
                    ph_note.info("Listening... collecting the first 3 seconds")
                if proc.error:
                    ph_note.error(proc.error)
            time.sleep(0.5)
