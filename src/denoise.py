"""Optional noise removal for the analysis.

Backends (pick with models/noise_policy.json, measured by src/noise_eval.py on YOUR data):
    afftdn       ffmpeg FFT denoiser            nothing to install, weakest
    noisereduce  spectral gating, non-stationary  pip install noisereduce
    rnnoise      RNNoise neural denoiser (ffmpeg arnndn); the small model file is downloaded once   <- strongest here

A denoiser is NOT automatically good for a detector: it can leave "processed" artefacts, and it can also hide the
tell-tale artefacts of a fake. So the app never trusts it blindly:
  * for noisy audio it analyses BOTH the original and the denoised version and compares them,
  * if the answer changes a lot, the result is marked noise-sensitive (UNCERTAIN) instead of a confident verdict,
  * src/noise_eval.py measures, per backend, whether denoising really helps and does not hurt, and only then
    changes the policy (original | denoised | average). Until measured, the policy stays "original".
"""
import json
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate

from . import config as C

NOISY_BELOW_DB = 25.0                      # dynamic range below this = noticeable background noise
BACKENDS = ("afftdn", "noisereduce", "rnnoise")
RNNOISE_URL = "https://raw.githubusercontent.com/GregorR/rnnoise-models/master/conjoined-burgers-2018-08-28/cb.rnnn"
RNNOISE_FILE = Path(C.ROOT) / "models_extra" / "rnnoise_cb.rnnn"


def noise_db(y, sr=C.SR):
    """Dynamic range of the loud vs quiet parts in dB (small = noisy, the same measure the Quality Agent uses)."""
    import librosa
    rms = librosa.feature.rms(y=np.asarray(y, dtype=np.float32), frame_length=int(0.025 * sr), hop_length=int(0.01 * sr))[0] + 1e-9
    db = 20 * np.log10(rms)
    return float(np.clip(np.percentile(db, 90) - np.percentile(db, 10), 0, 60))


def rnnoise_model():
    """Path of the RNNoise model (downloaded once, ~300 KB). None if it cannot be fetched."""
    if RNNOISE_FILE.exists():
        return RNNOISE_FILE
    try:
        RNNOISE_FILE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(RNNOISE_URL, RNNOISE_FILE)
        return RNNOISE_FILE
    except Exception:
        RNNOISE_FILE.unlink(missing_ok=True)
        return None


def available_backends():
    out = ["afftdn"]
    try:
        import noisereduce  # noqa: F401
        out.append("noisereduce")
    except Exception:
        pass
    if rnnoise_model() is not None:
        out.append("rnnoise")
    return out


def _ffmpeg(y, sr, af, files=()):
    """Run an ffmpeg audio filter. Extra files are copied next to the audio so the filter uses a plain relative name
    (no Windows drive-letter ':' problems in the filter string)."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for f in files:
            shutil.copy(f, td / Path(f).name)
        sf.write(td / "in.wav", y, sr)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "in.wav", "-af", af, "-ar", str(sr), "-ac", "1", "out.wav"],
                       check=True, timeout=180, cwd=td)
        out, _ = sf.read(td / "out.wav", dtype="float32")
    return out


def denoise(y, sr=C.SR, backend="afftdn"):
    """Denoised copy, same length and time-aligned with the input."""
    y = np.asarray(y, dtype=np.float32)
    if backend == "noisereduce":
        import noisereduce as nr
        out = nr.reduce_noise(y=y, sr=sr, stationary=False, prop_decrease=0.9).astype(np.float32)
    elif backend == "rnnoise":
        m = rnnoise_model()
        if m is None:
            raise RuntimeError("RNNoise model could not be downloaded (no internet?)")
        out = _ffmpeg(y, sr, f"aresample=48000,arnndn=m={m.name},aresample={sr}", files=[m])
    else:
        out = _ffmpeg(y, sr, "highpass=f=70,afftdn=nr=12:nf=-35:tn=1")
    n = len(y)
    seg = slice(0, min(n, len(out), 5 * sr))                 # undo any filter delay
    lag = int(np.argmax(correlate(out[seg], y[seg], mode="full", method="fft")) - (seg.stop - 1))
    lag = max(0, min(lag, 2000))
    out = np.concatenate([out[lag:], np.zeros(lag, dtype=np.float32)])
    return (out[:n] if len(out) >= n else np.pad(out, (0, n - len(out)))).astype(np.float32)


def load_noise_policy(model_dir):
    """models/noise_policy.json written by src/noise_eval.py. Default: analyse the original audio."""
    f = Path(model_dir) / "noise_policy.json"
    try:
        p = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    except Exception:
        p = None
    p = p or {}
    return {"policy": p.get("policy", "original"), "backend": p.get("backend") or "afftdn"}
