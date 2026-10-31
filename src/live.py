"""Live microphone processor (used by app/streamlit_app.py, unit-testable without a browser)."""
import threading
import time
from collections import deque
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from . import config as C

try:
    from streamlit_webrtc import AudioProcessorBase
    WEBRTC_OK = True
except Exception:                      # streamlit-webrtc missing
    AudioProcessorBase = object
    WEBRTC_OK = False

SILENCE_RMS = 0.003


def frame_to_mono(frame):
    """av.AudioFrame (planar or packed, int16/float) -> mono float32 in [-1, 1]."""
    x = frame.to_ndarray()
    ch = len(frame.layout.channels)
    if x.dtype.kind == "i":
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    else:
        x = x.astype(np.float32)
    if x.shape[0] == 1 and ch > 1:          # packed/interleaved
        return x.reshape(-1, ch).mean(axis=1)
    return x.mean(axis=0)


class LiveProcessor(AudioProcessorBase):
    """Buffers mic audio; scores the last CHUNK_SEC seconds every `hop` seconds."""

    def __init__(self, detector, names=None, hop=1.0, start_thread=True):
        self.detector, self.names, self.hop = detector, names, hop
        self._buf = np.zeros(0, dtype=np.float32)
        self._sr = 48000
        self._lock = threading.Lock()
        self._run = True
        self.history = deque(maxlen=60)          # (timestamp, prob or None)
        self.per_model = {}
        self.level = 0.0
        self.error = None
        if start_thread:
            threading.Thread(target=self._worker, daemon=True).start()

    # -- audio in ---------------------------------------------------------
    def feed(self, x, sr):
        with self._lock:
            self._sr = sr
            self._buf = np.concatenate([self._buf, x])[-int(sr * C.CHUNK_SEC * 2):]

    def recv(self, frame):
        self.feed(frame_to_mono(frame), frame.sample_rate)
        return frame

    # -- scoring ----------------------------------------------------------
    def score_once(self):
        """Returns 'warming' (not enough audio), None (silence) or P(fake)."""
        with self._lock:
            sr = self._sr
            n = int(C.CHUNK_SEC * sr)
            if len(self._buf) < n:
                return "warming"
            chunk = self._buf[-n:].copy()
        self.level = float(np.sqrt(np.mean(chunk ** 2)))
        if self.level < SILENCE_RMS:
            self.history.append((time.time(), None))
            return None
        g = gcd(C.SR, sr)
        chunk = resample_poly(chunk, C.SR // g, sr // g).astype(np.float32)
        res = self.detector.predict_waveform(chunk, C.SR, names=self.names)
        self.per_model = res["per_model"]
        self.history.append((time.time(), res["prob_fake"]))
        return res["prob_fake"]

    def _worker(self):
        while self._run:
            time.sleep(self.hop)
            try:
                self.score_once()
            except Exception as e:                # keep the stream alive
                self.error = f"{type(e).__name__}: {e}"

    def on_ended(self):
        self._run = False
