"""Unified inference engine used by the app, the API and the evaluation scripts.

Loads whatever models exist in models/ (rf, knn, w2v_lr, cnn) and combines them
with a weighted soft-vote (weights from validation EER, see ensemble.json).
"""
import json
from pathlib import Path

import joblib
import numpy as np

from . import config as C
from .features import (Wav2VecEmbedder, handcrafted_features, load_audio, logmel_image,
                       normalize, split_chunks)

HAND_MODELS = ("rf", "knn")


class Detector:
    def __init__(self, model_dir=C.MODEL_DIR, w2v_name=C.WAV2VEC_NAME):
        self.dir = Path(model_dir)
        self.w2v_name = w2v_name
        self.models = {}
        self.cnn = None
        self._embedder = None
        self.memory = None            # FeedbackMemory (src/learner.py), attached by the app
        self.learn_strength = 0.7     # 0 = ignore what the user taught, 1 = trust it fully
        meta_path = self.dir / "ensemble.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.weights = dict(self.meta.get("weights", {}))
        # per-model decision threshold (validation EER point). 0.5 after calibration == this value.
        self.thresholds = {n: m.get("eer_threshold")
                           for n, m in self.meta.get("val_metrics", {}).items()
                           if n != "ensemble" and m.get("eer_threshold") is not None}

        for name in (*HAND_MODELS, "w2v_lr"):
            f = self.dir / f"{name}.joblib"
            if f.exists():
                self.models[name] = joblib.load(f)
        cnn_file = self.dir / "cnn.keras"
        if cnn_file.exists():
            import tensorflow as tf
            self.cnn = tf.keras.models.load_model(cnn_file, compile=False)
        if not self.available:
            raise FileNotFoundError(
                f"No trained models found in {self.dir}. Run `python -m src.train ...` first "
                "(or `python scripts/make_synthetic_data.py` for a pipeline smoke-test).")

    @property
    def available(self):
        return list(self.models) + (["cnn"] if self.cnn is not None else [])

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = Wav2VecEmbedder(self.w2v_name)
        return self._embedder

    # ------------------------------------------------------------------ core
    def calibrate(self, name, p):
        """Shift a model's probability so ITS OWN threshold maps to 0.5 (logit shift)."""
        thr = self.thresholds.get(name)
        p = np.asarray(p, dtype=float)
        if thr is None or not 0.0 < thr < 1.0:
            return p
        eps = 1e-6
        p = np.clip(p, eps, 1 - eps)
        z = np.log(p / (1 - p)) - np.log(thr / (1 - thr))
        return 1.0 / (1.0 + np.exp(-z))

    def _scaler(self, kind):
        """The StandardScaler of a base model: puts features on the scale the models were trained on."""
        order = ("w2v_lr",) if kind == "w" else HAND_MODELS
        for n in order:
            if n in self.models:
                return self.models[n][0]
        return None

    def predict_chunks(self, chunks, names=None, calibrate=True):
        """chunks: list of 3-second waveforms -> dict(per_model={name: probs}, ensemble=probs, feats=...)."""
        names = [n for n in (names or self.available) if n in self.available]
        per = {}
        Xh = Xw = None
        # hand-crafted features are cheap: always compute them, the feedback memory needs them
        Xh = np.stack([handcrafted_features(c) for c in chunks])
        for n in names:
            if n in HAND_MODELS:
                per[n] = self.models[n].predict_proba(Xh)[:, 1]
        if "w2v_lr" in names:
            Xw = self.embedder.embed_many(chunks)
            per["w2v_lr"] = self.models["w2v_lr"].predict_proba(Xw)[:, 1]
        if "cnn" in names:
            imgs = np.stack([logmel_image(c) for c in chunks])
            per["cnn"] = self.cnn.predict(imgs, verbose=0)[:, 0]
        if calibrate:
            per = {n: self.calibrate(n, v) for n, v in per.items()}
        w = np.array([self.weights.get(n, 1.0) for n in per], dtype=float)
        if w.sum() <= 0:
            w = np.ones(len(per))
        ens = sum(wi * per[n] for wi, n in zip(w, per)) / w.sum()
        return {"per_model": per, "ensemble": np.asarray(ens), "feats": {"h": Xh, "w": Xw}}

    def predict_waveform(self, y, sr=C.SR, hop_sec=C.HOP_SEC, names=None, threshold=0.5,
                         max_chunks=None, calibrate=True, use_memory=True, memory=None, learn_strength=None):
        if sr != C.SR:
            import librosa
            y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=C.SR)
        y = normalize(y)
        chunks, starts = split_chunks(y, hop_sec=hop_sec)
        if max_chunks and len(chunks) > max_chunks:
            idx = np.linspace(0, len(chunks) - 1, max_chunks).astype(int)
            chunks, starts = [chunks[i] for i in idx], [starts[i] for i in idx]
        res = self.predict_chunks(chunks, names, calibrate=calibrate)
        raw = res["ensemble"]
        # `memory` = the CURRENT USER's private memory (the Detector itself is shared by every user)
        mem = memory if memory is not None else self.memory
        strength = self.learn_strength if learn_strength is None else learn_strength
        ens, learned = raw, {"used": False, "influence": 0.0, "p_mem": None,
                             "clips": mem.n_clips if mem is not None else 0}
        if use_memory and mem is not None and mem.n_windows:
            ens, learned = mem.adjust(raw, res["feats"]["h"], res["feats"]["w"],
                                      scaler_h=self._scaler("h"), scaler_w=self._scaler("w"),
                                      strength=strength)
        p = float(np.mean(ens))
        return {
            "prob_fake": p,
            "raw_prob_fake": float(np.mean(raw)),
            "learned": learned,
            "feats": res["feats"],
            "label": "fake" if p >= threshold else "real",
            "chunk_probs": ens,
            "chunk_starts": starts,
            "chunks": chunks,
            "per_model": {n: float(np.mean(v)) for n, v in res["per_model"].items()},
            "per_model_chunks": res["per_model"],
        }

    def predict_file(self, path, **kw):
        return self.predict_waveform(load_audio(str(path)), C.SR, **kw)
