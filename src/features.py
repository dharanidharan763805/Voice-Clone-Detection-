"""Feature extraction.

1. handcrafted_features : MFCC + deltas + LFCC + log-mel + spectral stats  (RF / KNN)
2. logmel_image         : 64 x 188 log-mel "image"                          (2D CNN)
3. Wav2VecEmbedder      : pretrained wav2vec 2.0 embeddings                  (LogReg / SVM head)
"""
import gc
import numpy as np
import librosa
from scipy.fftpack import dct

from . import config as C

N_CONTRAST_BANDS = 5   # keeps fmin * 2**bands below Nyquist at 16 kHz


# ----------------------------------------------------------------------------- audio utils
def normalize(y):
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        return y
    peak = float(np.max(np.abs(y)))
    return y / peak * 0.95 if peak > 1e-8 else y


def load_audio(src, sr=C.SR, max_seconds=None):
    """Load any audio file (path or file-like) as mono float32 @ 16 kHz."""
    y, _ = librosa.load(src, sr=sr, mono=True, duration=max_seconds)
    return normalize(y)


def fix_length(y, n):
    y = np.asarray(y, dtype=np.float32)
    if len(y) == 0:
        return np.zeros(n, dtype=np.float32)
    if len(y) >= n:
        return y[:n]
    reps = int(np.ceil(n / len(y)))
    return np.tile(y, reps)[:n]


def split_chunks(y, sr=C.SR, chunk_sec=C.CHUNK_SEC, hop_sec=C.HOP_SEC):
    """Split into fixed windows. Returns (list_of_chunks, list_of_start_seconds)."""
    n, h = int(chunk_sec * sr), max(1, int(hop_sec * sr))
    if len(y) <= n:
        return [fix_length(y, n)], [0.0]
    starts = list(range(0, len(y) - n + 1, h))
    if starts[-1] + n < len(y):
        starts.append(len(y) - n)
    return [y[s:s + n] for s in starts], [s / sr for s in starts]


# ----------------------------------------------------------------------------- LFCC
def _linear_filterbank(sr, n_fft, n_filters):
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    edges = np.linspace(0, sr / 2, n_filters + 2)
    fb = np.zeros((n_filters, len(freqs)), dtype=np.float32)
    for i in range(n_filters):
        l, c, r = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.maximum(0, np.minimum((freqs - l) / (c - l), (r - freqs) / (r - c)))
    return fb


def lfcc(y, sr=C.SR, n_lfcc=C.N_LFCC, n_filters=40, n_fft=512, hop=160):
    """Linear-frequency cepstral coefficients (good at exposing vocoder artefacts
    in the high-frequency region that MFCC squashes)."""
    power = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop)) ** 2
    fb = _linear_filterbank(sr, n_fft, n_filters)
    log_e = np.log(fb @ power + 1e-10)
    return dct(log_e, type=2, axis=0, norm="ortho")[:n_lfcc]


# ----------------------------------------------------------------------------- handcrafted
_LAYOUT = [
    ("mfcc_mean", C.N_MFCC), ("mfcc_std", C.N_MFCC),
    ("delta_mean", C.N_MFCC), ("delta2_mean", C.N_MFCC),
    ("lfcc_mean", C.N_LFCC), ("lfcc_std", C.N_LFCC),
    ("mel_mean", 128),
    ("centroid", 2), ("bandwidth", 2), ("rolloff", 2),
    ("contrast", 2 * (N_CONTRAST_BANDS + 1)),
    ("flatness", 2), ("zcr", 2), ("rms", 2),
]


def feature_groups():
    return list(_LAYOUT)


def feature_names():
    names = []
    for g, d in _LAYOUT:
        names += [f"{g}_{i}" for i in range(d)]
    return names


def _stats(m):
    return np.concatenate([m.mean(axis=1), m.std(axis=1)])


def handcrafted_features(y, sr=C.SR):
    y = fix_length(y, max(len(y), 2048))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=C.N_MFCC)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    lf = lfcc(y, sr)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128))
    parts = [
        mfcc.mean(1), mfcc.std(1), d1.mean(1), d2.mean(1),
        lf.mean(1), lf.std(1),
        mel.mean(1),
        _stats(librosa.feature.spectral_centroid(y=y, sr=sr)),
        _stats(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
        _stats(librosa.feature.spectral_rolloff(y=y, sr=sr)),
        _stats(librosa.feature.spectral_contrast(y=y, sr=sr, fmin=100, n_bands=N_CONTRAST_BANDS)),
        _stats(librosa.feature.spectral_flatness(y=y)),
        _stats(librosa.feature.zero_crossing_rate(y)),
        _stats(librosa.feature.rms(y=y)),
    ]
    vec = np.concatenate(parts).astype(np.float32)
    return np.nan_to_num(vec)


# ----------------------------------------------------------------------------- 2D CNN input
def logmel_image(y, sr=C.SR):
    y = fix_length(y, int(C.CHUNK_SEC * sr))
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=256,
                                       n_mels=C.N_MELS_IMG)
    S = librosa.power_to_db(S, ref=np.max)
    S = (S - S.mean()) / (S.std() + 1e-6)
    if S.shape[1] < C.IMG_FRAMES:
        S = np.pad(S, ((0, 0), (0, C.IMG_FRAMES - S.shape[1])))
    S = S[:, :C.IMG_FRAMES]
    return S[..., None].astype(np.float32)


# ----------------------------------------------------------------------------- wav2vec 2.0
class Wav2VecEmbedder:
    """Frozen wav2vec 2.0 (or HuBERT / WavLM: pass another HF name) -> fixed-size embedding.
    Default (layers=None, matches models/ trained earlier, 1536 dims):
        mean over time of every layer, averaged over layers (D) + std over time of the last layer (D).
    Optional (layers=(4,6,8,10)): per-layer means kept separate + std of std_layer (3840 dims).
        Tried it, accuracy was not better, so it is NOT the default."""

    def __init__(self, name=C.WAV2VEC_NAME, device=None, layers=None, std_layer=8):
        import torch
        self.layers = tuple(layers) if layers is not None else None
        self.std_layer = std_layer
        from transformers import AutoFeatureExtractor, AutoModel
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fe = AutoFeatureExtractor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()

    def embed(self, y, sr=C.SR):
        torch = self.torch
        inp = self.fe(np.asarray(y, dtype=np.float32), sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            hs = self.model(inp.input_values.to(self.device), output_hidden_states=True).hidden_states
        if self.layers is None:                        # original 1536-dim behaviour
            layers = torch.stack(hs)[:, 0]             # (L, T, D)
            emb = torch.cat([layers.mean(dim=1).mean(dim=0), layers[-1].std(dim=0)])
        else:
            parts = [hs[l][0].mean(dim=0) for l in self.layers]   # each (D,)
            parts.append(hs[self.std_layer][0].std(dim=0))
            emb = torch.cat(parts)
        return emb.cpu().numpy().astype(np.float32)

    def embed_many(self, chunks, sr=C.SR):
        return np.stack([self.embed(c, sr) for c in chunks])
