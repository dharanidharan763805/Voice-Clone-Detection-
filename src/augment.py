"""Waveform augmentations that simulate real-world conditions
(noise, phone bandwidth, codec quantisation, gain, pitch/tempo)."""
import numpy as np
from scipy import signal


def add_noise(y, snr_db, rng=None):
    rng = rng or np.random.default_rng()
    p = float(np.mean(y ** 2)) + 1e-10
    noise_pow = p / (10 ** (snr_db / 10))
    noise = rng.standard_normal(len(y)).astype(np.float32) * np.sqrt(noise_pow)
    return (y + noise).astype(np.float32)


def telephone_band(y, sr=16000, low=300, high=3400):
    sos = signal.butter(4, [low, high], btype="band", fs=sr, output="sos")
    return signal.sosfilt(sos, y).astype(np.float32)


def mu_law(y, mu=255, bits=8):
    """Crude codec simulation: mu-law companding + quantisation."""
    y = np.clip(y, -1, 1)
    comp = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
    levels = 2 ** bits - 1
    q = np.round((comp + 1) / 2 * levels) / levels * 2 - 1
    out = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu
    return out.astype(np.float32)


def change_gain(y, db):
    return (y * (10 ** (db / 20))).astype(np.float32)


def pitch_shift(y, sr, steps):
    import librosa
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=steps).astype(np.float32)


def time_stretch(y, rate):
    import librosa
    return librosa.effects.time_stretch(y, rate=rate).astype(np.float32)


def random_augment(y, sr=16000, rng=None):
    """Apply 1-2 random augmentations."""
    rng = rng or np.random.default_rng()
    ops = [
        lambda x: add_noise(x, rng.uniform(5, 30), rng),
        lambda x: telephone_band(x, sr),
        lambda x: mu_law(x),
        lambda x: change_gain(x, rng.uniform(-12, 6)),
        lambda x: pitch_shift(x, sr, rng.uniform(-1.0, 1.0)),
        lambda x: time_stretch(x, rng.uniform(0.9, 1.1)),
    ]
    k = int(rng.integers(1, 3))
    for i in rng.choice(len(ops), size=k, replace=False):
        y = ops[i](y)
    return y
