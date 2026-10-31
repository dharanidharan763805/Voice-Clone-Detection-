"""Generate a tiny SYNTHETIC dataset so you can smoke-test the whole pipeline
(train -> evaluate -> app) without downloading anything.

  python scripts/make_synthetic_data.py --out data/synthetic --n 60

The 'real' and 'fake' signals are toy tones, NOT speech. Any accuracy on this data
is meaningless - it only proves the code runs. Use SceneFake / ASVspoof for real results.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 16000


def voice_like(rng, seconds, fake):
    t = np.arange(int(SR * seconds)) / SR
    f0 = rng.uniform(90, 220)
    vib = 1 + 0.02 * np.sin(2 * np.pi * rng.uniform(4, 6) * t) * (0.2 if fake else 1.0)
    y = sum((1 / k) * np.sin(2 * np.pi * f0 * k * t * vib) for k in range(1, 12))
    env = 0.6 + 0.4 * np.sin(2 * np.pi * rng.uniform(2, 4) * t) ** 2
    y = y * env + rng.standard_normal(len(t)) * (0.005 if fake else 0.05)   # fake = too clean
    if fake:                                                                 # band-limited
        y = sosfilt(butter(6, 5000, btype="low", fs=SR, output="sos"), y)
    y = y / (np.max(np.abs(y)) + 1e-8) * 0.8
    return (y * 32767).astype(np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=60, help="files per class")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for cls in ("real", "fake"):
        d = Path(a.out) / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(a.n):
            wavfile.write(d / f"{cls}_{i:03d}.wav", SR, voice_like(rng, rng.uniform(3, 6), cls == "fake"))
    print("written to", a.out)


if __name__ == "__main__":
    main()
