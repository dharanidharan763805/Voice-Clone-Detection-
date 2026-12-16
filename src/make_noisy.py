"""Noisy copies of your own clips, used to make the models noise-robust.

    python -m src.make_noisy --data data --n-train 150 --n-gold 60 --out generated_noise

    generated_noise/train/{real,fake}   noisy copies of TRAINING clips  -> extra training data
    generated_noise/gold/{real,fake}    noisy copies of VALIDATION clips -> a noisy test set the models never train on

Noise kinds (5-20 dB SNR): white, pink, babble (other voices), mains hum, room reverb.
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config as C
from .data import scan_folder, split_indices
from .denoise import denoise
from .make_shifted import load_any
from .noise_eval import KINDS, add_noise


def generate(data_dir, n_per_class, out_dir, split="train", seed=0, backend=None):
    paths, labels = scan_folder(data_dir)
    tr, va = split_indices(labels, None)                   # same split as src/train.py
    idx_all = tr if split == "train" else va
    rng = np.random.default_rng(seed + (0 if split == "train" else 1))
    pool_idx = list(rng.choice(idx_all, min(40, len(idx_all)), replace=False))
    pool = [load_any(paths[i], 8.0) for i in pool_idx]
    out = []
    for lab, cls in ((0, "real"), (1, "fake")):
        idx = [i for i in idx_all if labels[i] == lab]
        rng.shuffle(idx)
        d = Path(out_dir) / ("train" if split == "train" else "gold") / cls
        d.mkdir(parents=True, exist_ok=True)
        for j, i in enumerate(idx[:n_per_class]):
            kind = KINDS[j % len(KINDS)]
            target = d / f"{Path(paths[i]).stem}__{kind}.wav"
            snr = float(rng.uniform(5, 20))
            if not target.exists():
                try:
                    y = load_any(paths[i], 12.0)
                    noisy = add_noise(y, kind, snr, rng, pool)
                    sf.write(target, noisy / (np.max(np.abs(noisy)) + 1e-8) * 0.9, C.SR)
                except Exception as e:
                    print(f"[skip] {paths[i]}: {e}")
                    continue
            out.append((str(target), lab))
            if backend:                                    # same clip after noise removal: models learn to handle it
                dd = Path(out_dir) / ("train" if split == "train" else "gold") / f"_{backend}" / cls
                dd.mkdir(parents=True, exist_ok=True)
                t2 = dd / target.name
                if not t2.exists():
                    try:
                        z = denoise(load_any(target, 12.0), backend=backend)
                        sf.write(t2, z / (np.max(np.abs(z)) + 1e-8) * 0.9, C.SR)
                    except Exception as e:
                        print(f"[skip denoise] {target}: {e}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n-train", type=int, default=150)
    ap.add_argument("--n-gold", type=int, default=60)
    ap.add_argument("--out", default="generated_noise")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--denoise-backend", default=None, help="also write denoised copies (afftdn | noisereduce | rnnoise)")
    a = ap.parse_args()
    t = generate(a.data, a.n_train, a.out, "train", a.seed, a.denoise_backend)
    g = generate(a.data, a.n_gold, a.out, "val", a.seed, a.denoise_backend)
    print(f"wrote {len(t)} noisy training clips and {len(g)} noisy test clips to {a.out}")


if __name__ == "__main__":
    main()
