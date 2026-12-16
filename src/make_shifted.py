"""Create labeled audio that sounds like the real world (WhatsApp, low-bitrate mp3, phone line, noisy)
from a dataset you already have - so you do not have to find new labeled clips.

It only uses the VALIDATION split (the same split src/train.py held out), so the models never trained on these
files. Each original clip becomes ONE degraded copy, written with real codecs through ffmpeg.

    python -m src.make_shifted --data data/scenefake --n 100 --out generated_shift
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config as C
from .data import scan_folder, split_indices
from .features import load_audio

# name, ffmpeg filter, codec, bitrates, extension
RECIPES = [
    ("whatsapp", "highpass=f=200,lowpass=f=3800", "libopus", ["12k", "16k", "24k"], ".ogg"),
    ("mp3low", "lowpass=f=5000", "libmp3lame", ["32k", "48k", "64k"], ".mp3"),
    ("phone", "highpass=f=300,lowpass=f=3400,aresample=8000", "pcm_mulaw", [None], ".wav"),
    ("aaclow", "lowpass=f=6000", "aac", ["32k", "48k"], ".m4a"),
    ("noisyopus", "lowpass=f=5500", "libopus", ["20k", "32k"], ".ogg"),
]


def load_any(path, max_seconds=30.0):
    """load_audio, with an ffmpeg fallback for formats the Python decoders cannot open (m4a, amr, ...)."""
    try:
        return load_audio(str(path), max_seconds=max_seconds)
    except Exception:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "x.wav"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(C.SR), str(out)],
                           check=True, timeout=120)
            return load_audio(str(out), max_seconds=max_seconds)


def _encoders():
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return set()
    return {line.split()[1] for line in out.splitlines() if line.startswith(" A")}


def degrade(y, recipe, rng, out_path):
    name, af, codec, rates, _ = recipe
    if name == "noisyopus":                                   # background noise, SNR 8-22 dB
        snr = rng.uniform(8, 22)
        noise = rng.standard_normal(len(y)).astype(np.float32)
        y = y + noise * np.sqrt((np.mean(y ** 2) + 1e-10) / (10 ** (snr / 10)))
    y = y * rng.uniform(0.4, 1.0) / (np.max(np.abs(y)) + 1e-8)  # quieter / louder recordings
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.wav"
        sf.write(src, y, C.SR)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-af", af, "-c:a", codec]
        rate = rng.choice([r for r in rates if r] or [None]) if any(rates) else None
        if rate:
            cmd += ["-b:a", str(rate)]
        subprocess.run(cmd + [str(out_path)], check=True, timeout=120)
    return rate


def generate(data_dir, n_per_class, out_dir, seed=0, max_seconds=30.0):
    """Returns [(path, label)] of degraded clips (re-uses files that already exist)."""
    paths, labels = scan_folder(data_dir)
    _, va = split_indices(labels, None)                      # same split as src/train.py: never seen in training
    rng = np.random.default_rng(seed)
    have = _encoders()
    recipes = [r for r in RECIPES if r[2] in have] or RECIPES[:1]
    out = []
    for lab, cls in ((0, "real"), (1, "fake")):
        idx = [i for i in va if labels[i] == lab]
        rng.shuffle(idx)
        d = Path(out_dir) / cls
        d.mkdir(parents=True, exist_ok=True)
        for j, i in enumerate(idx[:n_per_class]):
            rec = recipes[j % len(recipes)]
            target = d / f"{Path(paths[i]).stem}__{rec[0]}{rec[4]}"
            if not target.exists():
                try:
                    degrade(load_any(paths[i], max_seconds), rec, rng, target)
                except Exception as e:
                    print(f"[skip] {paths[i]}: {e}")
                    continue
            out.append((str(target), lab))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="generated_shift")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    items = generate(a.data, a.n, a.out, a.seed)
    print(f"wrote {len(items)} degraded clips to {a.out}")


if __name__ == "__main__":
    main()
