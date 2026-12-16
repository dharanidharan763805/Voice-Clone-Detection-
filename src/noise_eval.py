"""Does removing noise really make the detector more accurate on YOUR data?  Measure, then decide.

It takes clips the models never trained on (the validation split), adds realistic noise (white, pink, babble
= other people talking, mains hum, room reverb) at 5-20 dB SNR, and scores four versions of every clip:

    clean            the original clip                         (reference)
    noisy            clip + noise                              what the app sees today
    noisy -> denoised                                            denoise first, then analyse
    average          mean of the two                           a compromise

The winner becomes models/noise_policy.json. It must beat "noisy" by a clear margin AND must not hurt clean
audio, otherwise the policy stays "original" (= exactly the behaviour you have now).

    python -m src.noise_eval --data data --n 60
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from . import config as C
from .data import scan_folder, split_indices
from .denoise import available_backends, denoise
from .detector import Detector
from .make_shifted import load_any

KINDS = ["white", "pink", "babble", "hum", "reverb"]
MARGIN = 0.02            # a policy must beat "original" by at least this (and by 3 clips)
CLEAN_TOLERANCE = 0.01   # ...and may cost at most this on clean audio


def add_noise(y, kind, snr_db, rng, pool):
    y = np.asarray(y, dtype=np.float32)
    n = len(y)
    if kind == "reverb":                                   # synthetic room: exponentially decaying noise burst
        rt60 = rng.uniform(0.3, 0.8)
        t = np.arange(int(C.SR * rt60)) / C.SR
        rir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)
        rir[0] = 1.0
        out = fftconvolve(y, rir / np.linalg.norm(rir))[:n]
        return (out / (np.max(np.abs(out)) + 1e-8) * np.max(np.abs(y))).astype(np.float32)
    if kind == "white":
        nz = rng.standard_normal(n)
    elif kind == "pink":
        f = np.fft.rfft(rng.standard_normal(n))
        nz = np.fft.irfft(f / np.sqrt(np.maximum(np.arange(len(f)), 1)), n)
    elif kind == "hum":
        t = np.arange(n) / C.SR
        nz = sum(np.sin(2 * np.pi * 50 * k * t + rng.uniform(0, 6)) / k for k in (1, 2, 3, 5)) + 0.1 * rng.standard_normal(n)
    else:                                                  # babble: three other voices at once
        nz = np.zeros(n)
        for o in (pool[i] for i in rng.choice(len(pool), 3, replace=False)):
            seg = np.resize(o, n)
            nz += np.roll(seg, rng.integers(0, n))
    nz = np.asarray(nz, dtype=np.float32)
    return y + nz * np.sqrt(np.mean(y ** 2) / (np.mean(nz ** 2) * 10 ** (snr_db / 10) + 1e-12))


def _p(det, y):
    return float(det.predict_waveform(y, C.SR, hop_sec=C.CHUNK_SEC, max_chunks=6, use_memory=False)["prob_fake"])


def run(a):
    root, model_dir = Path(a.root), Path(a.models)
    backends = available_backends() if a.backends == "all" else [x for x in a.backends.split(",") if x]
    paths, labels = scan_folder(a.data)
    _, va = split_indices(labels, None)                    # clips the models never trained on
    rng = np.random.default_rng(a.seed)
    items = []
    for lab in (0, 1):
        idx = [i for i in va if labels[i] == lab]
        rng.shuffle(idx)
        items += [(paths[i], lab) for i in idx[:a.n]]
    det = Detector(str(model_dir))
    cache = root / "cache" / "noise"
    cache.mkdir(parents=True, exist_ok=True)
    audio = {p: load_any(p, 12.0) for p, _ in items}
    pool = list(audio.values())
    rows = []
    for j, (p, lab) in enumerate(items):
        kind, snr = KINDS[j % len(KINDS)], float(rng.uniform(5, 20))
        key = hashlib.sha1(f"{Path(p).resolve()}|{Path(p).stat().st_mtime_ns}|{kind}|{snr:.2f}|{a.seed}|{sorted(det.available)}".encode()).hexdigest()[:20]
        f = cache / f"{key}.json"
        r = json.loads(f.read_text()) if f.exists() else {}
        y = audio[p]
        noisy = None
        if "clean" not in r:
            noisy = add_noise(y, kind, snr, rng, pool)
            r["clean"], r["noisy"] = _p(det, y), _p(det, noisy)
        for b in backends:                                 # each backend is scored once, then cached
            if f"noisy_{b}" not in r:
                if noisy is None:
                    noisy = add_noise(y, kind, snr, np.random.default_rng(a.seed + j), pool)
                try:
                    r[f"clean_{b}"], r[f"noisy_{b}"] = _p(det, denoise(y, backend=b)), _p(det, denoise(noisy, backend=b))
                except Exception as e:
                    print(f"  [skip backend {b}] {e}")
        f.write_text(json.dumps(r))
        rows.append({**r, "label": lab, "kind": kind})
        if (j + 1) % 20 == 0:
            print(f"  {j + 1}/{len(items)} clips")
    y = np.array([r["label"] for r in rows])
    arr = lambda key: np.array([r[key] for r in rows])
    acc = lambda p: float(np.mean((p >= 0.5) == y))
    ok_backends = [b for b in backends if all(f"noisy_{b}" in r for r in rows)]
    base_noisy, base_clean = acc(arr("noisy")), acc(arr("clean"))
    table, candidates = {"clean audio (reference)": base_clean, "noisy: analyse as is": base_noisy}, []
    for b in ok_backends:
        d_n, a_n = acc(arr(f"noisy_{b}")), acc((arr("noisy") + arr(f"noisy_{b}")) / 2)
        cost_d = base_clean - acc(arr(f"clean_{b}"))
        cost_a = base_clean - acc((arr("clean") + arr(f"clean_{b}")) / 2)
        table[f"noisy: {b} first"], table[f"noisy: average with {b}"] = d_n, a_n
        candidates += [("denoised", b, d_n, cost_d), ("average", b, a_n, cost_a)]
    need = max(MARGIN, 3.0 / len(rows))
    best = ("original", None, base_noisy, 0.0)
    for c in candidates:
        if c[2] >= best[2] + need and c[3] <= CLEAN_TOLERANCE and c[2] > best[2]:
            best = c
    pol, backend = best[0], best[1]
    per_kind = {}
    for k in KINDS:
        m = np.array([r["kind"] == k for r in rows])
        if m.any() and backend:
            per_kind[k] = {"as is": round(float(np.mean((arr("noisy")[m] >= 0.5) == y[m])), 3),
                           f"{backend}": round(float(np.mean((arr(f"noisy_{backend}")[m] >= 0.5) == y[m])), 3), "clips": int(m.sum())}
    res = {"clips": len(rows), "backends_tested": ok_backends, "accuracy": {k: round(v, 3) for k, v in table.items()},
           "policy": pol, "backend": backend, "by_noise_type": per_kind,
           "why": (f"'{backend}' ({pol}) clearly helped on noisy audio without hurting clean audio." if pol != "original" else
                   "No denoiser clearly helped on your data, so the app keeps analysing the original audio "
                   "(and warns when a result is noise-sensitive).")}
    (model_dir / "noise_policy.json").write_text(json.dumps({**res, "ts": time.strftime("%Y-%m-%d %H:%M")}, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--models", default=str(C.MODEL_DIR))
    ap.add_argument("--n", type=int, default=60, help="clips per class")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backends", default="all", help="all | afftdn,noisereduce,rnnoise (comma list)")
    print(json.dumps(run(ap.parse_args()), indent=1))


if __name__ == "__main__":
    main()
