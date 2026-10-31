"""Honest evaluation: same-dataset, cross-dataset and robustness tests with EER.

  # same dataset (held-out folder)
  python -m src.evaluate --data data/scenefake_test --name scenefake
  # cross-dataset (train on SceneFake, test on something else!)
  python -m src.evaluate --data data/asvspoof2019_eval --name asvspoof2019
  # real-world robustness (noise, phone band, codec, gain)
  python -m src.evaluate --data data/scenefake_test --name scenefake --robustness

Note: min t-DCF is NOT computed (it needs ASV scores/cost files from the ASVspoof
protocol). EER, AUC, accuracy, precision/recall/F1 and the confusion matrix are reported.
"""
import argparse
import json

import numpy as np
from tqdm import tqdm

from . import config as C
from .augment import add_noise, change_gain, mu_law, telephone_band
from .data import scan_csv, scan_folder
from .detector import Detector
from .features import load_audio
from .metrics import summarize

CONDITIONS = {
    "clean": lambda y, r: y,
    "noise_20dB": lambda y, r: add_noise(y, 20, r),
    "noise_10dB": lambda y, r: add_noise(y, 10, r),
    "noise_0dB": lambda y, r: add_noise(y, 0, r),
    "telephone_300-3400Hz": lambda y, r: telephone_band(y, C.SR),
    "mulaw_8bit": lambda y, r: mu_law(y),
    "quiet_-20dB": lambda y, r: change_gain(y, -20),
    "telephone+noise_10dB": lambda y, r: add_noise(telephone_band(y, C.SR), 10, r),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--csv")
    ap.add_argument("--audio-root", default=".")
    ap.add_argument("--name", default="eval")
    ap.add_argument("--models", default="", help="comma list, e.g. rf,cnn (default: all)")
    ap.add_argument("--max-files", type=int, default=500)
    ap.add_argument("--max-seconds", type=float, default=10.0)
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--model-dir", default=str(C.MODEL_DIR))
    a = ap.parse_args()

    if a.csv:
        paths, labels, _ = scan_csv(a.csv, a.audio_root)
    elif a.data:
        paths, labels = scan_folder(a.data)
    else:
        ap.error("give --data or --csv")
    rng = np.random.default_rng(0)
    if len(paths) > a.max_files:
        keep = np.sort(rng.choice(len(paths), a.max_files, replace=False))
        paths = [paths[i] for i in keep]
        labels = labels[keep]

    det = Detector(a.model_dir)
    names = [n for n in a.models.split(",") if n] or None
    print("models:", names or det.available)

    waves = []
    for p in tqdm(paths, desc="loading"):
        try:
            waves.append(load_audio(str(p), max_seconds=a.max_seconds))
        except Exception as e:
            waves.append(None)
            print(f"[skip] {p}: {e}")
    ok = [i for i, w in enumerate(waves) if w is not None]
    y_true = labels[ok]

    conds = CONDITIONS if a.robustness else {"clean": CONDITIONS["clean"]}
    report = {}
    for cname, fn in conds.items():
        scores = []
        for i in tqdm(ok, desc=cname):
            r = det.predict_waveform(fn(waves[i], rng), C.SR, hop_sec=C.CHUNK_SEC, names=names)
            scores.append(r["prob_fake"])
        report[cname] = summarize(y_true, scores, a.threshold)
        m = report[cname]
        print(f"{cname:<24} acc={m['accuracy']:.3f}  EER={m['eer'] if m['eer'] is None else round(m['eer'],3)}  "
              f"AUC={m['auc'] if m['auc'] is None else round(m['auc'],3)}")

    C.REPORT_DIR.mkdir(exist_ok=True)
    out = C.REPORT_DIR / f"{a.name}{'_robustness' if a.robustness else ''}.json"
    out.write_text(json.dumps(report, indent=2))
    print("saved ->", out)


if __name__ == "__main__":
    main()
