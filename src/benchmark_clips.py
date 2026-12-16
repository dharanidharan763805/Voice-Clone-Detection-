"""How does the detector really do on YOUR real-world clips, and WHICH agent is right or wrong on each?

Put clips you are 100% sure about in
        eval/real/     (RDJ interview, WhatsApp voice notes, phone recordings ...)
        eval/fake/     (ElevenLabs / other tools, forwarded on WhatsApp ...)
and run
        python -m src.benchmark_clips

Nothing is changed or learned: this is only a measurement. Even 10 clips tell you far more about real-world
behaviour than a dataset split, because these clips come from the world you care about.
"""
import argparse
from pathlib import Path

import numpy as np

from . import config as C
from .calibrate_judge import clip_row, collect
from .detector import Detector

BAND = 0.05


def _sig(z):
    return float(1 / (1 + np.exp(-z)))


def verdict(p):
    return "FAKE" if p >= 0.5 + BAND else "REAL" if p <= 0.5 - BAND else "UNCERTAIN"


def run(root, model_dir):
    items = collect(Path(root))
    if not items:
        return {"error": f"No clips found. Put clips in {Path(root) / 'eval' / 'real'} and {Path(root) / 'eval' / 'fake'}."}
    det = Detector(str(model_dir))
    cache = Path(root) / "cache" / "calib"
    rows = []
    for path, lab in items:
        try:
            r = clip_row(path, det, cache)
        except Exception as e:
            print(f"[skip] {path}: {e}")
            continue
        rows.append({"clip": Path(path).name, "truth": "FAKE" if lab else "REAL", "label": lab,
                     "spectral": _sig(r["x"][0]) if r["has_s"] else None,
                     "neural": _sig(r["x"][1]) if r["has_n"] else None,
                     "judge": r["p_judge"], "models": r["p_models"], "risk": r["risk"]})
    return {"rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--models", default=str(C.MODEL_DIR))
    a = ap.parse_args()
    res = run(a.root, a.models)
    if "error" in res:
        print(res["error"])
        return
    rows = res["rows"]
    pct = lambda v: "  -  " if v is None else f"{v * 100:4.0f}%"
    print(f"\n{'clip':42s} {'truth':5s} | {'spectral':>8s} {'neural':>7s} {'judge':>6s}  verdict    right?")
    for r in sorted(rows, key=lambda r: (r["truth"], r["clip"])):
        v = verdict(r["judge"])
        ok = "yes" if v == r["truth"] else ("unsure" if v == "UNCERTAIN" else "NO <--")
        print(f"{r['clip'][:42]:42s} {r['truth']:5s} | {pct(r['spectral']):>8s} {pct(r['neural']):>7s} {pct(r['judge']):>6s}  {v:10s} {ok}")
    n = len(rows)
    y = np.array([r["label"] for r in rows])
    def acc(key):
        vals = [r[key] for r in rows]
        if any(v is None for v in vals):
            return None
        return float(np.mean((np.array(vals) >= 0.5) == y))
    print(f"\n{n} clips ({int((y == 0).sum())} real, {int((y == 1).sum())} fake). Correct at the 50% line:")
    for name, key in (("spectral agent (rf+knn)", "spectral"), ("neural agent (wav2vec)", "neural"), ("models blended", "models"), ("judge", "judge")):
        a_ = acc(key)
        print(f"   {name:28s} " + ("n/a" if a_ is None else f"{a_ * 100:.0f}%"))
    wrong_real = [r["clip"] for r in rows if r["label"] == 0 and r["judge"] >= 0.5 + BAND]
    print(f"\nReal clips the judge calls FAKE: {len(wrong_real)}" + (f"  -> {', '.join(wrong_real[:6])}" if wrong_real else ""))
    print("If the NEURAL agent is right where the others are wrong, trust it more; if every agent is wrong on the same "
          "clips, the models have never heard audio like that: add similar real clips to the training data.")


if __name__ == "__main__":
    main()
