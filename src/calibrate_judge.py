"""Teach the Judge who to trust on YOUR kind of audio (phone, WhatsApp, interview mp3 ...).

Why: the models were trained on one dataset. On audio from another world (compressed, band-limited, noisy)
they can all lean the wrong way, e.g. a real interview clip scored 66% fake. A few dozen clips that you KNOW are
real or fake are enough to learn that bias and correct it - no heavy retraining.

    python -m src.calibrate_judge              # uses  eval/real, eval/fake  +  the reviewer-verified clips
    python -m src.calibrate_judge --from-data data/scenefake   # no new clips needed: degrade your own dataset
    python -m src.calibrate_judge --status
    python -m src.calibrate_judge --reset      # go back to the built-in judge

Safety: every number reported is CROSS-VALIDATED (each clip is judged by a judge that never saw it).
The learned judge is saved only if it is clearly better than both the models alone and the built-in judge,
and only with at least --min-per-class clips of each kind.
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from . import config as C
from .agents import FEATURES, judge_features, run_agents
from .detector import Detector
from .make_shifted import load_any
from .metrics import summarize
from .review import ReviewStore

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".mp4", ".mov", ".mkv", ".webm", ".amr"}
GAIN = 0.02          # learned judge must beat the best baseline accuracy by at least this much (and by 3 clips)
MIN_ACC, MIN_AUC = 0.65, 0.70   # below this the models carry too little signal on this audio: calibration cannot help


def collect(root):
    """[(path, label)] from eval/real, eval/fake and the reviewer-verified clips."""
    items, seen = [], set()
    for lab, name in ((0, "real"), (1, "fake")):
        d = Path(root) / "eval" / name
        for f in sorted(d.glob("*")) if d.exists() else []:
            if f.suffix.lower() in AUDIO_EXT:
                items.append((str(f), lab)); seen.add(str(f.resolve()))
    for v in ReviewStore(Path(root) / "review").verified():
        items.append((v["path"], 1 if v["label"] == "fake" else 0))
    return items


def clip_row(path, det, cache_dir):
    st = Path(path).stat()
    key = hashlib.sha1(f"{Path(path).resolve()}|{st.st_mtime_ns}|{st.st_size}|{sorted(det.available)}".encode()).hexdigest()[:20]
    f = Path(cache_dir) / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text())
    y = load_any(path, max_seconds=45.0)
    res = det.predict_waveform(y, C.SR, hop_sec=C.CHUNK_SEC, max_chunks=12, use_memory=False)
    dec = run_agents({"y": y, "sr": C.SR, "res": res, "weights": det.weights, "src": str(path)})
    x, hs, hn = judge_features(dec["reports"], dec["risk"])
    row = {"x": x, "has_s": hs, "has_n": hn, "p_models": float(res["prob_fake"]), "p_judge": float(dec["p_fake"]),
           "risk": dec["risk"]}
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(row))
    return row


def cross_val(X, y, w, seed=0):
    k = int(min(5, np.bincount(y).min()))
    pred = np.zeros(len(y))
    for tr, te in StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y):
        m = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(X[tr], y[tr], sample_weight=w[tr])
        pred[te] = m.predict_proba(X[te])[:, 1]
    return pred


def _rows(items, det, cache, skipped):
    out = []
    for (p, lab, wt) in items:
        try:
            out.append((p, lab, wt, clip_row(p, det, cache)))
        except Exception as e:
            skipped.append(f"{Path(p).name}: {e}")
    return out


def run(a):
    root, model_dir = Path(a.root), Path(a.models)
    out_path = model_dir / "judge_calibration.json"
    user = collect(root)                                    # clips YOU know (eval/ folders + reviewed)
    nu = [sum(1 for _, l in user if l == c) for c in (0, 1)]
    user_enough = min(nu) >= a.min_per_class
    if a.from_data:                                         # realistic degraded copies of your own dataset
        from .make_shifted import generate
        syn = generate(a.from_data, a.n, root / "generated_shift", a.seed)
        train_items = [(p, l, 1.0) for p, l in syn] + ([(p, l, 3.0) for p, l in user] if user_enough else [])
        reality_items = [] if user_enough else [(p, l, 1.0) for p, l in user]
    else:
        train_items = [(p, l, 1.0) for p, l in user]
        reality_items = []
    ycount = [sum(1 for _, l, _ in train_items if l == c) for c in (0, 1)]
    if min(ycount) < a.min_per_class:
        return {"decision": "need_more_clips",
                "reasons": [f"Found {ycount[0]} real and {ycount[1]} fake clips. Need at least {a.min_per_class} of each. "
                            f"Either put clips you know in {root / 'eval' / 'real'} and {root / 'eval' / 'fake'}, "
                            "or use your dataset: python -m src.calibrate_judge --from-data <dataset folder>"]}
    det = Detector(str(model_dir))
    cache = root / "cache" / "calib"
    skipped = []
    rows = _rows(train_items, det, cache, skipped)
    rows = [r for r in rows if r[3]["has_s"] == rows[0][3]["has_s"] and r[3]["has_n"] == rows[0][3]["has_n"]]
    y = np.array([r[1] for r in rows], dtype=int)
    if min((y == 0).sum(), (y == 1).sum()) < a.min_per_class:
        return {"decision": "need_more_clips", "reasons": ["Too many clips could not be analysed.", *skipped[:5]]}
    X = np.array([r[3]["x"] for r in rows])
    w = np.array([r[2] for r in rows])
    hs, hn = rows[0][3]["has_s"], rows[0][3]["has_n"]
    base = {"models alone": np.array([r[3]["p_models"] for r in rows]),
            "built-in judge": np.array([r[3]["p_judge"] for r in rows])}
    cv = cross_val(X, y, w)
    metrics = {k: summarize(y, v) for k, v in base.items()}
    metrics["learned judge"] = summarize(y, cv)
    best_base = max(metrics["models alone"]["accuracy"], metrics["built-in judge"]["accuracy"])
    best_auc = max(metrics["models alone"]["auc"], metrics["built-in judge"]["auc"])
    need = max(GAIN, 3.0 / len(y))                          # one clip is 1/n: demand a gain bigger than noise
    lj = metrics["learned judge"]
    res = {"clips": {"real": int((y == 0).sum()), "fake": int((y == 1).sum())},
           "source": "your dataset, degraded with real codecs (+ your own clips)" if a.from_data else "your labeled clips",
           "accuracy": {k: round(v["accuracy"], 3) for k, v in metrics.items()},
           "auc": {k: round(v["auc"], 3) for k, v in metrics.items()}}
    if lj["auc"] < MIN_AUC or lj["accuracy"] < MIN_ACC:
        res.update(decision="no_signal", reasons=[
            "On this kind of audio the models carry too little information "
            f"(best cross-validated accuracy {lj['accuracy']:.0%}, AUC {lj['auc']:.2f}). "
            "Calibration fixes a bias, it cannot add missing knowledge.",
            "The real fix is training data from this kind of audio: retrain with the compression augmentation "
            "(src.auto_retrain / src.train) and label real clips in the Review page."])
        return res
    final = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced").fit(X, y, sample_weight=w)

    # reality check: your own clips that were NOT used for learning must not get worse
    if reality_items:
        rr = _rows(reality_items, det, cache, skipped)
        rr = [r for r in rr if r[3]["has_s"] == hs and r[3]["has_n"] == hn]
        ry = np.array([r[1] for r in rr], dtype=int)
        if len(ry) and min((ry == 0).sum(), (ry == 1).sum()) >= 3:
            RX = np.array([r[3]["x"] for r in rr])
            before = max(np.mean((np.array([r[3]["p_models"] for r in rr]) >= 0.5) == ry),
                         np.mean((np.array([r[3]["p_judge"] for r in rr]) >= 0.5) == ry))
            after = float(np.mean((final.predict_proba(RX)[:, 1] >= 0.5) == ry))
            res["reality_check"] = {"your_clips": {"real": int((ry == 0).sum()), "fake": int((ry == 1).sum())},
                                    "accuracy_before": round(float(before), 3), "accuracy_after": round(after, 3)}
            if after + 1e-9 < before:
                res.update(decision="not_better", reasons=[
                    f"On YOUR real clips the learned judge is worse ({before:.0%} -> {after:.0%}), so nothing was changed.",
                    "The simulated audio does not match your real audio well enough. Add more of your own clips."])
                return res
        else:
            res["reality_check"] = {"note": "need at least 3 real and 3 fake clips of yours in eval/ to double-check"}

    ok = lj["accuracy"] >= best_base + need and lj["auc"] >= best_auc - 0.01
    res["still_wrong_after_learning"] = [
        {"clip": Path(r[0]).name, "truth": "fake" if r[1] else "real",
         "models alone": round(float(base["models alone"][i]), 2),
         "built-in judge": round(float(base["built-in judge"][i]), 2), "learned judge": round(float(cv[i]), 2)}
        for i, r in enumerate(rows) if (cv[i] >= 0.5) != bool(r[1])][:10]
    res["skipped"] = skipped[:5]
    if not ok:
        res.update(decision="not_better", reasons=[
            "The learned judge is not clearly better than the current one, so nothing was changed.",
            "Add more varied clips (different people, phones, apps) and try again."])
        return res
    if out_path.exists():
        shutil.copy(out_path, model_dir / "judge_calibration.prev.json")
    out_path.write_text(json.dumps({
        "features": FEATURES, "w": [round(float(v), 4) for v in final.coef_[0]], "b": round(float(final.intercept_[0]), 4),
        "has_s": hs, "has_n": hn, "n": len(y), "ts": time.strftime("%Y-%m-%d %H:%M"),
        "source": res["source"],
        "cv": {"stacker": {"accuracy": round(lj["accuracy"], 3), "auc": round(lj["auc"], 3)},
               "models": round(metrics["models alone"]["accuracy"], 3),
               "builtin": round(metrics["built-in judge"]["accuracy"], 3)}}, indent=1))
    res.update(decision="saved", reasons=[f"Learned judge saved (cross-validated accuracy "
               f"{lj['accuracy']:.0%} vs {best_base:.0%} before)."])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--models", default=str(C.MODEL_DIR))
    ap.add_argument("--min-per-class", type=int, default=15)
    ap.add_argument("--from-data", help="your dataset folder (real/ + fake/): make realistic degraded copies and learn from them")
    ap.add_argument("--n", type=int, default=100, help="degraded clips per class when using --from-data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    f = Path(a.models) / "judge_calibration.json"
    if a.status:
        print(f.read_text() if f.exists() else "built-in judge (no calibration saved)")
    elif a.reset:
        f.unlink(missing_ok=True)
        print("back to the built-in judge")
    else:
        print(json.dumps(run(a), indent=1))


if __name__ == "__main__":
    main()
