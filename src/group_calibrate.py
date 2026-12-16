"""Teach the Judge how much to trust each model on voices it has NEVER heard.

Why: weights and thresholds that come from the ordinary validation split reward models that merely recognise the
recordings they trained on. On new voices the hand-crafted models are much weaker than the wav2vec head
(measured with src/honest_eval.py), yet the app blends them almost equally and lets real voices look fake.

How: every clip is judged by models trained WITHOUT its whole family (grouped K-fold). Those "unseen voice"
predictions are what the Judge will face in real life. A tiny model (2 weights + 1 bias) learns from them how much
to trust the Spectral Agent (rf+knn) and the Neural Agent (wav2vec), and where the REAL/FAKE line should sit.
Every number reported is itself family-held-out. It is saved only if clearly better; your own real-world clips
(eval/real, eval/fake) must not get worse.

    python -m src.group_calibrate --data data
    python -m src.group_calibrate --data data --reset
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .agents import FEATURES, _logit
from .auto_retrain import file_feats
from .data import scan_folder
from .honest_eval import group_ids
from .metrics import summarize

EER_GAIN = 0.02            # must lower the unseen-voice EER by at least this much
BAL_GAIN = 0.02            # ... and raise balanced accuracy by at least this much
FAKE_DROP = 0.07           # ... without losing more than this share of caught fakes
MIN_FAMILIES = 15


class LazyEmbedder:
    """Loads wav2vec only if an embedding is really missing from the cache."""

    def __init__(self):
        self._e = None

    def embed(self, c):
        if self._e is None:
            from .features import Wav2VecEmbedder
            self._e = Wav2VecEmbedder(C.WAV2VEC_NAME)
        return self._e.embed(c)


def _calibrate(p, thr):
    """Same logit shift the Detector applies, so the numbers match what the Judge sees in the app."""
    if thr is None or not 0.0 < thr < 1.0:
        return np.asarray(p, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) - np.log(thr / (1 - thr)))))


def _stats(y, p):
    m = summarize(y, p)
    real, fake = float(np.mean(p[y == 0] < 0.5)), float(np.mean(p[y == 1] >= 0.5))
    return {"eer": round(m["eer"], 3), "auc": round(m["auc"], 3), "accuracy": round(m["accuracy"], 3),
            "real_recognised": round(real, 3), "fakes_caught": round(fake, 3), "balanced": round((real + fake) / 2, 3)}


def out_of_group(Xh, Xw, y, groups, thr, k=5):
    """Per-window predictions of models that never saw the window's family."""
    P = {n: np.zeros(len(y)) for n in ("rf", "knn", "w2v_lr")}
    for tr, te in GroupKFold(n_splits=k).split(Xh, y, groups):
        rf = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=42)).fit(Xh[tr], y[tr])
        kn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1)).fit(Xh[tr], y[tr])
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced")).fit(Xw[tr], y[tr])
        P["rf"][te], P["knn"][te], P["w2v_lr"][te] = rf.predict_proba(Xh[te])[:, 1], kn.predict_proba(Xh[te])[:, 1], lr.predict_proba(Xw[te])[:, 1]
    return {n: _calibrate(p, thr.get(n)) for n, p in P.items()}


def run(a):
    root, model_dir = Path(a.root), Path(a.models)
    out_path = model_dir / "judge_calibration.json"
    meta = json.loads((model_dir / "ensemble.json").read_text()) if (model_dir / "ensemble.json").exists() else {}
    thr = {n: meta.get("val_metrics", {}).get(n, {}).get("eer_threshold") for n in ("rf", "knn", "w2v_lr")}
    paths, labels = scan_folder(a.data)
    if a.max_files and len(paths) > a.max_files:
        idx = np.random.default_rng(0).choice(len(paths), a.max_files, replace=False)
        paths, labels = [paths[i] for i in idx], labels[idx]
    _, fam = group_ids(paths)
    emb = LazyEmbedder()
    Xh, Xw, y, fid, g = [], [], [], [], []
    for i, p in enumerate(paths):
        try:
            h, w = file_feats(p, 0, emb)
        except Exception as e:
            print(f"[skip] {p}: {e}")
            continue
        Xh.append(h); Xw.append(w); y += [int(labels[i])] * len(h); fid += [i] * len(h); g += [fam[i]] * len(h)
    Xh, Xw, y, fid, g = np.vstack(Xh), np.vstack(Xw), np.array(y), np.array(fid), np.array(g)
    if len(set(g)) < MIN_FAMILIES:
        return {"decision": "need_more_voices", "reasons": [f"Only {len(set(g))} different voice families; need at least {MIN_FAMILIES}."]}
    P = out_of_group(Xh, Xw, y, g, thr)

    files = np.unique(fid)                                   # file level, like the app (mean over windows)
    agg = lambda v: np.array([v[fid == f].mean() for f in files])
    spec, neu = (agg(P["rf"]) + agg(P["knn"])) / 2, agg(P["w2v_lr"])
    yf = np.array([y[fid == f][0] for f in files]); gf = np.array([g[fid == f][0] for f in files])
    X = np.column_stack([[_logit(v) for v in spec], [_logit(v) for v in neu]])

    cv = np.zeros(len(yf))                                   # the stacker is judged family-held-out too
    for tr, te in GroupKFold(n_splits=5).split(X, yf, gf):
        cv[te] = LogisticRegression(C=1.0, class_weight="balanced").fit(X[tr], yf[tr]).predict_proba(X[te])[:, 1]
    base = {"spectral only (rf+knn)": _stats(yf, spec), "neural only (wav2vec)": _stats(yf, neu),
            "all three blended (about what the app does)": _stats(yf, (2 * spec + neu) / 3)}
    learned = _stats(yf, cv)
    blend = base["all three blended (about what the app does)"]
    final = LogisticRegression(C=1.0, class_weight="balanced").fit(X, yf)
    w = [round(float(final.coef_[0][0]), 3), round(float(final.coef_[0][1]), 3), 0.0, 0.0, 0.0]
    b = round(float(final.intercept_[0]), 3)
    res = {"files": int(len(yf)), "families": int(len(set(gf))), "all numbers are on voices the models never trained on": True,
           "before": base, "learned judge": learned,
           "learned_weights": {"spectral": w[0], "neural": w[1], "bias": b}}
    ok = (learned["eer"] <= blend["eer"] - EER_GAIN and learned["balanced"] >= blend["balanced"] + BAL_GAIN
          and learned["fakes_caught"] >= blend["fakes_caught"] - FAKE_DROP)
    if not ok:
        res.update(decision="not_better", reasons=["The learned judge is not clearly better on unseen voices; nothing was changed."])
        return res

    # reality check on YOUR own real-world clips (eval/real, eval/fake): they must not get worse
    from .calibrate_judge import clip_row, collect as collect_user
    from .detector import Detector
    user = collect_user(root)
    if min(sum(1 for _, l in user if l == c) for c in (0, 1)) >= 3:
        det = Detector(str(model_dir))
        rows = [(l, clip_row(p, det, root / "cache" / "calib")) for p, l in user]
        rows = [(l, r) for l, r in rows if r["has_s"] and r["has_n"]]
        ry = np.array([l for l, _ in rows])
        if len(ry) and min((ry == 0).sum(), (ry == 1).sum()) >= 3:
            RX = np.array([r["x"][:2] for _, r in rows])
            after = float(np.mean(((RX @ np.array(w[:2]) + b) >= 0) == ry))
            before = max(float(np.mean((np.array([r["p_models"] for _, r in rows]) >= 0.5) == ry)),
                         float(np.mean((np.array([r["p_judge"] for _, r in rows]) >= 0.5) == ry)))
            res["reality_check"] = {"your_clips": int(len(ry)), "accuracy_before": round(before, 3), "accuracy_after": round(after, 3)}
            if after + 1e-9 < before:
                res.update(decision="not_better", reasons=[f"On YOUR real-world clips the learned judge is worse ({before:.0%} -> {after:.0%}); nothing was changed."])
                return res
    else:
        res["reality_check"] = {"note": "put 3+ real and 3+ fake clips of yours in eval/real and eval/fake to double-check"}
    if out_path.exists():
        shutil.copy(out_path, model_dir / "judge_calibration.prev.json")
    out_path.write_text(json.dumps({
        "features": FEATURES, "w": w, "b": b, "has_s": True, "has_n": True, "n": int(len(yf)), "ts": time.strftime("%Y-%m-%d %H:%M"),
        "source": "predictions on voices the models never trained on (family-held-out)",
        "cv": {"stacker": {"accuracy": learned["accuracy"], "auc": learned["auc"]}, "models": blend["accuracy"], "builtin": blend["accuracy"]}}, indent=1))
    res.update(decision="saved", reasons=[f"Saved. On unseen voices: EER {blend['eer']:.1%} -> {learned['eer']:.1%}, "
                                          f"real voices recognised {blend['real_recognised']:.0%} -> {learned['real_recognised']:.0%}, "
                                          f"fakes caught {blend['fakes_caught']:.0%} -> {learned['fakes_caught']:.0%}."])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=False)
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--models", default=str(C.MODEL_DIR))
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    if a.reset:
        (Path(a.models) / "judge_calibration.json").unlink(missing_ok=True)
        print("back to the built-in judge")
        return
    if not a.data:
        ap.error("--data is required")
    print(json.dumps(run(a), indent=1))


if __name__ == "__main__":
    main()
