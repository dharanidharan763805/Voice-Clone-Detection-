"""How good is the detector on voices and recordings it has NEVER seen?

Your clips are named like  tamizha2_big01_chunk00, tamizha2_big01_chunk01 ...  = pieces of the SAME recording.
A random train/validation split puts sibling chunks on both sides, so the model can "recognise the recording"
instead of "recognise fake vs real". That makes the validation accuracy look great and says little about a
brand-new voice (like an English interview clip).

This tool measures the difference, using the fast hand-crafted features (no wav2vec, a few minutes):

    python -m src.honest_eval --data data

    random split          what src.train reports (optimistic)
    unseen recordings     whole recordings are held out (siblings never split)
    unseen families       whole groups like tamizha2_* / newfake3_* are held out (hardest, closest to a new voice)
"""
import argparse
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .auto_retrain import file_feats
from .data import scan_folder
from .metrics import summarize

CHUNK_RE = re.compile(r"[_\- ]?chunk[_\- ]?\d+.*$", re.I)
TAIL_NUM_RE = re.compile(r"[_\- ]?\d+$")


def group_ids(paths):
    """recording = name without the _chunkNN part;  family = recording without its trailing number."""
    rec, fam = [], []
    for p in paths:
        stem = CHUNK_RE.sub("", Path(p).stem)
        rec.append(f"{Path(p).parent.name}/{stem}")
        fam.append(f"{Path(p).parent.name}/{TAIL_NUM_RE.sub('', stem) or stem}")
    return np.array(rec), np.array(fam)


def _m(y, p):
    m = summarize(y, p)
    return {"accuracy": round(m["accuracy"], 3), "auc": round(m["auc"], 3), "eer": round(m["eer"], 3),
            "real_recall": round(float(np.mean(p[y == 0] < 0.5)), 3), "fake_recall": round(float(np.mean(p[y == 1] >= 0.5)), 3)}


def _fit_eval(Xtr, ytr, Xte, yte, Wtr=None, Wte=None):
    rf = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                                  n_jobs=-1, random_state=42)).fit(Xtr, ytr)
    kn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1)).fit(Xtr, ytr)
    p_rf, p_kn = rf.predict_proba(Xte)[:, 1], kn.predict_proba(Xte)[:, 1]
    out = {"hand-crafted (rf+knn)": _m(yte, (p_rf + p_kn) / 2)}
    if Wtr is not None:
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced")).fit(Wtr, ytr)
        p_w = lr.predict_proba(Wte)[:, 1]
        out["wav2vec head"] = _m(yte, p_w)
        out["all three (about what the app uses)"] = _m(yte, (p_rf + p_kn + p_w) / 3)
    return out


def run(data_dir, test_size=0.2, seed=42, max_files=None, embedder=None):
    paths, labels = scan_folder(data_dir)
    if max_files and len(paths) > max_files:
        idx = np.random.default_rng(seed).choice(len(paths), max_files, replace=False)
        paths, labels = [paths[i] for i in idx], labels[idx]
    rec, fam = group_ids(paths)
    Xh, Xw, y, g_rec, g_fam = [], [], [], [], []
    for i, p in enumerate(paths):
        try:
            h, w = file_feats(p, 0, embedder)
        except Exception as e:
            print(f"[skip] {p}: {e}")
            continue
        Xh.append(h); y += [int(labels[i])] * len(h); g_rec += [rec[i]] * len(h); g_fam += [fam[i]] * len(h)
        if embedder is not None:
            Xw.append(w)
    X, y, g_rec, g_fam = np.vstack(Xh), np.array(y), np.array(g_rec), np.array(g_fam)
    W = np.vstack(Xw) if embedder is not None else None
    sub = lambda M, i: None if M is None else M[i]

    out = {"files": len(paths), "chunks": len(y), "recordings": len(set(g_rec)), "families": len(set(g_fam))}
    tr, te = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed)
    out["random split (optimistic)"] = _fit_eval(X[tr], y[tr], X[te], y[te], sub(W, tr), sub(W, te))
    for name, g in (("unseen recordings", g_rec), ("unseen families (hardest)", g_fam)):
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(X, y, g))
        assert not set(g[tr]) & set(g[te])                # no sibling on both sides
        if len(set(y[te])) < 2 or len(set(y[tr])) < 2:
            out[name] = {"note": "a split side had only one class: dataset has too few groups"}
            continue
        out[name] = _fit_eval(X[tr], y[tr], X[te], y[te], sub(W, tr), sub(W, te))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--max-files", type=int, default=None, help="use a random subset to go faster")
    ap.add_argument("--w2v", action="store_true", help="also test the wav2vec head (uses cached embeddings, needs torch)")
    a = ap.parse_args()
    emb = None
    if a.w2v:
        from .features import Wav2VecEmbedder
        emb = Wav2VecEmbedder(C.WAV2VEC_NAME)
    res = run(a.data, max_files=a.max_files, embedder=emb)
    print(f"\n{res['files']} files, {res['recordings']} different recordings, {res['families']} families")
    for k in ("random split (optimistic)", "unseen recordings", "unseen families (hardest)"):
        print(f"\n{k}:")
        for model, m in res[k].items():
            print(f"   {model:38s}", m if isinstance(m, str) or "accuracy" not in m else
                  f"EER {m['eer'] * 100:4.1f}%  real recognised {m['real_recall'] * 100:3.0f}%  fakes caught {m['fake_recall'] * 100:3.0f}%  (accuracy {m['accuracy'] * 100:.0f}%)")
    f = res["unseen families (hardest)"]
    print("\nOn voices it has never heard (REAL voices recognised as real is the number that matters):")
    for model, m in f.items():
        if isinstance(m, dict) and "real_recall" in m:
            print(f"   {model:38s} {res['random split (optimistic)'][model]['real_recall'] * 100:3.0f}%  ->  {m['real_recall'] * 100:3.0f}%")


if __name__ == "__main__":
    main()
