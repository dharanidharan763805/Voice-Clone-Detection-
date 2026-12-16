"""Is this voice / recording something the detector has ever heard anything like?

Measured on your data (src/honest_eval.py): on voices and recordings the models have never seen, they still catch
~95% of fakes but call 40% of REAL voices fake. So a FAKE verdict on an UNFAMILIAR voice is much less trustworthy
than the same verdict on a familiar one. This module measures "unfamiliarity" so the Judge can say
"I cannot tell" instead of accusing a real voice.

    python -m src.familiarity --data data --build        # once (uses cached features, a minute)
    python -m src.familiarity --data data --evaluate     # does the guard really help on unseen families?

How: every 3-second window is described by the same standardized features the models use. Novelty = mean distance
to its 5 nearest TRAINING windows. The cut-off is calibrated "leave-one-recording-out": how far a window is from
the training audio when its own recording is hidden, i.e. what a brand-new recording typically looks like.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

from . import config as C
from .auto_retrain import file_feats
from .data import scan_folder, split_indices
from .honest_eval import group_ids

K = 5
GUARD_P_MAX = 0.90        # a FAKE verdict above this probability is kept even on unfamiliar audio
_CACHE = {}


def _scaler(model_dir):
    for n in ("rf", "knn"):
        f = Path(model_dir) / f"{n}.joblib"
        if f.exists():
            return joblib.load(f)[0]
    return None


def _leave_group_out(ref, groups, k=K, probe=400):
    """Novelty of each reference window when all windows of its own group are hidden."""
    nn = NearestNeighbors(n_neighbors=min(probe, len(ref)), algorithm="brute").fit(ref)
    dist, idx = nn.kneighbors(ref)
    out = np.full(len(ref), np.nan)
    for i in range(len(ref)):
        ok = groups[idx[i]] != groups[i]
        if ok.any():
            out[i] = dist[i][ok][:k].mean()
    return out[~np.isnan(out)]


def build(data_dir, model_dir, max_files=None, seed=42):
    scaler = _scaler(model_dir)
    paths, labels = scan_folder(data_dir)
    tr, _ = split_indices(labels, None)                    # reference = the clips the models trained on
    tr = list(tr)
    if max_files and len(tr) > max_files:
        tr = list(np.random.default_rng(seed).choice(tr, max_files, replace=False))
    rec, fam = group_ids(paths)
    X, g_rec, g_fam = [], [], []
    for i in tr:
        try:
            h, _ = file_feats(paths[i], 0, None)
        except Exception:
            continue
        X.append(h); g_rec += [rec[i]] * len(h); g_fam += [fam[i]] * len(h)
    X = np.vstack(X)
    ref = (scaler.transform(X) if scaler is not None else X).astype(np.float32)
    g_rec, g_fam = np.array(g_rec), np.array(g_fam)
    nov_rec, nov_fam = _leave_group_out(ref, g_rec), _leave_group_out(ref, g_fam)
    meta = {"k": K, "cutoff_recording": float(np.percentile(nov_rec, 90)), "cutoff_family": float(np.percentile(nov_fam, 90)),
            "typical_recording": float(np.median(nov_rec)), "windows": int(len(ref)), "guard_p_max": GUARD_P_MAX}
    np.savez_compressed(Path(model_dir) / "reference.npz", ref=ref.astype(np.float16), meta=json.dumps(meta))
    _CACHE.clear()
    return meta


def load_reference(model_dir):
    f = Path(model_dir) / "reference.npz"
    if not f.exists():
        return None
    key = (str(f), f.stat().st_mtime_ns)
    if key not in _CACHE:
        with np.load(f, allow_pickle=False) as d:
            ref, meta = d["ref"].astype(np.float32), json.loads(str(d["meta"]))
        _CACHE.clear()
        _CACHE[key] = {"nn": NearestNeighbors(n_neighbors=min(K, len(ref)), algorithm="brute").fit(ref),
                       "meta": meta, "scaler": _scaler(model_dir)}
    return _CACHE[key]


def score(model_dir, Xh):
    """{'ratio': novelty / cut-off (>1 = unfamiliar), 'novelty', 'cutoff'} for the windows of one clip, or None."""
    r = load_reference(model_dir)
    if r is None or Xh is None or len(Xh) == 0:
        return None
    X = r["scaler"].transform(np.asarray(Xh, dtype=np.float32)) if r["scaler"] is not None else np.asarray(Xh, dtype=np.float32)
    d, _ = r["nn"].kneighbors(X)
    nov = float(d.mean())
    cut = r["meta"]["cutoff_recording"]
    return {"ratio": round(nov / cut, 2), "novelty": round(nov, 2), "cutoff": round(cut, 2),
            "guard_p_max": r["meta"].get("guard_p_max", GUARD_P_MAX)}


def evaluate(data_dir, model_dir, max_files=800, seed=42):
    """On UNSEEN families: do errors concentrate on the unfamiliar clips, and does the guard help?"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    paths, labels = scan_folder(data_dir)
    if max_files and len(paths) > max_files:
        idx = np.random.default_rng(seed).choice(len(paths), max_files, replace=False)
        paths, labels = [paths[i] for i in idx], labels[idx]
    rec, fam = group_ids(paths)
    X, y, fid, g_rec, g_fam = [], [], [], [], []
    for i, p in enumerate(paths):
        try:
            h, _ = file_feats(p, 0, None)
        except Exception:
            continue
        X.append(h); y += [int(labels[i])] * len(h); fid += [i] * len(h); g_rec += [rec[i]] * len(h); g_fam += [fam[i]] * len(h)
    X, y, fid, g_rec, g_fam = np.vstack(X), np.array(y), np.array(fid), np.array(g_rec), np.array(g_fam)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(X, y, g_fam))
    rf = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=42)).fit(X[tr], y[tr])
    kn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1)).fit(X[tr], y[tr])
    p_win = (rf.predict_proba(X[te])[:, 1] + kn.predict_proba(X[te])[:, 1]) / 2
    sc = rf[0]
    ref = sc.transform(X[tr]).astype(np.float32)
    cut = float(np.percentile(_leave_group_out(ref, g_rec[tr]), 90))
    nn = NearestNeighbors(n_neighbors=K, algorithm="brute").fit(ref)
    d, _ = nn.kneighbors(sc.transform(X[te]))
    rows = {}
    for f in np.unique(fid[te]):
        m = fid[te] == f
        rows[f] = (float(p_win[m].mean()), float(d[m].mean() / cut), int(y[te][m][0]))
    p = np.array([v[0] for v in rows.values()]); ratio = np.array([v[1] for v in rows.values()]); t = np.array([v[2] for v in rows.values()])
    novel = ratio > 1.0

    def stats(mask, guard=False):
        pp, tt, nv = p[mask], t[mask], novel[mask]
        fake_v = pp >= 0.5
        if guard:
            fake_v = fake_v & ~(nv & (pp < GUARD_P_MAX))
        unc = (pp >= 0.5) & ~fake_v
        real, fake = tt == 0, tt == 1
        return {"clips": int(mask.sum()), "real_called_fake": round(float(np.mean(fake_v[real])), 3) if real.any() else None,
                "fake_caught": round(float(np.mean(fake_v[fake])), 3) if fake.any() else None,
                "FAKE_verdict_correct": round(float(np.mean(tt[fake_v] == 1)), 3) if fake_v.any() else None,
                "uncertain_instead": round(float(np.mean(unc)), 3)}
    allm = np.ones(len(p), bool)
    return {"unseen_clips": int(len(p)), "unfamiliar_share": round(float(novel.mean()), 3),
            "all clips, no guard": stats(allm), "familiar clips only": stats(~novel), "unfamiliar clips only": stats(novel),
            "all clips, WITH guard": stats(allm, guard=True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", default=str(C.MODEL_DIR))
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--max-files", type=int, default=800)
    a = ap.parse_args()
    if a.build:
        print(json.dumps(build(a.data, a.models), indent=1))
        print("saved models/reference.npz: the app now measures how familiar each voice is.")
    if a.evaluate:
        r = evaluate(a.data, a.models, a.max_files)
        print(f"\n{r['unseen_clips']} clips from families the model never saw; {r['unfamiliar_share'] * 100:.0f}% of them look unfamiliar.\n")
        for k in ("all clips, no guard", "familiar clips only", "unfamiliar clips only", "all clips, WITH guard"):
            print(f"{k}:\n   {r[k]}")
        print("\nreal_called_fake = false accusations of REAL voices;  fake_caught = fakes still called FAKE;")
        print("FAKE_verdict_correct = how often a FAKE verdict is right;  uncertain_instead = FAKE verdicts turned into UNCERTAIN.")


if __name__ == "__main__":
    main()
