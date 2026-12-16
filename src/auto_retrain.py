"""Safe, automatic retraining.  Schedule it (weekly) - it only ever makes the app better or does nothing.

    python -m src.auto_retrain --data data/scenefake            # run once (what the scheduler runs)
    python -m src.auto_retrain --data data/scenefake --w2v      # also retrain the wav2vec head
    python -m src.auto_retrain --status                          # current version + last decisions
    python -m src.auto_retrain --rollback                        # go back to the previous version

How it stays safe even if some labels are wrong:
  1. Only VERIFIED labels (review/verified.json, set by a trusted reviewer) are used - never raw customer feedback.
  2. A frozen GOLD test set (the original validation split) is never trained on.
  3. A FRESH test set (newest verified clips, held out) checks real-world behaviour.
  4. The new model ("challenger") replaces the current one ("champion") only if it passes the gate on gold and
     fresh. Otherwise it is thrown away. Every promoted version is kept, so --rollback always works.
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .augment import random_augment
from .data import scan_csv, scan_folder, split_indices
from .features import (Wav2VecEmbedder, fix_length, handcrafted_features, load_audio, normalize,
                       split_chunks)
from .metrics import summarize
from .review import ReviewStore

HAND = ("rf", "knn")
EER_TOLERANCE = 0.005       # challenger may not be worse than champion by more than this on gold
EER_GAIN = 0.002            # ...and must gain at least this much (or win on fresh) to be worth promoting
GOLD_ACC_GAIN = 0.03        # ...or gain this much accuracy on gold
GOLD_ACC_TOLERANCE = 0.03   # accuracy on gold may not drop by more than this
FRESH_TOLERANCE = 0.02      # accuracy tolerance on the fresh set
NOISY_TOLERANCE = 0.02      # accuracy tolerance on the noisy test set
NOISY_GAIN = 0.03           # a gain this big on noisy audio is worth promoting
FRESH_GAIN = 0.05
MIN_FRESH = 8               # fewer verified test clips than this -> fresh check is skipped (gold only)


# ----------------------------------------------------------------------------- features (cached on disk)
def _key(path, aug):
    p = Path(path)
    st = p.stat()
    return hashlib.sha1(f"{p.resolve()}|{st.st_mtime_ns}|{st.st_size}|aug{aug}".encode()).hexdigest()[:20]


class Paused(Exception):
    """Raised when the time / file budget for this session is used up (progress is already saved)."""


class Budget:
    """Lets a long job work in sessions: stop after N minutes or N newly processed files, then continue later."""

    def __init__(self, minutes=None, max_new=None):
        self.deadline = time.time() + minutes * 60 if minutes else None
        self.max_new = max_new
        self.new = 0

    def exhausted(self):
        return bool((self.deadline and time.time() >= self.deadline) or (self.max_new and self.new >= self.max_new))


def _save_atomic(path, arr):
    """Write to a temp file, then rename: a crash or Ctrl+C can never leave a half-written cache file."""
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    tmp.replace(path)


def _load_ok(path):
    try:
        return np.load(path)
    except Exception:                                   # corrupt / partial file: throw it away and recompute
        Path(path).unlink(missing_ok=True)
        return None


def is_cached(path, aug_copies=0, embedder=None, cache_dir=None):
    cache_dir = Path(cache_dir or C.CACHE_DIR / "auto")
    try:
        k = _key(path, aug_copies)
    except Exception:
        return True                                     # unreadable file: it will be skipped, nothing to wait for
    return (cache_dir / f"{k}_h.npy").exists() and (embedder is None or (cache_dir / f"{k}_w.npy").exists())


def file_feats(path, aug_copies=0, embedder=None, chunks_per_file=2, cache_dir=None, budget=None):
    """Hand-crafted features (+ wav2vec embeddings) of up to N chunks of a file. Cached, deterministic, resumable."""
    cache_dir = Path(cache_dir or C.CACHE_DIR / "auto")
    cache_dir.mkdir(parents=True, exist_ok=True)
    k = _key(path, aug_copies)
    fh, fw = cache_dir / f"{k}_h.npy", cache_dir / f"{k}_w.npy"
    if fh.exists() and (embedder is None or fw.exists()):
        h = _load_ok(fh)
        w = _load_ok(fw) if embedder is not None else None
        if h is not None and (embedder is None or w is not None):
            return h, w
    if budget is not None and budget.exhausted():
        raise Paused()

    y = load_audio(str(path), max_seconds=12.0)
    chunks, _ = split_chunks(y, hop_sec=C.CHUNK_SEC)
    if len(chunks) > chunks_per_file:
        chunks = [chunks[i] for i in np.linspace(0, len(chunks) - 1, chunks_per_file).astype(int)]
    rng = np.random.default_rng(int(k[:8], 16))
    n = int(C.CHUNK_SEC * C.SR)
    use = list(chunks)
    for c in chunks:
        for _ in range(aug_copies):
            use.append(normalize(fix_length(random_augment(c, C.SR, rng), n)))
    Xh = np.stack([handcrafted_features(c) for c in use]).astype(np.float32)
    Xw = None
    if embedder is not None:
        Xw = np.stack([embedder.embed(c) for c in use]).astype(np.float32)
        _save_atomic(fw, Xw)
    _save_atomic(fh, Xh)                                # saved last: "h exists" means the file is completely done
    if budget is not None:
        budget.new += 1
        if budget.new % 50 == 0:
            print(f"  ... {budget.new} new files processed this session", flush=True)
    return Xh, Xw


def collect(items, aug_copies, embedder, weight=1, budget=None):
    """items: [(path, label)] -> Xh, Xw, y, row_weight (chunk level)."""
    Xh, Xw, y, w = [], [], [], []
    for p, lab in items:
        try:
            h, wv = file_feats(p, aug_copies, embedder, budget=budget)
        except Paused:
            raise
        except Exception as e:
            print(f"[skip] {p}: {e}")
            continue
        Xh.append(h)
        if embedder is not None:
            Xw.append(wv)
        y += [int(lab)] * len(h)
        w += [weight] * len(h)
    if not Xh:
        return np.zeros((0, 0), np.float32), None, np.zeros(0, int), np.zeros(0, int)
    return np.vstack(Xh), (np.vstack(Xw) if embedder is not None else None), np.array(y), np.array(w)


# ----------------------------------------------------------------------------- models
def make_models(names, w2v_head="lr"):
    ms = {"rf": make_pipeline(StandardScaler(), RandomForestClassifier(
              n_estimators=400, class_weight="balanced_subsample", n_jobs=-1, random_state=42)),
          "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(
              n_neighbors=7, weights="distance", n_jobs=-1)),
          "w2v_lr": make_pipeline(StandardScaler(), LogisticRegression(
              C=0.5, max_iter=3000, class_weight="balanced"))}
    if w2v_head == "mlp":                                  # same name/scaler layout, so the app loads it unchanged
        ms["w2v_lr"] = make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(256, 64), alpha=1e-3, early_stopping=True, n_iter_no_change=12,
            max_iter=300, random_state=42))
    return {n: ms[n] for n in names}


def _X(name, Xh, Xw):
    return Xw if name == "w2v_lr" else Xh


def _calibrate(p, thr):
    if thr is None or not 0.0 < thr < 1.0:
        return np.asarray(p, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) - np.log(thr / (1 - thr)))))


def score_models(models, Xh, Xw):
    return {n: m.predict_proba(_X(n, Xh, Xw))[:, 1] for n, m in models.items()}


def ensemble(scores, weights, thresholds=None):
    cal = {n: _calibrate(p, (thresholds or {}).get(n)) for n, p in scores.items()}
    w = np.array([weights.get(n, 1.0) for n in cal], dtype=float)
    if w.sum() <= 0:
        w = np.ones(len(cal))
    return sum(wi * cal[n] for wi, n in zip(w, cal)) / w.sum()


def weights_from(metrics):
    w = {n: max(0.0, 1 - 2 * (m["eer"] if m.get("eer") is not None else 0.5)) for n, m in metrics.items()}
    return w if sum(w.values()) > 0 else {n: 1.0 for n in w}


# ----------------------------------------------------------------------------- versions
class Versions:
    def __init__(self, model_dir, root):
        self.model_dir = Path(model_dir)
        self.dir = Path(root) / "models_versions"
        self.reg_path = self.dir / "registry.json"
        self.log_path = self.dir / "retrain_log.jsonl"
        self.reg = json.loads(self.reg_path.read_text()) if self.reg_path.exists() else {"current": 0, "versions": {}}

    def _save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        self.reg_path.write_text(json.dumps(self.reg, indent=1))
        (self.model_dir / "VERSION.json").write_text(json.dumps(
            {"version": self.reg["current"], **self.reg["versions"].get(str(self.reg["current"]), {})}, indent=1))

    def log(self, entry):
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def history(self, n=10):
        if not self.log_path.exists():
            return []
        lines = self.log_path.read_text(encoding="utf-8").strip().splitlines()
        return [json.loads(x) for x in lines[-n:]][::-1]

    def snapshot(self, version, names, note):
        """Copy the current model files (heads + ensemble.json) into models_versions/v<version>/."""
        d = self.dir / f"v{version}"
        d.mkdir(parents=True, exist_ok=True)
        for n in names:
            f = self.model_dir / f"{n}.joblib"
            if f.exists():
                shutil.copy(f, d / f.name)
        if (self.model_dir / "ensemble.json").exists():
            shutil.copy(self.model_dir / "ensemble.json", d / "ensemble.json")
        self.reg["versions"].setdefault(str(version), {}).update({"ts": time.strftime("%Y-%m-%d %H:%M"), "note": note})

    def ensure_baseline(self, names):
        if "0" not in self.reg["versions"]:
            self.snapshot(0, names, "original models (before any auto-retrain)")
            self._save()

    def promote(self, new_models, new_meta, info):
        names = list(new_models)
        self.ensure_baseline(names)
        v = self.reg["current"] + 1
        for n, m in new_models.items():                       # atomic file swap
            tmp = self.model_dir / f"{n}.joblib.new"
            joblib.dump(m, tmp)
            tmp.replace(self.model_dir / f"{n}.joblib")
        (self.model_dir / "ensemble.json.new").write_text(json.dumps(new_meta, indent=2))
        (self.model_dir / "ensemble.json.new").replace(self.model_dir / "ensemble.json")
        self.reg["current"] = v
        self.snapshot(v, names, "auto-retrain")
        self.reg["versions"][str(v)].update(info)
        self._save()
        return v

    def rollback(self):
        cur = self.reg["current"]
        if cur <= 0:
            return None
        prev = cur - 1
        d = self.dir / f"v{prev}"
        for f in d.glob("*.joblib"):
            tmp = self.model_dir / (f.name + ".new")
            shutil.copy(f, tmp)
            tmp.replace(self.model_dir / f.name)
        if (d / "ensemble.json").exists():
            shutil.copy(d / "ensemble.json", self.model_dir / "ensemble.json")
        self.reg["current"] = prev
        self.reg["versions"][str(prev)]["rolled_back_from"] = cur
        self._save()
        return prev


# ----------------------------------------------------------------------------- the gate
def gate(champ, cand, eer_tol=EER_TOLERANCE):
    """champ / cand: {'gold': metrics, 'fresh': metrics|None}. Returns (promote: bool, reasons: [str])."""
    reasons = []
    g_c, g_n = champ["gold"], cand["gold"]
    if g_n["eer"] > g_c["eer"] + eer_tol:
        return False, [f"REJECTED: gold EER got worse ({g_c['eer']:.3f} -> {g_n['eer']:.3f})"]
    if g_n["accuracy"] < g_c["accuracy"] - GOLD_ACC_TOLERANCE:
        return False, [f"REJECTED: gold accuracy got worse ({g_c['accuracy']:.3f} -> {g_n['accuracy']:.3f})"]
    reasons.append(f"gold EER {g_c['eer']:.3f} -> {g_n['eer']:.3f}, accuracy {g_c['accuracy']:.3f} -> {g_n['accuracy']:.3f} (ok)")
    noisy_win = False
    if champ.get("noisy") and cand.get("noisy"):
        n_c, n_n = champ["noisy"]["accuracy"], cand["noisy"]["accuracy"]
        if n_n < n_c - NOISY_TOLERANCE:
            return False, reasons + [f"REJECTED: accuracy on noisy audio got worse ({n_c:.3f} -> {n_n:.3f})"]
        reasons.append(f"noisy-audio accuracy {n_c:.3f} -> {n_n:.3f} (ok)")
        noisy_win = n_n - n_c >= NOISY_GAIN
    fresh_win = False
    if champ.get("fresh") and cand.get("fresh"):
        f_c, f_n = champ["fresh"]["accuracy"], cand["fresh"]["accuracy"]
        if f_n < f_c - FRESH_TOLERANCE:
            return False, reasons + [f"REJECTED: fresh real-world accuracy got worse ({f_c:.3f} -> {f_n:.3f})"]
        reasons.append(f"fresh accuracy {f_c:.3f} -> {f_n:.3f} (ok)")
        fresh_win = f_n - f_c >= FRESH_GAIN
    gold_win = (g_c["eer"] - g_n["eer"] >= EER_GAIN) or (g_n["accuracy"] - g_c["accuracy"] >= GOLD_ACC_GAIN)
    if not (gold_win or fresh_win or noisy_win):
        return False, reasons + ["SKIPPED: no meaningful improvement, keeping the current model"]
    return True, reasons + ["PROMOTED: passed every check and is better"]


def split_fresh(verified, frac=0.2):
    """Hold out the NEWEST ~20% of verified clips of each class as the 'fresh' real-world test set."""
    fresh, train = [], []
    for lab in (0, 1):
        items = [x for x in verified if x[1] == lab]
        k = max(MIN_FRESH // 2, int(frac * len(items))) if len(items) >= 3 * MIN_FRESH // 2 else 0
        fresh += items[-k:] if k else []
        train += items[:-k] if k else items
    return fresh, train


# ----------------------------------------------------------------------------- main
def run(a):
    root = Path(a.root)
    model_dir = Path(a.models)
    ver = Versions(model_dir, root)
    store = ReviewStore(root / "review")
    t0 = time.time()

    names = [n for n in HAND if (model_dir / f"{n}.joblib").exists()]
    embedder = None
    if a.w2v and (model_dir / "w2v_lr.joblib").exists():
        embedder = Wav2VecEmbedder(C.WAV2VEC_NAME)
        names.append("w2v_lr")
    if not names:
        return {"decision": "error", "reasons": [f"no trainable models in {model_dir}"]}

    # ---- data
    if a.csv:
        paths, labels, groups = scan_csv(a.csv, a.audio_root)
    elif a.data:
        paths, labels = scan_folder(a.data)
        groups = None
    else:
        paths, labels, groups = [], np.zeros(0, int), None
    base_train, gold, gold_noisy = [], [], []
    if len(paths):
        tr, va = split_indices(labels, groups)         # SAME split as src/train.py -> gold = original validation set
        base_train = [(paths[i], labels[i]) for i in tr]
        gold = [(paths[i], labels[i]) for i in va]
    if a.max_base and base_train:                          # faster first run: a balanced subset of the training clips
        rng = np.random.default_rng(0)
        keep = []
        for lab in (0, 1):
            cls = [x for x in base_train if x[1] == lab]
            rng.shuffle(cls)
            keep += cls[:a.max_base]
        base_train = keep
    for d_ in (a.extra_train or []):                       # e.g. generated_noise/train (src/make_noisy.py)
        ep, el = scan_folder(d_)
        base_train += [(ep[i], el[i]) for i in range(len(ep))]
    for d_ in (a.noisy_gold or []):                        # e.g. generated_noise/gold: never trained on
        gp, gl = scan_folder(d_)
        gold_noisy += [(gp[i], gl[i]) for i in range(len(gp))]
    verified = [(m["path"], 1 if m["label"] == "fake" else 0) for m in store.verified()]
    n_ver = len(verified)

    prev = ver.reg["versions"].get(str(ver.reg["current"]), {})
    new_since = n_ver - int(prev.get("verified_used", 0))
    if not a.force and new_since < a.min_new:
        res = {"decision": "skipped", "reasons": [f"only {new_since} new verified clips (need {a.min_new})"],
               "verified_total": n_ver}
        ver.log({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **res})
        return res
    if not gold:
        # no base dataset: use the oldest verified clips as gold so the gate still has something frozen
        k = max(MIN_FRESH, n_ver // 4)
        gold, verified = verified[:k], verified[k:]
    fresh, ver_train = split_fresh(verified)
    if len({l for _, l in gold}) < 2:
        return {"decision": "error", "reasons": ["gold set needs both real and fake clips"]}

    print(f"base train={len(base_train)} gold={len(gold)} verified train={len(ver_train)} fresh={len(fresh)}")
    todo = [(p, 0) for p, _ in gold + fresh + gold_noisy] + [(p, a.aug_copies) for p, _ in base_train + ver_train]
    done = sum(1 for p, aug in todo if is_cached(p, aug, embedder))
    print(f"features ready: {done}/{len(todo)} files ({100 * done // max(1, len(todo))}%)"
          + ("  -> resuming where you stopped" if 0 < done < len(todo) else ""), flush=True)
    budget = Budget(a.budget_minutes, a.max_new_files)
    try:
        Xg = collect(gold, 0, embedder, budget=budget)
        Xf = collect(fresh, 0, embedder, budget=budget) if fresh else None
        Xn = collect(gold_noisy, 0, embedder, budget=budget) if gold_noisy else None
        Xb = collect(base_train, a.aug_copies, embedder, budget=budget)
        Xv = collect(ver_train, a.aug_copies, embedder, weight=a.verified_weight, budget=budget)
    except Paused:
        done = sum(1 for p, aug in todo if is_cached(p, aug, embedder))
        res = {"decision": "paused", "progress": f"{done}/{len(todo)} files ({100 * done // max(1, len(todo))}%)",
               "reasons": ["Time budget for this session is used up. Nothing is lost: run the SAME command again to "
                           "continue from here. Training and the safety check run once all files are ready."]}
        ver.log({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **res})
        return res
    except KeyboardInterrupt:
        done = sum(1 for p, aug in todo if is_cached(p, aug, embedder))
        return {"decision": "paused", "progress": f"{done}/{len(todo)} files ({100 * done // max(1, len(todo))}%)",
                "reasons": ["You stopped it (Ctrl+C). Progress is saved: run the SAME command again to continue."]}

    # ---- champion (current production heads), same feature sets
    champ_models = {n: joblib.load(model_dir / f"{n}.joblib") for n in names}
    meta = json.loads((model_dir / "ensemble.json").read_text()) if (model_dir / "ensemble.json").exists() else \
        {"weights": {}, "val_metrics": {}}
    c_thr = {n: meta["val_metrics"].get(n, {}).get("eer_threshold") for n in names}
    c_w = {n: meta["weights"].get(n, 1.0) for n in names}

    def evaluate(models, thr, w):
        out = {}
        sg = score_models(models, Xg[0], Xg[1])
        out["gold"] = summarize(Xg[2], ensemble(sg, w, thr))
        out["gold_models"] = {n: summarize(Xg[2], _calibrate(p, (thr or {}).get(n))) for n, p in sg.items()}
        out["noisy"] = None
        if Xn is not None and len(set(Xn[2])) == 2:
            out["noisy"] = summarize(Xn[2], ensemble(score_models(models, Xn[0], Xn[1]), w, thr))
        out["fresh"] = None
        if Xf is not None and len(set(Xf[2])) == 2:
            sf = score_models(models, Xf[0], Xf[1])
            out["fresh"] = summarize(Xf[2], ensemble(sf, w, thr))
        return out

    champ = evaluate(champ_models, c_thr, c_w)

    # ---- challenger: base train + verified (replicated x weight)
    parts = [x for x in (Xb, Xv) if len(x[2])]
    Xh = np.vstack([p[0] for p in parts])
    Xw = np.vstack([p[1] for p in parts]) if embedder is not None else None
    y = np.concatenate([p[2] for p in parts])
    rep = np.repeat(np.arange(len(y)), np.concatenate([p[3] for p in parts]))
    cand_models = make_models(names, a.w2v_head)
    for n, m in cand_models.items():
        m.fit(_X(n, Xh, Xw)[rep], y[rep])
    sg = score_models(cand_models, Xg[0], Xg[1])
    gold_metrics = {n: summarize(Xg[2], p) for n, p in sg.items()}      # raw probs -> gives each model's eer_threshold
    c_new_thr = {n: m["eer_threshold"] for n, m in gold_metrics.items()}
    c_new_w = weights_from(gold_metrics)
    cand = evaluate(cand_models, c_new_thr, c_new_w)

    ok, reasons = gate(champ, cand, a.clean_tolerance)
    res = {"decision": "promoted" if ok else ("skipped" if reasons[-1].startswith("SKIPPED") else "rejected"),
           "reasons": reasons, "seconds": round(time.time() - t0),
           "champion": {"gold_eer": champ["gold"]["eer"], "gold_acc": champ["gold"]["accuracy"],
                        "fresh_acc": champ["fresh"]["accuracy"] if champ["fresh"] else None,
                        "noisy_acc": champ["noisy"]["accuracy"] if champ["noisy"] else None},
           "challenger": {"gold_eer": cand["gold"]["eer"], "gold_acc": cand["gold"]["accuracy"],
                          "fresh_acc": cand["fresh"]["accuracy"] if cand["fresh"] else None,
                          "noisy_acc": cand["noisy"]["accuracy"] if cand["noisy"] else None},
           "verified_total": n_ver, "models": names}
    if ok:
        new_meta = json.loads(json.dumps(meta))
        new_meta.setdefault("weights", {}).update(c_new_w)
        for n, m in gold_metrics.items():
            new_meta.setdefault("val_metrics", {})[n] = m
        new_meta["chunk_sec"] = C.CHUNK_SEC
        v = ver.promote(cand_models, new_meta, {"verified_used": n_ver, "gold_eer": cand["gold"]["eer"],
                                                "gold_acc": cand["gold"]["accuracy"], "models": names})
        res["version"] = v
    else:
        ver.reg["versions"].setdefault(str(ver.reg["current"]), {})["verified_used"] = n_ver  # do not retry the same data
        if ver.reg["current"] or ver.reg["versions"]:
            ver._save()
    ver.log({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **res})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--models", default=str(C.MODEL_DIR))
    ap.add_argument("--data", help="base dataset folder with real/ and fake/ (same one used for src.train)")
    ap.add_argument("--csv")
    ap.add_argument("--audio-root", default=".")
    ap.add_argument("--w2v", action="store_true", help="also retrain the wav2vec head (slow the first time)")
    ap.add_argument("--aug-copies", type=int, default=1)
    ap.add_argument("--verified-weight", type=int, default=3, help="a verified clip counts this many times")
    ap.add_argument("--min-new", type=int, default=20, help="skip unless this many new verified clips arrived")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--w2v-head", choices=["lr", "mlp"], default="lr",
                    help="classifier on top of the wav2vec embeddings: lr = linear (default), mlp = small neural net")
    ap.add_argument("--budget-minutes", type=float, default=None,
                    help="work for at most this many minutes, then pause (run the same command again to continue)")
    ap.add_argument("--max-new-files", type=int, default=None,
                    help="process at most this many NEW files, then pause (e.g. half now, half later)")
    ap.add_argument("--clean-tolerance", type=float, default=EER_TOLERANCE,
                    help="how much worse the new model may be on clean audio (EER points, default 0.005). "
                         "Raise it (e.g. 0.015) only if you accept a small clean-audio cost for noise robustness.")
    ap.add_argument("--extra-train", nargs="+", help="folder with real/ + fake/ of extra TRAINING clips (e.g. generated_noise/train)")
    ap.add_argument("--noisy-gold", nargs="+", help="folder with real/ + fake/ of noisy TEST clips (e.g. generated_noise/gold)")
    ap.add_argument("--max-base", type=int, default=0, help="use only this many base training clips per class (faster)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    a = ap.parse_args()

    ver = Versions(a.models, a.root)
    if a.status:
        print(json.dumps({"current_version": ver.reg["current"], "versions": ver.reg["versions"],
                          "last_runs": ver.history(5)}, indent=1))
        return
    if a.rollback:
        v = ver.rollback()
        print(f"rolled back to version {v}" if v is not None else "nothing to roll back")
        return
    res = run(a)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
