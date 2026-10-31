"""Train the classical models (RF, KNN, optional wav2vec-LogReg) and write ensemble.json.

  python -m src.train --data data/scenefake --aug-copies 1
  python -m src.train --data data/scenefake --w2v            # + wav2vec 2.0 embeddings
  python -m src.train --csv meta.csv --audio-root data/      # speaker-independent split
"""
import argparse
import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from . import config as C
from .data import iter_chunks, scan_csv, scan_folder, split_indices
from .features import Wav2VecEmbedder, handcrafted_features
from .metrics import summarize

GC_EVERY = 100          # free memory every N chunks (helps avoid slow OOM on long CPU runs)
CKPT_EVERY = 50         # write a resumable checkpoint every N chunks


def _stack_free(lst):
    """Stack a list of 1-D arrays into one float32 array while releasing the list items (low peak RAM)."""
    out = np.empty((len(lst), lst[0].shape[0]), dtype=np.float32)
    for k in range(len(lst)):
        out[k] = lst[k]
        lst[k] = None
    return out


def _save_part(ckpt_dir, desc, start, Xh, Xw, y, has_w):
    """Write only the NEW chunks since the last save (small file, no big array copy)."""
    p = Path(ckpt_dir) / f"_ckpt_{desc}_part_{start:07d}.npz"
    tmp = p.with_name(p.stem + "_tmp.npz")
    np.savez(tmp,
             Xh=np.asarray(Xh, dtype=np.float32),
             Xw=np.asarray(Xw, dtype=np.float32) if has_w else np.zeros(0, dtype=np.float32),
             y=np.array(y))
    tmp.replace(p)


def build(paths, labels, chunks_per_file, aug_copies, embedder, seed, desc, ckpt_dir=None):
    has_w = embedder is not None
    Xh, Xw, y = [], [], []
    saved = 0   # chunks already safely on disk

    if ckpt_dir:
        base = Path(ckpt_dir) / f"_ckpt_{desc}.npz"          # old single-file checkpoint (still supported)
        if base.exists():
            with np.load(base, allow_pickle=True) as d:     # 'with' closes the file (Windows)
                Xh = list(np.asarray(d["Xh"], dtype=np.float32))
                Xw = list(np.asarray(d["Xw"], dtype=np.float32)) if d["Xw"].size else []
                y = list(d["y"])
        for part in sorted(Path(ckpt_dir).glob(f"_ckpt_{desc}_part_*.npz")):
            if part.stem.endswith("_tmp"):
                continue
            if int(part.stem.split("_part_")[1]) != len(y):
                break
            with np.load(part) as d:
                Xh += list(d["Xh"])
                if d["Xw"].size:
                    Xw += list(d["Xw"])
                y += list(d["y"])
        saved = len(y)
        if saved:
            print(f"[resume] {desc}: found checkpoint with {saved} chunks already done, continuing...")

    start_i = saved
    for i, (chunk, lab, _) in enumerate(tqdm(iter_chunks(paths, labels, chunks_per_file, aug_copies, seed), desc=desc)):
        if i < start_i:
            continue
        Xh.append(handcrafted_features(chunk))
        if has_w:
            Xw.append(embedder.embed(chunk))
        y.append(lab)

        if (i + 1) % GC_EVERY == 0:
            gc.collect()

        if ckpt_dir and (i + 1) % CKPT_EVERY == 0:
            _save_part(ckpt_dir, desc, saved, Xh[saved:], Xw[saved:] if has_w else [], y[saved:], has_w)
            saved = len(y)

    result = _stack_free(Xh), (_stack_free(Xw) if has_w else None), np.array(y)
    if ckpt_dir:   # done -> remove checkpoints so a future fresh run doesn't resume stale data
        for f in Path(ckpt_dir).glob(f"_ckpt_{desc}*.npz"):
            f.unlink()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="folder with real/ and fake/ sub-folders")
    ap.add_argument("--csv", help="CSV: path,label[,speaker]")
    ap.add_argument("--audio-root", default=".")
    ap.add_argument("--w2v", action="store_true", help="also train wav2vec 2.0 embedding head")
    ap.add_argument("--w2v-name", default=C.WAV2VEC_NAME)
    ap.add_argument("--aug-copies", type=int, default=1)
    ap.add_argument("--chunks-per-file", type=int, default=2)
    ap.add_argument("--max-files", type=int, default=0, help="debug: limit number of files")
    ap.add_argument("--out", default=str(C.MODEL_DIR))
    a = ap.parse_args()

    groups = None
    if a.csv:
        paths, labels, groups = scan_csv(a.csv, a.audio_root)
    elif a.data:
        paths, labels = scan_folder(a.data)
    else:
        ap.error("give --data or --csv")

    if a.max_files:
        rng = np.random.default_rng(0)
        keep = np.sort(rng.choice(len(paths), min(a.max_files, len(paths)), replace=False))
        paths = [paths[i] for i in keep]
        labels = labels[keep]
        groups = groups[keep] if groups is not None else None

    tr, va = split_indices(labels, groups)
    print(f"files: train={len(tr)} val={len(va)} | real={int((labels==0).sum())} fake={int((labels==1).sum())}")

    Path(a.out).mkdir(parents=True, exist_ok=True)
    embedder = Wav2VecEmbedder(a.w2v_name) if a.w2v else None
    Xh_tr, Xw_tr, y_tr = build([paths[i] for i in tr], labels[tr], a.chunks_per_file, a.aug_copies, embedder, 0, "train", ckpt_dir=a.out)
    Xh_va, Xw_va, y_va = build([paths[i] for i in va], labels[va], a.chunks_per_file, 0, embedder, 1, "val", ckpt_dir=a.out)
    print(f"chunks: train={len(y_tr)} val={len(y_va)}  handcrafted dim={Xh_tr.shape[1]}")

    models = {
        "rf": (make_pipeline(StandardScaler(), RandomForestClassifier(
            n_estimators=400, class_weight="balanced_subsample", n_jobs=-1, random_state=42)), "h"),
        "knn": (make_pipeline(StandardScaler(), KNeighborsClassifier(
            n_neighbors=7, weights="distance", n_jobs=-1)), "h"),
    }
    if embedder is not None:
        models["w2v_lr"] = (make_pipeline(StandardScaler(), LogisticRegression(
            C=0.5, max_iter=3000, class_weight="balanced")), "w")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    val_scores, val_metrics = {}, {}
    for name, (model, kind) in models.items():
        Xtr, Xva = (Xh_tr, Xh_va) if kind == "h" else (Xw_tr, Xw_va)
        t = time.time()
        model.fit(Xtr, y_tr)
        p = model.predict_proba(Xva)[:, 1]
        val_scores[name] = p
        val_metrics[name] = summarize(y_va, p)
        joblib.dump(model, out / f"{name}.joblib")
        m = val_metrics[name]
        print(f"[{name}] acc={m['accuracy']:.4f} auc={m['auc']} eer={m['eer']} ({time.time()-t:.0f}s)")

    weights = {n: max(0.0, 1 - 2 * (m["eer"] if m["eer"] is not None else 0.5))
               for n, m in val_metrics.items()}
    if sum(weights.values()) == 0:
        weights = {n: 1.0 for n in weights}
    tot = sum(weights.values())
    ens = sum(weights[n] * val_scores[n] for n in weights) / tot
    val_metrics["ensemble"] = summarize(y_va, ens)
    print(f"[ensemble] acc={val_metrics['ensemble']['accuracy']:.4f} eer={val_metrics['ensemble']['eer']}")

    meta_path = out / "ensemble.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"weights": {}, "val_metrics": {}}
    meta["weights"].update(weights)
    meta["val_metrics"].update(val_metrics)
    meta["chunk_sec"] = C.CHUNK_SEC
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"saved models -> {out}")


if __name__ == "__main__":
    main()
