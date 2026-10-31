"""Dataset scanning, splitting and chunk iteration."""
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from . import config as C
from .augment import random_augment
from .features import fix_length, load_audio, normalize, split_chunks

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
REAL_NAMES = {"real", "bonafide", "bona_fide", "genuine", "human"}
FAKE_NAMES = {"fake", "spoof", "deepfake", "ai", "synthetic"}


def scan_folder(root):
    """Expects  root/**/real/*.wav  and  root/**/fake/*.wav
    (folder names real|bonafide|genuine  vs  fake|spoof|deepfake)."""
    root = Path(root)
    paths, labels = [], []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in AUDIO_EXT:
            continue
        parts = {x.lower() for x in p.relative_to(root).parts[:-1]}
        if parts & REAL_NAMES:
            labels.append(0)
        elif parts & FAKE_NAMES:
            labels.append(1)
        else:
            continue
        paths.append(p)
    if not paths:
        raise FileNotFoundError(f"No labelled audio found under {root}. "
                                "Expected sub-folders named real/ and fake/.")
    return paths, np.array(labels)


def scan_csv(csv_path, audio_root="."):
    """CSV with columns: path,label[,speaker]. label = real/fake or 0/1."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    root = Path(audio_root)
    paths = [Path(p) if Path(p).is_absolute() else root / p for p in df["path"]]
    lab = df["label"].astype(str).str.lower().map(
        {"real": 0, "bonafide": 0, "0": 0, "fake": 1, "spoof": 1, "1": 1})
    groups = df["speaker"].values if "speaker" in df.columns else None
    return paths, lab.values.astype(int), groups


def split_indices(labels, groups=None, test_size=0.2, seed=42):
    idx = np.arange(len(labels))
    if groups is not None:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, va = next(gss.split(idx, labels, groups))
        return tr, va
    print("[warn] no speaker column -> stratified split. Speakers may appear in both "
          "train and validation, which inflates accuracy. Provide --csv with a "
          "'speaker' column for a speaker-independent split.")
    return train_test_split(idx, test_size=test_size, stratify=labels, random_state=seed)


def iter_chunks(paths, labels, chunks_per_file=2, aug_copies=0, seed=0, max_seconds=12.0):
    """Yield (chunk_waveform, label, is_augmented) for every file."""
    rng = np.random.default_rng(seed)
    n = int(C.CHUNK_SEC * C.SR)
    for p, lab in zip(paths, labels):
        try:
            y = load_audio(str(p), max_seconds=max_seconds)
        except Exception as e:  # corrupt file
            print(f"[skip] {p}: {e}")
            continue
        chunks, _ = split_chunks(y, hop_sec=C.CHUNK_SEC)
        if len(chunks) > chunks_per_file:
            keep = sorted(rng.choice(len(chunks), chunks_per_file, replace=False))
            chunks = [chunks[i] for i in keep]
        for c in chunks:
            yield c, int(lab), False
            for _ in range(aug_copies):
                a = normalize(fix_length(random_augment(c, C.SR, rng), n))
                yield a, int(lab), True
