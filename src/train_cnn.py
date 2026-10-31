"""Train the 2D CNN on log-mel spectrogram images (with SpecAugment-style masking).

  python -m src.train_cnn --data data/scenefake --epochs 30 --aug-copies 1
Uses the same deterministic train/val split as src.train.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from . import config as C
from .data import iter_chunks, scan_csv, scan_folder, split_indices
from .features import logmel_image
from .metrics import summarize


def build_model():
    import tensorflow as tf
    from tensorflow.keras import layers, models

    inp = layers.Input((C.N_MELS_IMG, C.IMG_FRAMES, 1))
    x = inp
    for i, f in enumerate([32, 64, 128]):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(f, 3, padding="same", use_bias=False,
                          name="last_conv" if i == 2 else None)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        if i < 2:
            x = layers.MaxPool2D(2)(x)
            x = layers.Dropout(0.2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inp, out, name="logmel_cnn")


def spec_augment(x, y):
    import tensorflow as tf
    H, W = C.N_MELS_IMG, C.IMG_FRAMES
    f = tf.random.uniform([], 0, 8, dtype=tf.int32)
    f0 = tf.random.uniform([], 0, H - f, dtype=tf.int32)
    t = tf.random.uniform([], 0, 24, dtype=tf.int32)
    t0 = tf.random.uniform([], 0, W - t, dtype=tf.int32)
    mf = tf.concat([tf.ones([f0, W, 1]), tf.zeros([f, W, 1]), tf.ones([H - f0 - f, W, 1])], 0)
    mt = tf.concat([tf.ones([H, t0, 1]), tf.zeros([H, t, 1]), tf.ones([H, W - t0 - t, 1])], 1)
    return x * mf * mt, y


def load_images(paths, labels, chunks_per_file, aug_copies, seed, desc):
    X, y = [], []
    for chunk, lab, _ in tqdm(iter_chunks(paths, labels, chunks_per_file, aug_copies, seed), desc=desc):
        X.append(logmel_image(chunk))
        y.append(lab)
    return np.stack(X), np.array(y, dtype=np.float32)


def main():
    import tensorflow as tf

    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--csv")
    ap.add_argument("--audio-root", default=".")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--aug-copies", type=int, default=1)
    ap.add_argument("--chunks-per-file", type=int, default=2)
    ap.add_argument("--max-files", type=int, default=0)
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
    Xtr, ytr = load_images([paths[i] for i in tr], labels[tr], a.chunks_per_file, a.aug_copies, 0, "train")
    Xva, yva = load_images([paths[i] for i in va], labels[va], a.chunks_per_file, 0, 1, "val")
    print(f"chunks: train={len(ytr)} val={len(yva)}")

    n0, n1 = (ytr == 0).sum(), (ytr == 1).sum()
    class_weight = {0: len(ytr) / (2 * max(n0, 1)), 1: len(ytr) / (2 * max(n1, 1))}

    ds = (tf.data.Dataset.from_tensor_slices((Xtr, ytr)).shuffle(4096)
          .map(spec_augment, num_parallel_calls=tf.data.AUTOTUNE)
          .batch(a.batch).prefetch(tf.data.AUTOTUNE))
    val_ds = tf.data.Dataset.from_tensor_slices((Xva, yva)).batch(a.batch)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    cbs = [
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        tf.keras.callbacks.ModelCheckpoint(str(out / "cnn.keras"), monitor="val_auc", mode="max", save_best_only=True),
    ]
    hist = model.fit(ds, validation_data=val_ds, epochs=a.epochs, class_weight=class_weight, callbacks=cbs)

    model.save(out / "cnn.keras")
    p = model.predict(Xva, verbose=0)[:, 0]
    m = summarize(yva, p)
    print(f"[cnn] acc={m['accuracy']:.4f} auc={m['auc']} eer={m['eer']}")

    meta_path = out / "ensemble.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"weights": {}, "val_metrics": {}}
    meta["weights"]["cnn"] = max(0.0, 1 - 2 * (m["eer"] if m["eer"] is not None else 0.5))
    meta["val_metrics"]["cnn"] = m
    meta_path.write_text(json.dumps(meta, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        ax[0].plot(hist.history["accuracy"], label="train")
        ax[0].plot(hist.history["val_accuracy"], label="val")
        ax[0].set_title("accuracy"); ax[0].legend()
        ax[1].plot(hist.history["loss"], label="train")
        ax[1].plot(hist.history["val_loss"], label="val")
        ax[1].set_title("loss"); ax[1].legend()
        fig.tight_layout()
        fig.savefig(out / "cnn_training_curves.png", dpi=120)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
