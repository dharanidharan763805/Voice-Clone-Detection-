"""Export models for mobile / edge deployment.

  python -m src.export --tflite     # CNN -> models/cnn.tflite
  python -m src.export --onnx       # RF/KNN pipelines -> models/*.onnx  (needs skl2onnx)
"""
import argparse

import joblib

from . import config as C
from .features import feature_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", action="store_true")
    ap.add_argument("--onnx", action="store_true")
    a = ap.parse_args()

    if a.tflite:
        import tensorflow as tf
        model = tf.keras.models.load_model(C.MODEL_DIR / "cnn.keras", compile=False)
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        (C.MODEL_DIR / "cnn.tflite").write_bytes(conv.convert())
        print("saved models/cnn.tflite")

    if a.onnx:
        from skl2onnx import to_onnx
        import numpy as np
        dim = len(feature_names())
        for name in ("rf", "knn"):
            f = C.MODEL_DIR / f"{name}.joblib"
            if f.exists():
                pipe = joblib.load(f)
                onx = to_onnx(pipe, np.zeros((1, dim), dtype=np.float32), options={id(pipe.steps[-1][1]): {"zipmap": False}})
                (C.MODEL_DIR / f"{name}.onnx").write_bytes(onx.SerializeToString())
                print(f"saved models/{name}.onnx")


if __name__ == "__main__":
    main()
