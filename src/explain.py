"""Explainability helpers.

* shap_groups  : which feature groups (MFCC, LFCC, mel, ...) pushed the RF towards "fake"
* gradcam      : which time-frequency regions of the log-mel image the CNN looked at
"""
import numpy as np

from . import config as C
from .features import feature_groups, handcrafted_features, logmel_image


def shap_groups(detector, chunk, model_name="rf"):
    """Returns {feature_group: signed SHAP sum toward 'fake'} for one 3-s chunk."""
    import shap
    pipe = detector.models[model_name]
    scaler, clf = pipe.steps[0][1], pipe.steps[-1][1]
    x = scaler.transform(handcrafted_features(chunk)[None])
    sv = shap.TreeExplainer(clf).shap_values(x)
    if isinstance(sv, list):          # old shap: list per class
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # new shap: (n, features, classes)
        sv = sv[..., 1]
    sv = sv[0]
    out, i = {}, 0
    for g, d in feature_groups():
        grp = g.split("_")[0]
        out[grp] = out.get(grp, 0.0) + float(sv[i:i + d].sum())
        i += d
    return out


def gradcam(detector, chunk):
    """Grad-CAM heat-map (64 x 188) for the CNN's 'fake' output."""
    import tensorflow as tf
    model = detector.cnn
    img = logmel_image(chunk)[None]
    conv = model.get_layer("last_conv")
    gm = tf.keras.models.Model(model.input, [conv.output, model.output])
    with tf.GradientTape() as tape:
        fmap, pred = gm(img)
        loss = pred[:, 0]
    grads = tape.gradient(loss, fmap)
    w = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * fmap, axis=-1, keepdims=True))
    cam = tf.image.resize(cam, (C.N_MELS_IMG, C.IMG_FRAMES))[0, ..., 0].numpy()
    cam = cam / (cam.max() + 1e-8)
    return img[0, ..., 0], cam


def plot_gradcam(spec, cam):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.imshow(spec, origin="lower", aspect="auto", cmap="magma")
    ax.imshow(cam, origin="lower", aspect="auto", cmap="jet", alpha=0.4)
    ax.set_xlabel("time frames"); ax.set_ylabel("mel bands")
    ax.set_title("Grad-CAM: regions driving the 'fake' score")
    fig.tight_layout()
    return fig
