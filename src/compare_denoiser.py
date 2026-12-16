"""Is YOUR noise remover safe to use before scanning?  (Adobe Enhance, Krisp, Audacity, an app ... any tool)

A denoiser can do two opposite things to a deepfake detector:
    * help:  a REAL voice buried in noise stops looking fake                      (what you saw)
    * hurt:  a FAKE voice loses its tell-tale artefacts and starts to look REAL   (dangerous)
One lucky clip proves neither. This tool checks both, on clips whose truth you know.

    eval_noise/orig/real/a.mp3     eval_noise/clean/real/a.mp3    <- same name, after your noise remover
    eval_noise/orig/fake/b.mp3     eval_noise/clean/fake/b.mp3

    python -m src.compare_denoiser            (5+ real and 5+ fake pairs; more is better)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import config as C
from .agents import run_agents
from .detector import Detector
from .make_shifted import load_any

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".mp4", ".mov", ".mkv", ".webm", ".amr"}


def app_prob(det, path):
    """Exactly what the app would show: the agents' final probability of fake."""
    y = load_any(path, 45.0)
    res = det.predict_waveform(y, C.SR, hop_sec=C.CHUNK_SEC, max_chunks=12, use_memory=False)
    return float(run_agents({"y": y, "sr": C.SR, "res": res, "weights": det.weights, "src": str(path)})["p_fake"])


def run(a):
    root = Path(a.root)
    det = Detector(a.models)
    rows, missing = [], []
    for cls, lab in (("real", 0), ("fake", 1)):
        for f in sorted((root / "eval_noise" / "orig" / cls).glob("*")):
            if f.suffix.lower() not in AUDIO_EXT:
                continue
            twin = next((g for g in sorted((root / "eval_noise" / "clean" / cls).glob(f.stem + "*"))
                         if g.suffix.lower() in AUDIO_EXT), None)
            if twin is None:
                missing.append(f.name)
                continue
            rows.append({"clip": f.name, "truth": cls, "label": lab, "original": app_prob(det, f), "cleaned": app_prob(det, twin)})
    n = {c: sum(1 for r in rows if r["truth"] == c) for c in ("real", "fake")}
    if min(n.values()) < a.min_each:
        return {"decision": "need_more_pairs", "pairs": n, "missing_cleaned_version": missing[:10],
                "reasons": [f"Need at least {a.min_each} real and {a.min_each} fake pairs (original + cleaned, same file name) "
                            f"in {root / 'eval_noise'}\\orig\\real|fake and \\clean\\real|fake. Fakes matter most: "
                            "without them you cannot know whether cleaning hides a fake."]}
    y = np.array([r["label"] for r in rows])
    po, pc = np.array([r["original"] for r in rows]), np.array([r["cleaned"] for r in rows])
    stat = lambda p: {"accuracy": round(float(np.mean((p >= 0.5) == y)), 3),
                      "real_correct": round(float(np.mean(p[y == 0] < 0.5)), 3),
                      "fake_caught": round(float(np.mean(p[y == 1] >= 0.5)), 3)}
    so, sc = stat(po), stat(pc)
    hid = [r["clip"] for r in rows if r["label"] == 1 and r["original"] >= 0.5 and r["cleaned"] < 0.5]
    framed = [r["clip"] for r in rows if r["label"] == 0 and r["original"] < 0.5 and r["cleaned"] >= 0.5]
    helped = [r["clip"] for r in rows if r["label"] == 0 and r["original"] >= 0.5 and r["cleaned"] < 0.5]
    if hid or framed or sc["accuracy"] < so["accuracy"] or sc["fake_caught"] < so["fake_caught"]:
        decision = "not_safe"
        reasons = ["Cleaning " + (f"HID {len(hid)} fake voice(s) (they now look real). " if hid else "") +
                   (f"made {len(framed)} real voice(s) look fake. " if framed else "") +
                   ("Accuracy dropped. " if sc["accuracy"] < so["accuracy"] else "") +
                   "Do not use this noise remover before scanning, or only trust a result when the original and the "
                   "cleaned version AGREE."]
    elif so["accuracy"] < 0.6 or so["fake_caught"] < 0.3:
        if sc["accuracy"] - so["accuracy"] >= 0.15 and sc["fake_caught"] > so["fake_caught"]:
            decision, reasons = "helps", ["Cleaning clearly helped on these clips (more fakes AND reals correct). "
                                          "Confirm with more clips before relying on it."]
        else:
            decision, reasons = "inconclusive", [
                "The models already fail on the ORIGINAL noisy clips, so this test cannot show whether cleaning hides "
                "fakes. Use clips the models handle (or more clips) and run it again."]
    else:
        decision, reasons = "safe_to_use", [f"On {len(rows)} pairs cleaning lost no fake and accuracy did not drop. "
                                            "Small samples are noisy: re-check with more clips."]
    return {"pairs": n, "original": so, "after_noise_remover": sc,
            "real_clips_fixed_by_cleaning": helped, "FAKES_HIDDEN_by_cleaning": hid,
            "real_clips_wrongly_flagged_by_cleaning": framed, "decision": decision, "reasons": reasons}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(C.ROOT))
    ap.add_argument("--models", default=str(C.MODEL_DIR))
    ap.add_argument("--min-each", type=int, default=5)
    print(json.dumps(run(ap.parse_args()), indent=1))


if __name__ == "__main__":
    main()
