"""Build a multi-language REAL + FAKE training set on your own PC (one command, runs unattended, resumable).

    python -m src.build_dataset --list
    python -m src.build_dataset --langs en_us ta_in hi_in te_in --per-lang 200 --out data_multi
    python -m src.build_dataset --langs en_us ta_in --per-lang 200 --edge --out data_multi    # + Microsoft voices

REAL   Google FLEURS (CC-BY-4.0): real people reading sentences, 100+ languages.        (downloaded from Hugging Face)
FAKE   the SAME sentences spoken by speech generators:
         MMS-TTS (Meta, 1100+ languages)                                                 (downloaded from Hugging Face)
         Edge neural voices (Microsoft) with --edge: high quality, many accents       (online service: check its terms)
Because real and fake say the same words, the model has to learn VOICE artefacts, not language or topic.

Shortcut guard: real and fake clips get exactly the same random treatment (volume, background noise, phone / mp3 /
WhatsApp-style codecs). Otherwise a model could learn "clean = fake" or "noisy = real" instead of the voice.

Output:  <out>/real/*.wav  <out>/fake/*.wav  <out>/manifest.csv  (path,label,speaker,language,source,degraded)
Use it with:   python -m src.train --csv <out>/manifest.csv --audio-root <out>      (speaker/voice-independent split)
or merge into your data folder:   xcopy <out>\\real data\\real /E  &  xcopy <out>\\fake data\\fake /E

Tested here: file handling, naming, the shortcut guard and the manifest (with stand-ins for the downloads).
NOT tested here (no internet to those sites): the real downloads and the TTS models. Errors are caught per language
and explained, so one failing language never stops the others.
"""
import argparse
import asyncio
import csv
import shutil
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from . import config as C
from .make_shifted import RECIPES, _encoders, degrade, load_any
from .noise_eval import KINDS, add_noise

# FLEURS code -> (name, MMS-TTS code, Edge locale)
LANGS = {
    "en_us": ("English (US)", "eng", "en-US"), "ta_in": ("Tamil", "tam", "ta-IN"), "hi_in": ("Hindi", "hin", "hi-IN"),
    "te_in": ("Telugu", "tel", "te-IN"), "ml_in": ("Malayalam", "mal", "ml-IN"), "kn_in": ("Kannada", "kan", "kn-IN"),
    "bn_in": ("Bengali", "ben", "bn-IN"), "mr_in": ("Marathi", "mar", "mr-IN"), "gu_in": ("Gujarati", "guj", "gu-IN"),
    "es_419": ("Spanish", "spa", "es-MX"), "fr_fr": ("French", "fra", "fr-FR"), "de_de": ("German", "deu", "de-DE"),
    "ar_eg": ("Arabic", "ara", "ar-EG"), "ru_ru": ("Russian", "rus", "ru-RU"),
}
MIN_SEC, MAX_SEC = 1.5, 12.0


# ----------------------------------------------------------------------------- sources (network)
def fleurs_real(lang, n, split, tmp):
    """n real utterances of a language: [{'wav': Path, 'text': str, 'speaker': str}] from Google FLEURS."""
    from huggingface_hub import hf_hub_download
    tsv = hf_hub_download("google/fleurs", f"data/{lang}/{split}.tsv", repo_type="dataset")
    tar = hf_hub_download("google/fleurs", f"data/{lang}/audio/{split}.tar.gz", repo_type="dataset")
    rows = []
    with open(tsv, encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t"):
            if len(r) >= 3:
                rows.append({"file": r[1], "text": r[2], "gender": (r[-1] if r[-1].upper() in ("MALE", "FEMALE", "OTHER") else "unk").lower()})
    want = {r["file"]: r for r in rows[: max(n * 3, n + 20)]}
    out = []
    with tarfile.open(tar) as t:
        for m in t:
            name = Path(m.name).name
            if name in want and len(out) < n * 3:
                dst = Path(tmp) / f"{lang}_{name}"
                dst.write_bytes(t.extractfile(m).read())
                r = want[name]
                out.append({"wav": dst, "text": r["text"], "speaker": f"fleurs-{lang}-{r['gender']}"})
    return out


def mms_synth(lang, texts):
    """[(waveform, sr) or None] for each text using Meta MMS-TTS."""
    import torch
    from transformers import AutoTokenizer, VitsModel
    iso = LANGS[lang][1]
    tok, model = AutoTokenizer.from_pretrained(f"facebook/mms-tts-{iso}"), VitsModel.from_pretrained(f"facebook/mms-tts-{iso}")
    out = []
    for t in texts:
        try:
            ids = tok(t, return_tensors="pt")
            if ids["input_ids"].numel() == 0:
                out.append(None)
                continue
            with torch.no_grad():
                out.append((model(**ids).waveform[0].numpy(), model.config.sampling_rate))
        except Exception:
            out.append(None)
    return out


def edge_synth(lang, texts, tmp):
    """[(waveform, sr, voice) or None] using Microsoft Edge neural voices of that locale (needs internet)."""
    import edge_tts

    async def go():
        loc = LANGS[lang][2]
        voices = [v["ShortName"] for v in await edge_tts.list_voices() if v["Locale"] == loc][:4]
        if not voices:
            return [None] * len(texts)
        res = []
        for i, t in enumerate(texts):
            v = voices[i % len(voices)]
            f = Path(tmp) / f"edge_{lang}_{i}.mp3"
            try:
                await edge_tts.Communicate(t, v).save(str(f))
                y = load_any(f, MAX_SEC * 2)
                res.append((y, C.SR, v))
            except Exception:
                res.append(None)
        return res
    return asyncio.run(go())


# ----------------------------------------------------------------------------- finishing (identical for real and fake)
def finish_clip(y, sr, rng, p_degrade=0.5, pool=None):
    """16 kHz mono, trimmed, random volume, and with probability p the SAME kind of degradation for every class."""
    import librosa
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != C.SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=C.SR)
    y, _ = librosa.effects.trim(y, top_db=35)
    y = y[: int(MAX_SEC * C.SR)]
    if len(y) < MIN_SEC * C.SR:
        return None, None
    y = y / (np.max(np.abs(y)) + 1e-8) * rng.uniform(0.3, 0.95)
    pool = pool if pool is not None else []
    kinds = [k for k in KINDS if k != "babble" or len(pool) >= 3]   # babble = other voices: needs a few other clips
    clean = y.copy()
    tag = "none"
    if rng.random() < p_degrade:
        kind = rng.choice(["noise", "codec", "both"])
        if kind in ("noise", "both"):
            y = add_noise(y, rng.choice(kinds), float(rng.uniform(8, 25)), rng, pool or [y])
            y = y / (np.max(np.abs(y)) + 1e-8) * 0.9
        if kind in ("codec", "both"):
            have = _encoders()
            recs = [r for r in RECIPES if r[2] in have and r[0] != "noisyopus"] or RECIPES[:1]
            rec = recs[rng.integers(len(recs))]
            with tempfile.TemporaryDirectory() as td:
                f = Path(td) / f"x{rec[4]}"
                degrade(y, rec, rng, f)
                y = load_any(f, MAX_SEC + 1)
        tag = str(kind)
    pool.append(clean)                                     # later clips can use this one as "other voices" in babble noise
    del pool[:-40]
    return y.astype(np.float32), tag


# ----------------------------------------------------------------------------- the build
def build(langs, per_lang, out, split="dev", edge=False, seed=0, p_degrade=0.5, real_dir=None):
    out = Path(out)
    (out / "real").mkdir(parents=True, exist_ok=True)
    (out / "fake").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    manifest, report, pool = [], {}, []

    def add(y, sr, label, spk, lang, src, idx, tag_rng):
        y2, tag = finish_clip(y, sr, tag_rng, p_degrade, pool)
        if y2 is None:
            return False
        name = f"{src}-{lang}-{spk}_{idx:04d}_chunk00.wav"
        sf.write(out / label / name, y2, C.SR)
        manifest.append({"path": f"{label}/{name}", "label": label, "speaker": f"{src}-{lang}-{spk}", "language": lang,
                         "source": src, "degraded": tag})
        return True

    for lang in langs:
        rep = report.setdefault(lang, {"real": 0, "fake_mms": 0, "fake_edge": 0, "notes": []})
        with tempfile.TemporaryDirectory() as tmp:
            try:
                real = fleurs_real(lang, per_lang, split, tmp)
            except Exception as e:
                rep["notes"].append(f"real audio not downloaded: {str(e)[:120]}")
                continue
            kept = []
            for i, r in enumerate(real):
                if rep["real"] >= per_lang:
                    break
                try:
                    y = load_any(r["wav"], MAX_SEC * 2)
                except Exception:
                    continue
                if add(y, C.SR, "real", r["speaker"].split("-")[-1], lang, "fleurs", i, np.random.default_rng(rng.integers(1 << 31))):
                    rep["real"] += 1
                    kept.append(r["text"])
            texts = kept[:per_lang]
            n_mms = len(texts) if not edge else len(texts) // 2
            try:
                for i, w in enumerate(mms_synth(lang, texts[:n_mms])):
                    if w is not None and add(w[0], w[1], "fake", "vits", lang, "mms", i, np.random.default_rng(rng.integers(1 << 31))):
                        rep["fake_mms"] += 1
            except Exception as e:
                rep["notes"].append(f"MMS-TTS failed: {str(e)[:120]}")
            if edge:
                try:
                    for i, w in enumerate(edge_synth(lang, texts[n_mms:], tmp)):
                        if w is not None and add(w[0], w[1], "fake", w[2].replace("-", ""), lang, "edge", i, np.random.default_rng(rng.integers(1 << 31))):
                            rep["fake_edge"] += 1
                except Exception as e:
                    rep["notes"].append(f"Edge-TTS failed (pip install edge-tts; needs internet): {str(e)[:100]}")
    if real_dir:                                           # your own real clips: <real_dir>/<lang>/*.wav|mp3|...
        for f in sorted(Path(real_dir).rglob("*")):
            if f.suffix.lower() in {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".opus"}:
                lang = f.parent.name
                try:
                    add(load_any(f, MAX_SEC * 2), C.SR, "real", "own", lang, "local", abs(hash(f.name)) % 10000, np.random.default_rng(rng.integers(1 << 31)))
                except Exception:
                    continue
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "speaker", "language", "source", "degraded"])
        w.writeheader()
        w.writerows(manifest)
    return report, manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["en_us", "ta_in", "hi_in"])
    ap.add_argument("--per-lang", type=int, default=200, help="real clips per language (fakes are matched to them)")
    ap.add_argument("--out", default="data_multi")
    ap.add_argument("--fleurs-split", default="dev", choices=["dev", "test", "train"], help="dev/test are small downloads")
    ap.add_argument("--edge", action="store_true", help="also fake voices from Microsoft Edge neural voices")
    ap.add_argument("--real-dir", help="folder of your own real clips: <dir>/<language>/file.wav")
    ap.add_argument("--degrade", type=float, default=0.5, help="share of clips (real AND fake alike) that get noise / codecs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, (name, mms, edge) in LANGS.items():
            print(f"{k:8s} {name:16s} MMS-TTS: {mms}   Edge: {edge}")
        return
    bad = [l for l in a.langs if l not in LANGS]
    if bad:
        ap.error(f"unknown language code(s) {bad}; see --list")
    report, manifest = build(a.langs, a.per_lang, a.out, a.fleurs_split, a.edge, a.seed, a.degrade, a.real_dir)
    print("\nlanguage   real   fake(mms)  fake(edge)   notes")
    for l, r in report.items():
        print(f"{l:9s} {r['real']:5d}  {r['fake_mms']:9d}  {r['fake_edge']:10d}   {'; '.join(r['notes'])}")
    n_r = sum(1 for m in manifest if m["label"] == "real")
    print(f"\n{len(manifest)} clips written to {a.out} ({n_r} real, {len(manifest) - n_r} fake) + manifest.csv")


if __name__ == "__main__":
    main()
