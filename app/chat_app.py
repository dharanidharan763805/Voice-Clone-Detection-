"""Chat-style DeepFake Voice Detector (Streamlit front end).

Run from the project folder:
    streamlit run app/chat_app.py

Needs: streamlit >= 1.43 (chat_input file upload).   Optional: pip install groq
Optional AI explanation: set GROQ_API_KEY (free key from console.groq.com).
Only numbers (never the audio) are sent to Groq.

What it gives you
  * Chat page  : attach audio or video (wav, mp3, m4a, opus, mp4 ...) -> verdict card,
                 per-model chart, timeline, optional AI explanation.
  * Recents    : every scan is saved (history/scan_history.json); click one to reopen it.
  * Dashboard  : totals, model accuracy table, scans per day, feedback stats.
  * Feedback   : "Actually REAL / Actually FAKE" saves the clip to feedback/real or
                 feedback/fake so you can add it to the training data later.

Live microphone detection stays in the classic app:  streamlit run app/streamlit_app.py
"""
import hmac
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as C                     # noqa: E402
from src.detector import Detector               # noqa: E402
from src.features import load_audio             # noqa: E402
from src.accounts import Accounts                # noqa: E402
from src.familiarity import score as familiarity_score   # noqa: E402
from src.denoise import noise_db, denoise, load_noise_policy, NOISY_BELOW_DB   # noqa: E402
from src.agents import (run_agents, explain as agent_explain, answer_question,   # noqa: E402
                        load_calibration)
from src.review import ReviewStore               # noqa: E402
from src.learner import (FeedbackMemory, support_for, weight_for_support,   # noqa: E402
                         W_SURE, W_UNSURE)

st.set_page_config(page_title="Voice Detector", page_icon="🔊", layout="wide")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ui_theme                                  # noqa: E402
ui_theme.inject()

HISTORY_FILE = ROOT / "history" / "scan_history.json"
FEEDBACK_DIR = ROOT / "feedback"
REVIEW_DIR = ROOT / "review"
store = ReviewStore(REVIEW_DIR)
PUBLIC = os.environ.get("DFV_PUBLIC") == "1"          # public website: sign-in, private data per user
ACCOUNTS_ON = PUBLIC or os.environ.get("DFV_ACCOUNTS") == "1"
memory = None                                         # the CURRENT user's private learning memory (set after sign-in)
LEARN_STRENGTH = 0.7
ADMIN_PW = os.environ.get("DFV_ADMIN_PASSWORD", "")   # enables the Review & retrain page
FILE_TYPES = ["wav", "mp3", "m4a", "aac", "ogg", "opus", "flac", "webm",
              "mp4", "mov", "mkv", "avi", "m4v"]
VIDEO_EXT = {"mp4", "mov", "mkv", "avi", "m4v", "webm"}
MAX_SECONDS = 600          # analyse at most the first 10 minutes of a file
BAND = 0.05                # "uncertain" zone = threshold +- BAND

SCAN_PAGE, DASH_PAGE, REVIEW_PAGE = "Scan a voice", "Dashboard", "Review & improve"
LONG = {"FAKE": "FAKE / AI-GENERATED", "REAL": "REAL / HUMAN", "UNCERTAIN": "UNCERTAIN"}
COLOR = ui_theme.TONE
ICON = {"FAKE": "🔴", "REAL": "🟢", "UNCERTAIN": "🟠"}
GROQ_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-20b",
               "openai/gpt-oss-120b", "groq/compound-mini", "groq/compound"]


# ----------------------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Loading models...")
def get_detector(model_dir, stamp=0.0):
    """stamp = mtime of VERSION.json: a promoted / rolled-back model changes it and forces a reload."""
    return Detector(model_dir)


def model_stamp(model_dir):
    f = Path(model_dir) / "VERSION.json"
    return f.stat().st_mtime if f.exists() else 0.0


def verdict(p, thr, band=BAND):
    if p >= thr + band:
        return "FAKE"
    if p <= thr - band:
        return "REAL"
    return "UNCERTAIN"


def load_history():
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_history(items):
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = HISTORY_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(items[-500:], ensure_ascii=False), encoding="utf-8")
    tmp.replace(HISTORY_FILE)


def add_history(entry):
    items = load_history()
    items.append(entry)
    save_history(items)


def prune_feats(folder, keep=40):
    """Scan features are only needed until the user gives feedback: keep the newest few."""
    files = sorted(folder.glob("*.npz"), key=lambda f: f.stat().st_mtime)
    for f in files[:-keep]:
        f.unlink(missing_ok=True)


def queue_for_review(summary, wav, reason="uncertain", claim=None):
    """Customers cannot tell real from fake, so unsure clips go to a TRUSTED reviewer (only if the user agreed)."""
    if not st.session_state.get("share_review") or not wav:
        return
    if reason == "uncertain" and summary.get("verdict") != "UNCERTAIN" and \
            not store.worth_reviewing(summary.get("raw_prob_fake", summary["prob_fake"])):
        return
    try:
        store.add(summary["id"], wav, summary["filename"], summary.get("raw_prob_fake", summary["prob_fake"]),
                  summary.get("per_model"), reason, claim)
    except Exception:
        pass


def get_feats(sid, wav):
    """Features of the 3-second windows of a scan (saved at scan time, or recomputed from the clip)."""
    fp = FEEDBACK_DIR / "feats" / f"{sid}.npz"
    if fp.exists():
        with np.load(fp) as d:
            return d["Xh"], d["Xw"]
    if wav and Path(wav).exists():                         # old scan: recompute (fast, 3 s hop)
        r = det.predict_waveform(load_audio(str(wav)), C.SR, hop_sec=C.CHUNK_SEC, use_memory=False,
                                 max_chunks=30)
        return r["feats"]["h"], r["feats"]["w"]
    return None, None


def assess_feedback(m, truth):
    """Do NOT take the user's word blindly: compare it with the models' evidence and with earlier teaching."""
    s = m["summary"]
    base_p = float(s.get("raw_prob_fake", s["prob_fake"]))          # what the models alone said
    sup = support_for(truth, base_p)
    want_fake = truth == "fake"
    per = s.get("per_model", {})
    probs = s.get("chunk_probs", [])
    Xh, Xw = get_feats(s["id"], m.get("wav"))
    confl = []
    if Xh is not None and len(Xh) and memory is not None:
        confl = memory.conflicts(truth, Xh, Xw, det._scaler("h"), det._scaler("w"))
    weight = weight_for_support(sup)
    return {"truth": truth, "base_p": base_p, "support": sup, "weight": weight, "conflicts": confl,
            "models_total": len(per), "models_agree": sum((v >= 0.5) == want_fake for v in per.values()),
            "win_total": len(probs), "win_agree": sum((v >= 0.5) == want_fake for v in probs),
            "level": "conflict" if confl else ("disputed" if weight is None else "ok")}


def store_feedback(message, truth, weight=1.0, status="accepted", remove_ids=()):
    """truth = 'real' | 'fake'. Updates history, saves the clip and TEACHES the app (self-learning)."""
    s = message["summary"]
    s["feedback"], s["feedback_weight"], s["feedback_status"] = truth, float(weight), status
    items = load_history()
    for it in items:
        if it.get("id") == s["id"]:
            it["feedback"], it["feedback_weight"], it["feedback_status"] = truth, float(weight), status
    save_history(items)
    wav = message.get("wav")
    if status in ("confirmed", "tentative"):               # the user disagreed with the models: a human should check
        queue_for_review(s, wav, "disputed", claim=truth)
    if wav and Path(wav).exists():
        dst = FEEDBACK_DIR / truth
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(wav, dst / f"{s['id']}.wav")
    try:
        for cid in remove_ids:
            memory.remove(cid)
        Xh, Xw = get_feats(s["id"], wav)
        if Xh is not None and len(Xh):
            memory.add(s["id"], truth, Xh, Xw, weight=weight,
                           info={"filename": s.get("filename", ""), "status": status,
                                 "base_p": round(float(s.get("raw_prob_fake", s["prob_fake"])), 3)})
    except Exception as e:                                   # learning must never break the app
        st.session_state["learn_error"] = str(e)


def prepare_wav(src, out):
    """Any audio/video file -> 16 kHz mono wav (first MAX_SECONDS only)."""
    ff = shutil.which("ffmpeg")
    if ff:
        r = subprocess.run([ff, "-y", "-i", str(src), "-vn", "-t", str(MAX_SECONDS),
                            "-ac", "1", "-ar", str(C.SR), str(out)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not Path(out).exists():
            raise RuntimeError("could not read this file (no audio track or unsupported format)")
        return out
    if Path(src).suffix.lower().lstrip(".") in VIDEO_EXT:
        raise RuntimeError("video files need ffmpeg - install it and add it to PATH")
    return src


def run_scan(upload, det, names, thr, hop):
    suffix = Path(upload.name).suffix or ".wav"
    work = Path(tempfile.mkdtemp(prefix="dfv_"))
    src = work / f"input{suffix}"
    src.write_bytes(upload.getvalue())
    wav = prepare_wav(src, work / "audio16k.wav")
    y = load_audio(str(wav))
    if len(y) < C.SR:
        raise ValueError("audio is too short (need at least about 1 second of sound)")
    res = det.predict_waveform(y, C.SR, hop_sec=hop, names=names, threshold=thr, max_chunks=120,
                               memory=memory, learn_strength=LEARN_STRENGTH)
    # a team of agents examines the audio, talks it through and decides (src/agents.py)
    # noisy audio: also analyse a denoised copy and compare (never trust a denoiser blindly)
    res_dn = None
    npol = load_noise_policy(st.session_state.get("model_dir", str(C.MODEL_DIR)))
    if noise_db(y) < NOISY_BELOW_DB:
        try:
            res_dn = det.predict_waveform(denoise(y, backend=npol["backend"]), C.SR, hop_sec=hop, names=names,
                                          threshold=thr, max_chunks=120, use_memory=False)
        except Exception:
            res_dn = None
    dec = run_agents({"y": y, "sr": C.SR, "res": res, "weights": det.weights, "src": str(src),
                      "res_dn": res_dn,
                      "familiarity": familiarity_score(st.session_state.get("model_dir", str(C.MODEL_DIR)), res["feats"]["h"]),
                      "noise_policy": npol["policy"],
                      "calibration": load_calibration(st.session_state.get("model_dir", str(C.MODEL_DIR)))},
                     thr=thr, band=BAND)
    p = float(dec["p_fake"])
    sid = uuid.uuid4().hex[:10]
    fd = FEEDBACK_DIR / "feats"
    fd.mkdir(parents=True, exist_ok=True)
    Xw = res["feats"]["w"]
    np.savez_compressed(fd / f"{sid}.npz", Xh=res["feats"]["h"],
                        Xw=Xw if Xw is not None else np.zeros((0, 0), dtype=np.float32))
    prune_feats(fd)
    lr = res.get("learned") or {}
    summary = {
        "id": sid,
        "ts": datetime.now().isoformat(timespec="seconds"),
        "filename": upload.name,
        "duration_s": round(len(y) / C.SR, 1),
        "prob_fake": round(p, 4),
        "verdict": dec["verdict"],
        "agents": dec,
        "threshold": float(thr),
        "per_model": {k: round(float(v), 4) for k, v in res["per_model"].items()},
        "chunk_probs": [round(float(v), 3) for v in res["chunk_probs"]],
        "chunk_starts": [round(float(v), 2) for v in res["chunk_starts"]],
        "feedback": None,
        "raw_prob_fake": round(float(res.get("raw_prob_fake", p)), 4),
        "learned": {"used": bool(lr.get("used")), "influence": round(float(lr.get("influence", 0.0)), 3),
                    "clips": int(lr.get("clips", 0))},
    }
    step = max(1, len(y) // 4000)
    wave = [float(v) for v in y[::step]]
    return summary, wave, str(wav)


def groq_llm(prompt):
    """Free-text helper for the Judge's follow-up answers. Returns text or None."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return None
    try:
        from groq import Groq
    except ImportError:
        return None
    client = Groq(api_key=key)
    first = st.session_state.get("groq_model")
    for name in ([first] if first else []) + [m for m in GROQ_MODELS if m != first]:
        try:
            r = client.chat.completions.create(model=name, max_tokens=300,
                                               messages=[{"role": "user", "content": prompt}])
            st.session_state["groq_model"] = name
            return r.choices[0].message.content.strip()
        except Exception:
            continue
    return None


def ai_explain(s, lang):
    """Short plain-language explanation from Groq (free). Returns text or None."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return None
    try:
        from groq import Groq
    except ImportError:
        return None
    cp = s["chunk_probs"]
    pm = ", ".join(f"{k}={v:.2f}" for k, v in s["per_model"].items())
    style = ("Reply in simple Tamil-English mix (Tanglish, English letters)."
             if lang.startswith("Tanglish") else "Reply in simple English.")
    prompt = (
        "You explain the output of a deepfake-voice detector to a non-expert.\n"
        f"Verdict: {s['verdict']}; fake probability {s['prob_fake']:.2f} "
        f"(decision threshold {s['threshold']:.2f}); audio length {s['duration_s']} s.\n"
        f"Per-model fake probability (0.5 = each model's own decision point): {pm}.\n"
        f"Per-3-second-window scores: min {min(cp):.2f}, mean {np.mean(cp):.2f}, max {max(cp):.2f}.\n"
        "Write at most 4 short lines: what the verdict means, how confident it is "
        "(say so if the models disagree or the score is close to the threshold), and one honest "
        "caveat (statistical estimate; can be wrong on noisy, phone-recorded or unseen audio). "
        f"Never claim certainty. {style}")
    client = Groq(api_key=key)
    first = st.session_state.get("groq_model")
    order = ([first] if first else []) + [m for m in GROQ_MODELS if m != first]
    err = None
    for name in order:
        try:
            r = client.chat.completions.create(model=name, max_tokens=250,
                                               messages=[{"role": "user", "content": prompt}])
            st.session_state["groq_model"] = name
            return r.choices[0].message.content.strip()
        except Exception as e:      # model retired / rate limit / bad key -> try next
            err = e
    return f"_AI explanation unavailable ({str(err)[:90]})_"


# ----------------------------------------------------------------------------- feedback with a trust check
TXT = {
    "English": {
        "disputed": ("🤔 **Wait, are you sure?** You say this voice is **{said}**, but {k} of {n} models "
                     "say it is probably **{other}** (only {sup:.0f}% chance of {said}) and {wa} of {wt} "
                     "windows agree with them. The models can be wrong, but I do not want to learn a "
                     "mistake. How do you know?"),
        "conflict": ("⚠️ **This contradicts what you taught me before.** `{file}` (almost the same audio) "
                     "was taught as **{old}**. Which one is right?"),
        "sure": "I'm sure, I know the source",
        "unsure": "Not sure, just a feeling",
        "cancel": "Cancel, my mistake",
        "replace": "The new answer is right (replace the old one)",
        "keep": "Keep the old one, cancel this",
        "learned_full": "Thanks! I learned this clip as {truth}. I have now been taught {n} clip{s}. "
                        "Scan the same voice again and I will judge it better.",
        "learned_low": "I learned this clip as {truth}, but with only {w:.0f}% trust ({status}) because the "
                       "models disagreed. Teach me more clips of the same voice to raise it.",
        "tag": "Teach me: what is this voice really? I check every answer before I learn from it.",
        "real": "REAL", "fake": "FAKE",
    },
    "Tanglish": {
        "disputed": ("🤔 **Konjam nillunga, neenga sure-a?** Neenga indha voice **{said}** nu solreenga, aana "
                     "{n} models-la {k} models idhu **{other}** nu solludhu (**{said}** chance {sup:.0f}% dhaan). "
                     "{wt} windows-la {wa} windows adhe solludhu. Models thappa irukkalaam, aana thappaana "
                     "visayatha naan kathukka virumbala. Eppadi theriyum?"),
        "conflict": ("⚠️ **Idhu munnaadi neenga kathu kuduthadhoda mothudhu.** `{file}` (kidaththatta adhe audio) "
                     "**{old}** nu teach pannirukkeenga. Edhu correct?"),
        "sure": "Sure, source theriyum",
        "unsure": "Sure illa, en feeling dhaan",
        "cancel": "Cancel, en thappu",
        "replace": "Pudhu answer dhaan correct (palaya adhai maathu)",
        "keep": "Palaya answer-e irukkattum, idhai cancel pannu",
        "learned_full": "Nandri! Indha clip-a {truth} nu kathukitten. Ippo {n} clip{s} kathuruken. "
                        "Adhe voice-a thirumba scan pannunga, nalla solluven.",
        "learned_low": "Indha clip-a {truth} nu kathukitten, aana {w:.0f}% trust dhaan ({status}), yenna-na models "
                       "ottukkala. Adhe voice-oda innum clips kuduthaa trust jaasthi aagum.",
        "tag": "Enakku sollunga: idhu unmaiyila enna voice? Kathukkarathukku munnaadi ovvoru answer-um check pannuven.",
        "real": "REAL", "fake": "FAKE",
    },
}
STATUS_WORD = {"accepted": "accepted", "confirmed": "confirmed by you", "tentative": "unsure"}


def t(key):
    return TXT.get(lang, TXT["English"])[key]


def render_feedback(m):
    if memory is None:
        if ACCOUNTS_ON:
            st.caption("Sign in to teach me your voices. Your teaching stays private to your account.")
        return
    s = m["summary"]
    fb = s.get("feedback")
    if fb:
        n = memory.n_clips if memory is not None else 0
        w = float(s.get("feedback_weight", 1.0))
        if w >= 0.99:
            st.success(t("learned_full").format(truth=t(fb), n=n, s="s" if n != 1 else ""))
        else:
            st.warning(t("learned_low").format(truth=t(fb), w=w * 100,
                                               status=STATUS_WORD.get(s.get("feedback_status"), "")))
        if st.session_state.get("learn_error"):
            st.caption(f"(learning note: {st.session_state['learn_error']})")
        return

    pend = st.session_state.get("pending_fb")
    if pend and pend["mid"] == s["id"]:
        a = pend["assess"]
        truth = a["truth"]
        other = "real" if truth == "fake" else "fake"
        with st.container(border=True):
            if a["conflicts"]:
                c0 = a["conflicts"][0]
                st.markdown(t("conflict").format(file=c0["file"], old=t(c0["truth"])))
            if a["weight"] is None:
                st.markdown(t("disputed").format(said=t(truth), other=t(other), k=a["models_total"] - a["models_agree"],
                                                 n=a["models_total"], sup=a["support"] * 100,
                                                 wa=a["win_total"] - a["win_agree"], wt=a["win_total"]))
            if a["conflicts"]:
                c1, c2 = st.columns(2)
                if c1.button(t("replace"), key=f"rep_{s['id']}", type="primary"):
                    w = a["weight"] if a["weight"] is not None else W_SURE
                    store_feedback(m, truth, w, "confirmed" if a["weight"] is None else "accepted",
                                   remove_ids=[c["id"] for c in a["conflicts"]])
                    st.session_state.pending_fb = None
                    st.rerun()
                if c2.button(t("keep"), key=f"keep_{s['id']}"):
                    st.session_state.pending_fb = None
                    st.rerun()
            else:
                c1, c2, c3 = st.columns(3)
                if c1.button(t("sure"), key=f"sure_{s['id']}", type="primary"):
                    store_feedback(m, truth, W_SURE, "confirmed")
                    st.session_state.pending_fb = None
                    st.rerun()
                if c2.button(t("unsure"), key=f"uns_{s['id']}"):
                    store_feedback(m, truth, W_UNSURE, "tentative")
                    st.session_state.pending_fb = None
                    st.rerun()
                if c3.button(t("cancel"), key=f"can_{s['id']}"):
                    st.session_state.pending_fb = None
                    st.rerun()
        return

    st.caption(t("tag"))
    b1, b2, _ = st.columns([1, 1, 3])
    for col, truth, label in ((b1, "real", "✅ Actually REAL"), (b2, "fake", "🤖 Actually FAKE")):
        if col.button(label, key=f"fb_{truth}_{s['id']}"):
            a = assess_feedback(m, truth)
            if a["level"] == "ok":
                store_feedback(m, truth, a["weight"], "accepted")
            else:
                st.session_state.pending_fb = {"mid": s["id"], "assess": a}
            st.rerun()


# ----------------------------------------------------------------------------- rendering
def render_result(m):
    s = m["summary"]
    ui_theme.verdict_card(s, LONG[s["verdict"]])
    ui_theme.agent_panel(s)
    ui_theme.model_bars(s["per_model"])
    ui_theme.timeline(s["chunk_starts"], s["chunk_probs"], s["threshold"], C.CHUNK_SEC)

    text = m.get("explanation") or (agent_explain(s["agents"], lang) if s.get("agents") else None)
    if text:
        with st.container(border=True):
            st.markdown("<div class='ai-tag'>⚖️ The Judge's answer</div>", unsafe_allow_html=True)
            st.markdown(text)
    ui_theme.disclaimer("A statistical signal, not proof. It can be wrong on noisy, phone-recorded "
                        "or unseen audio.")

    if m.get("wave"):
        with st.expander("Waveform"):
            st.line_chart(pd.Series(m["wave"], name="amplitude"), height=140)

    render_feedback(m)


def open_history(item):
    st.session_state.messages = [
        {"role": "user", "text": f"📎 **{item['filename']}**  _(from history, {item['ts']})_"},
        {"role": "assistant", "summary": dict(item), "wave": None, "wav": None,
         "explanation": None}]
    st.session_state.page = SCAN_PAGE


def new_scan():
    st.session_state.messages = []
    st.session_state.page = SCAN_PAGE


def review_page(det):
    st.title("Review & improve")
    st.caption("Customers cannot tell real from fake, so their answers are never used for training. Unsure clips "
               "wait here for a trusted reviewer. Only reviewed labels train the model, behind a safety gate.")
    stt = store.stats()
    vfile = Path(st.session_state.get("model_dir", str(C.MODEL_DIR))) / "VERSION.json"
    ver = json.loads(vfile.read_text())["version"] if vfile.exists() else 0
    c = st.columns(4)
    c[0].metric("Waiting for review", stt["pending"])
    c[1].metric("Verified real", stt["verified_real"])
    c[2].metric("Verified fake", stt["verified_fake"])
    c[3].metric("Model version", f"v{ver}")

    st.subheader("Retrain")
    with st.expander("Run retraining now (or schedule it weekly)"):
        data_dir = st.text_input("Base dataset folder (the one used for training)", os.environ.get("DFV_DATA", ""))
        w2v = st.checkbox("Also retrain the wav2vec head (slow the first time)", value=False)
        min_new = st.number_input("Needs at least this many NEW verified clips", 1, 500, 20)
        force = st.checkbox("Run even without enough new clips", value=False)
        r1, r2 = st.columns(2)
        if r1.button("Run retrain now", type="primary"):
            cmd = [sys.executable, "-m", "src.auto_retrain", "--root", str(ROOT),
                   "--models", st.session_state.get("model_dir", str(C.MODEL_DIR)), "--min-new", str(int(min_new))]
            cmd += ["--data", data_dir] if data_dir else []
            cmd += ["--w2v"] if w2v else []
            cmd += ["--force"] if force else []
            with st.spinner("Training a challenger and testing it against the current model ..."):
                r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            out = r.stdout.strip()
            try:
                res = json.loads(out[out.index("{"):])
                (st.success if res["decision"] == "promoted" else st.info)(
                    f"**{res['decision'].upper()}**: " + " · ".join(res.get("reasons", [])))
            except Exception:
                st.error((r.stderr or out)[-800:])
        if r2.button("Roll back to the previous version"):
            r = subprocess.run([sys.executable, "-m", "src.auto_retrain", "--root", str(ROOT), "--models",
                                st.session_state.get("model_dir", str(C.MODEL_DIR)), "--rollback"],
                               cwd=ROOT, capture_output=True, text=True)
            st.info(r.stdout.strip() or r.stderr[-400:])
        st.caption("Schedule it (Windows Task Scheduler, weekly): "
                   "`venv\\Scripts\\python -m src.auto_retrain --data <dataset folder>`")
    from src.auto_retrain import Versions
    hist = Versions(st.session_state.get("model_dir", str(C.MODEL_DIR)), ROOT).history(4)
    for h in hist:
        st.caption(f"{h['ts']} · **{h['decision']}** · " + " · ".join(h.get("reasons", [])))

    st.subheader("Make the judge accurate for my audio")
    mdir = st.session_state.get("model_dir", str(C.MODEL_DIR))
    cal = load_calibration(mdir)
    n_eval = {k: len(list((ROOT / "eval" / k).glob("*"))) if (ROOT / "eval" / k).exists() else 0 for k in ("real", "fake")}
    st.caption("The models were trained on one dataset, so on your kind of audio (WhatsApp, phone, interview mp3) they "
               "can lean the wrong way. Give the judge clips you KNOW are real or fake and it learns who to trust. "
               f"Put them in `{ROOT / 'eval' / 'real'}` and `{ROOT / 'eval' / 'fake'}` (15+ of each), or label them above. "
               f"Found now: {n_eval['real']} real, {n_eval['fake']} fake, {stt['verified']} reviewed.")
    if cal:
        st.success(f"Learned judge active: trained on {cal['n']} clips ({cal['ts']}), cross-validated accuracy "
                   f"{cal['cv']['stacker']['accuracy']:.0%} (models alone {cal['cv']['models']:.0%}).")
    ds = st.text_input("Your dataset folder (it has real/ and fake/ inside). No new clips needed:",
                       os.environ.get("DFV_DATA", ""), key="calib_ds",
                       help="The app makes WhatsApp / MP3 / phone / noisy copies of clips the models never trained on "
                            "and learns from them.")
    npc = st.number_input("Degraded clips per class", 20, 500, 100, key="calib_n")
    k1, k2, k3 = st.columns(3)

    def _run_calib(extra):
        with st.spinner("Analysing the clips (each one is judged by a judge that never saw it). "
                        "With 100+ clips and wav2vec this can take 10-20 minutes the first time ..."):
            r = subprocess.run([sys.executable, "-m", "src.calibrate_judge", "--root", str(ROOT), "--models", mdir] + extra,
                               cwd=ROOT, capture_output=True, text=True)
        out = r.stdout.strip()
        try:
            res = json.loads(out[out.index("{"):])
            (st.success if res["decision"] == "saved" else st.warning)(" ".join(res.get("reasons", [])))
            if "accuracy" in res:
                st.dataframe(pd.DataFrame({"accuracy": res["accuracy"], "AUC": res["auc"]}).T, use_container_width=True)
            if res.get("reality_check"):
                st.caption(f"Check on your own clips: {res['reality_check']}")
            if res.get("still_wrong_after_learning"):
                st.caption("Clips still wrong after learning (cross-validated):")
                st.dataframe(pd.DataFrame(res["still_wrong_after_learning"]), hide_index=True, use_container_width=True)
        except Exception:
            st.error((r.stderr or out)[-800:])

    if k1.button("Calibrate using my dataset", type="primary", disabled=not ds):
        _run_calib(["--from-data", ds, "--n", str(int(npc))])
    if k2.button("Calibrate using my labeled clips"):
        _run_calib([])
    if cal and k3.button("Go back to the built-in judge"):
        (Path(mdir) / "judge_calibration.json").unlink(missing_ok=True)
        st.rerun()

    st.subheader("Clips waiting for you")
    items = store.pending()
    if not items:
        st.info("Nothing to review. Uncertain clips appear here when users agree to share them.")
    for it in items[:10]:
        with st.container(border=True):
            claim = f" · user claims **{it['claim'].upper()}**" if it.get("claim") else ""
            st.markdown(f"**{it['file']}** · models say {it['p_fake'] * 100:.0f}% fake · "
                        f"{'⚠️ disputed' if it['reason'] == 'disputed' else 'uncertain'}{claim}")
            clip = store.clips / f"{it['id']}.wav"
            if clip.exists():
                st.audio(str(clip))
            b = st.columns(4)
            if b[0].button("✅ Real", key=f"vr_{it['id']}"):
                store.label(it["id"], "real"); st.rerun()
            if b[1].button("🤖 Fake", key=f"vf_{it['id']}"):
                store.label(it["id"], "fake"); st.rerun()
            if b[2].button("Can't tell", key=f"vs_{it['id']}"):
                store.skip(it["id"]); st.rerun()
            if b[3].button("Discard", key=f"vd_{it['id']}"):
                store.discard(it["id"]); st.rerun()


def dashboard(det):
    st.title("Dashboard")
    hist = load_history()
    df = pd.DataFrame(hist)
    n = len(df)
    c = st.columns(5)
    c[0].metric("Total scans", n)
    for col, lab in zip(c[1:4], ["FAKE", "REAL", "UNCERTAIN"]):
        col.metric(f"{ICON[lab]} {lab}", int((df["verdict"] == lab).sum()) if n else 0)
    c[4].metric("Avg fake prob.", f"{df['prob_fake'].mean() * 100:.0f}%" if n else "-")

    st.subheader("Model performance (validation split)")
    rows = []
    for name, m in det.meta.get("val_metrics", {}).items():
        rows.append({"model": name, "samples": m.get("n"),
                     "accuracy": f"{m.get('accuracy', 0) * 100:.1f}%",
                     "AUC": round(m.get("auc", 0), 3),
                     "EER": f"{m.get('eer', 0) * 100:.1f}%",
                     "precision": f"{m.get('precision', 0) * 100:.1f}%",
                     "recall": f"{m.get('recall', 0) * 100:.1f}%"})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("No ensemble.json found in the model folder.")
    st.caption("Same-dataset validation numbers are optimistic - real-world accuracy on new "
               "voices, phone audio and unseen AI tools is lower.")

    if n:
        st.subheader("Scans per day (last 30 days)")
        days = pd.to_datetime(df["ts"]).dt.normalize()
        daily = days.value_counts().sort_index()
        full = pd.date_range(end=pd.Timestamp.now().normalize(), periods=30)
        st.bar_chart(daily.reindex(full, fill_value=0), color=ui_theme.ACCENT)

        st.subheader("Your feedback")
        fbd = df[df["feedback"].notna()] if "feedback" in df else df.iloc[0:0]
        agree = int((fbd["verdict"].str.lower() == fbd["feedback"]).sum()) if len(fbd) else 0
        f1, f2, f3 = st.columns(3)
        f1.metric("Feedback given", len(fbd))
        f2.metric("Model was right", agree)
        f3.metric("Wrong / uncertain", len(fbd) - agree)
        if memory is not None:
            _r, _f = memory.counts()
            st.caption(f"Self-learning memory: {_r} real + {_f} fake clips ({memory.n_windows} windows). "
                       "It is used automatically on every scan.")
        rows = memory.clips() if memory is not None else []
        if rows:
            st.subheader("What I have learned")
            st.caption("Trust is how much a teaching can change results. Low trust = the models disagreed "
                       "and you were not sure. Remove anything you now think was a mistake.")
            tbl = pd.DataFrame([{"file": r["file"], "you said": r["you_said"].upper(),
                                 "models said (fake)": "-" if r["models_said"] is None else f"{r['models_said'] * 100:.0f}%",
                                 "trust": f"{r['trust'] * 100:.0f}%", "status": STATUS_WORD.get(r["status"], r["status"]),
                                 "when": r["when"]} for r in rows])
            st.dataframe(tbl, hide_index=True, use_container_width=True)
            pick = st.selectbox("Remove one taught clip", [r["id"] for r in rows],
                                format_func=lambda i: next(f"{r['file']} ({r['you_said']})" for r in rows if r["id"] == i))
            if st.button("Remove selected"):
                memory.remove(pick)
                st.rerun()
        st.caption(f"Corrected clips are saved in {FEEDBACK_DIR} - copy them into data/real or "
                   "data/fake and retrain.")

        st.subheader("Recent scans")
        show = df[["ts", "filename", "duration_s", "verdict", "prob_fake"]].tail(20).iloc[::-1]
        st.dataframe(show, hide_index=True)
        flat = df.drop(columns=[c for c in ("chunk_probs", "chunk_starts", "per_model")
                                if c in df])
        st.download_button("Download history (CSV)", flat.to_csv(index=False),
                           "scan_history.csv", "text/csv")
    else:
        st.info("No scans yet. Go to the Scan page and attach a voice clip.")


# ----------------------------------------------------------------------------- accounts (private data per user)
def login_screen(accounts):
    ui_theme.hero()
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        tab_in, tab_up = st.tabs(["Sign in", "Create account"])
        with tab_in:
            with st.form("signin_form", border=False):
                u = st.text_input("Username", key="li_user")
                pw = st.text_input("Password", type="password", key="li_pw")
                go = st.form_submit_button("Sign in", type="primary")
            if go:
                ok, r = accounts.login(u, pw)
                if ok:
                    st.session_state.user = {"uid": r, "name": accounts.name_of(r)}
                    st.rerun()
                st.error(r)
        with tab_up:
            with st.form("signup_form", border=False):
                u2 = st.text_input("Choose a username", key="su_user")
                p2 = st.text_input("Choose a password (8+ characters)", type="password", key="su_pw")
                go2 = st.form_submit_button("Create account", type="primary")
            if go2:
                ok, r = accounts.create(u2, p2)
                if ok:
                    st.session_state.user = {"uid": r, "name": u2.strip()}
                    st.rerun()
                st.error(r)
        st.markdown("<div style='text-align:center;color:#6B6A64;margin:.6rem 0 .2rem'>or</div>", unsafe_allow_html=True)
        if st.button("Continue as guest (nothing is saved)", key="guest_btn"):
            st.session_state.user = {"uid": None, "name": "Guest"}
            st.rerun()
        st.caption("An account keeps your scan history and lets the app learn your voices. "
                   "Your data is private to you and you can delete it any time.")


if ACCOUNTS_ON:
    accounts = Accounts(ROOT / "users")
    user = st.session_state.get("user")
    if user is None:
        login_screen(accounts)
        st.stop()
    if user["uid"]:                                         # signed in: private folder + private memory
        _base = accounts.user_dir(user["uid"])
        HISTORY_FILE = _base / "history" / "scan_history.json"
        FEEDBACK_DIR = _base / "feedback"
        if st.session_state.get("_mem_uid") != user["uid"]:
            st.session_state["_mem"] = FeedbackMemory(FEEDBACK_DIR / "memory.npz")
            st.session_state["_mem_uid"] = user["uid"]
        memory = st.session_state["_mem"]
    else:                                                   # guest: temporary folder, no learning
        _g = st.session_state.setdefault("_guest_dir", tempfile.mkdtemp(prefix="dfv_guest_"))
        HISTORY_FILE = Path(_g) / "history" / "scan_history.json"
        FEEDBACK_DIR = Path(_g) / "feedback"
        memory = None
else:                                                       # personal / local use: one implicit user
    user = {"uid": "local", "name": "You"}
    if st.session_state.get("_mem_uid") != "local":
        st.session_state["_mem"] = FeedbackMemory(FEEDBACK_DIR / "memory.npz")
        st.session_state["_mem_uid"] = "local"
    memory = st.session_state["_mem"]

# ----------------------------------------------------------------------------- state
st.session_state.setdefault("messages", [])
st.session_state.setdefault("page", SCAN_PAGE)

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    ui_theme.brand()
    if ACCOUNTS_ON:
        st.caption(f"Signed in as **{user['name']}**" if user["uid"] else "Guest session (nothing is saved)")
    st.button("＋  New scan", on_click=new_scan, type="primary")
    ui_theme.side_heading("Menu")
    _pages = [SCAN_PAGE, DASH_PAGE] + ([REVIEW_PAGE] if st.session_state.get("is_admin") else [])
    if st.session_state.page not in _pages:
        st.session_state.page = SCAN_PAGE
    st.radio("Page", _pages, key="page", label_visibility="collapsed")

    ui_theme.side_heading("Recents")
    hist = load_history()
    if not hist:
        st.caption("Your scans will appear here.")
    for it in reversed(hist[-8:]):
        st.button(f"{ICON.get(it['verdict'], '⚪')} {it['filename'][:24]} · "
                  f"{it['prob_fake'] * 100:.0f}%", key=f"rc_{it['id']}",
                  on_click=open_history, args=(it,))

    if ACCOUNTS_ON:
        with st.expander("Account"):
            if st.button("Sign out" if user["uid"] else "Sign in / create account", key="signout"):
                for k in ("user", "messages", "_mem", "_mem_uid", "is_admin", "pending_fb"):
                    st.session_state.pop(k, None)
                st.rerun()
            if user["uid"]:
                st.caption("Delete removes your account, history and everything the app learned from you.")
                sure = st.checkbox("I understand, delete everything", key="del_sure")
                if st.button("Delete my account and data", disabled=not sure, key="del_btn"):
                    accounts.delete(user["uid"])
                    for k in list(st.session_state.keys()):
                        del st.session_state[k]
                    st.rerun()

    with st.expander("Admin"):
        if not ADMIN_PW:
            st.caption("Set the DFV_ADMIN_PASSWORD environment variable to enable the Review & improve page.")
        elif not st.session_state.get("is_admin"):
            _pw = st.text_input("Admin password", type="password", key="admin_pw")
            if _pw and hmac.compare_digest(_pw, ADMIN_PW):
                st.session_state.is_admin = True
                st.rerun()
            elif _pw:
                st.error("Wrong password")
        else:
            st.success("Admin mode")
            if st.button("Log out"):
                st.session_state.is_admin = False
                st.rerun()

    with st.expander("Settings"):
        model_dir = st.text_input("Model folder", str(C.MODEL_DIR), key="model_dir")
        try:
            det = get_detector(model_dir, model_stamp(model_dir))
        except Exception as e:
            det = None
            st.error(str(e))
        if det is not None:
            names = st.multiselect("Models to use", det.available, default=det.available)
            st.toggle("Share unsure clips for expert review", value=False, key="share_review",
                      help="If a result is uncertain, the audio may be stored and listened to by a reviewer "
                           "to improve accuracy. Off = nothing is stored.")
            if memory is None:
                LEARN_STRENGTH = 0.0
                if ACCOUNTS_ON:
                    st.caption("Sign in to let the app learn your voices (private to your account).")
            else:
                learn_on = st.toggle("Learn from my feedback", value=True)
                strength = st.slider("Learning strength", 0.0, 1.0, 0.7, 0.1,
                                     help="How much the app trusts what you taught it. Lower this if it starts "
                                          "changing results for voices you never corrected.")
                LEARN_STRENGTH = strength if learn_on else 0.0
                _r, _f = memory.counts()
                st.caption(f"Taught so far: {_r} real + {_f} fake clips")
                if st.button("Forget everything I taught"):
                    memory.reset()
                    st.rerun()
        thr = st.slider("Decision threshold (P(fake))", 0.05, 0.95, 0.50, 0.05)
        hop = st.slider("Timeline hop (seconds)", 0.5, 3.0, float(C.HOP_SEC), 0.5)
        use_ai = st.toggle("AI explanation (Groq)", value=bool(os.environ.get("GROQ_API_KEY")))
        if use_ai and not os.environ.get("GROQ_API_KEY"):
            st.caption("Set GROQ_API_KEY first (free key: console.groq.com).")
        lang = st.selectbox("Explanation language", ["English", "Tanglish"])
    ui_theme.html_block("<div class='side-note' style='margin-top:1rem'>Results are a signal, not proof.</div>")

if det is None:
    st.error("No trained models found. Check the model folder in the sidebar Settings.")
    st.stop()

# ----------------------------------------------------------------------------- pages
if st.session_state.page == DASH_PAGE:
    dashboard(det)
    st.stop()
if st.session_state.page == REVIEW_PAGE and st.session_state.get("is_admin"):
    review_page(det)
    st.stop()

msgs = st.session_state.messages
if not msgs:
    ui_theme.hero()

for m in msgs:
    with st.chat_message(m["role"]):
        if m.get("summary"):
            render_result(m)
        else:
            st.markdown(m["text"])

prompt = st.chat_input("Attach an audio file, or ask about the last result",
                       accept_file="multiple", file_type=FILE_TYPES)
if prompt:
    if isinstance(prompt, str):
        text, files = prompt, []
    else:
        text, files = prompt.get("text", ""), prompt.get("files", [])
    if not files:
        msgs.append({"role": "user", "text": text})
        last = next((x["summary"] for x in reversed(msgs) if x.get("summary", {}).get("agents")), None)
        if last and text.strip():
            with st.spinner("The agents are discussing your question ..."):
                ans = answer_question(text, last["agents"], lang, llm=groq_llm if use_ai else None)
            msgs.append({"role": "assistant", "text": ans})
        else:
            msgs.append({"role": "assistant", "text": "Please attach an audio or video file "
                         "(wav, mp3, m4a, opus, mp4 ...) and I will check the voice. After a result you can also "
                         "ask me why, which agents disagreed, or what to do next."})
    for f in files:
        msgs.append({"role": "user", "text": f"📎 **{f.name}**" + (f"\n\n{text}" if text else "")})
        try:
            with st.spinner(f"Analysing {f.name} ..."):
                summary, wave, wav = run_scan(f, det, names, thr, hop)
                expl = ai_explain(summary, lang) if use_ai else None
            add_history(summary)
            queue_for_review(summary, wav, "uncertain")
            msgs.append({"role": "assistant", "summary": summary, "wave": wave,
                         "wav": wav, "explanation": expl})
        except Exception as e:
            msgs.append({"role": "assistant", "text": f"⚠️ Could not analyse **{f.name}**: {e}"})
    st.rerun()
