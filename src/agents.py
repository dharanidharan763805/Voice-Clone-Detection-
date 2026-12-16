"""A small team of agents that look at one audio, talk to each other, and give ONE best answer.

    Spectral Agent    (rf, knn)            hand-crafted audio features
    Neural Agent      (wav2vec, cnn)       deep embeddings / spectrogram network
    Timeline Agent                         is the whole clip consistent, or is one part different?
    Quality Agent                          is this audio hard to judge (phone / WhatsApp / noisy / short)?
    Memory Agent                           did the user teach us something about a very similar voice?
    Provenance Agent                       does the file's metadata name a speech generator?
    Judge                                  weighs everything, resolves disagreements, decides, explains

Round 1  every agent states its opinion (probability of fake, confidence, evidence).
Round 2  cross-examination: the Quality Agent warns who is unreliable under these conditions; agents that
         disagree challenge each other; the Timeline Agent reports partial edits.
Round 3  the Judge weighs opinions (reliability x confidence x conditions), applies the user's memory,
         and decides: FAKE / REAL / UNCERTAIN, plus what to do next.

Everything is deterministic and works offline. An LLM (Groq) can optionally *write* the final explanation
and answer follow-up questions, but it never changes the numbers.
"""
import json
import re
import subprocess

import numpy as np

AGENTS = {
    "spectral": ("Spectral Agent", "🔬", "#7A5C2E"),
    "neural": ("Neural Agent", "🧠", "#5B4B9A"),
    "timeline": ("Timeline Agent", "⏱", "#2F6F8F"),
    "quality": ("Quality Agent", "🎚", "#8A6D1F"),
    "denoise": ("Denoise Agent", "🧹", "#3F7F7A"),
    "familiarity": ("Familiarity Agent", "🧭", "#7C5A9E"),
    "memory": ("Memory Agent", "📚", "#B4552F"),
    "provenance": ("Provenance Agent", "🧾", "#4F6B4A"),
    "judge": ("Judge", "⚖️", "#1F1E1D"),
}
SPREAD_DISAGREE = 0.30       # opinions this far apart count as a disagreement
DOMINANCE = 1.35             # one side must be this much more trusted to "win" a disagreement
LOSER_DISCOUNT = 0.35        # an agent that accepts it lost the argument keeps only this share of its weight
GENERATORS = [r"elevenlabs", r"eleven labs", r"\btts\b", r"text[- ]to[- ]speech", r"wavenet", r"\bpolly\b", r"coqui",
              r"xtts", r"\bbark\b", r"tortoise", r"resemble", r"descript", r"murf", r"play\.?ht", r"speechify",
              r"fakeyou", r"\brvc\b", r"so-?vits", r"\bvits\b", r"voice[- ]?(clone|cloning|changer)", r"synthesi[sz]",
              r"ai[- ]generated", r"openai"]


def _pct(x):
    return f"{100 * x:.0f}%"


# ----------------------------------------------------------------------------- learned judge (see src/calibrate_judge.py)
FEATURES = ["spectral", "neural", "risk", "spectral*risk", "neural*risk"]


def _logit(p):
    p = min(max(float(p), 0.02), 0.98)
    return float(np.log(p / (1 - p)))


def judge_features(reports, risk):
    """The numbers the learned judge looks at: each agent's opinion (as a logit) and how hard the audio is.
    Returns (x, has_spectral, has_neural). Missing agent -> 0 for that opinion."""
    by = {r["agent"]: r for r in reports}
    hs = "spectral" in by and by["spectral"]["p"] is not None
    hn = "neural" in by and by["neural"]["p"] is not None
    ls = _logit(by["spectral"]["p"]) if hs else 0.0
    ln = _logit(by["neural"]["p"]) if hn else 0.0
    return [ls, ln, float(risk), ls * risk, ln * risk], hs, hn


def load_calibration(model_dir):
    """models/judge_calibration.json written by src/calibrate_judge.py (None if absent)."""
    from pathlib import Path
    f = Path(model_dir) / "judge_calibration.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    except Exception:
        return None


# ----------------------------------------------------------------------------- measuring the audio
def audio_quality(y, sr=16000):
    """Simple, explainable measurements of how hard this audio is to judge."""
    import librosa
    y = np.asarray(y, dtype=np.float32)
    dur = len(y) / sr
    hop = int(0.01 * sr)
    rms = librosa.feature.rms(y=y, frame_length=int(0.025 * sr), hop_length=hop)[0] + 1e-9
    db = 20 * np.log10(rms)
    snr = float(np.clip(np.percentile(db, 90) - np.percentile(db, 10), 0, 60))
    silence = float(np.mean(db < np.percentile(db, 90) - 30))
    roll = float(np.median(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.95)[0]))
    risk, flags = 0.0, []
    if dur < 2.5:
        risk += 0.4; flags.append(f"very short ({dur:.1f} s)")
    elif dur < 5:
        risk += 0.2; flags.append(f"short ({dur:.1f} s)")
    if roll < 3500:
        risk += 0.35; flags.append(f"narrow bandwidth (~{roll / 1000:.1f} kHz): phone / WhatsApp-like")
    elif roll < 5000:
        risk += 0.2; flags.append(f"limited bandwidth (~{roll / 1000:.1f} kHz): compressed audio")
    if snr < 15:
        risk += 0.3; flags.append(f"noisy (dynamic range {snr:.0f} dB)")
    elif snr < 25:
        risk += 0.15; flags.append(f"some background noise ({snr:.0f} dB)")
    if silence > 0.6:
        risk += 0.15; flags.append(f"mostly silence ({_pct(silence)})")
    return {"duration_s": round(dur, 1), "snr_db": round(snr, 1), "bandwidth_hz": int(roll),
            "silence_ratio": round(silence, 2), "risk": round(float(min(risk, 1.0)), 2), "flags": flags}


def probe(path):
    """Container facts + tags via ffprobe (optional: returns {} if ffprobe is missing)."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
                           capture_output=True, text=True, timeout=15)
        return json.loads(r.stdout) if r.returncode == 0 else {}
    except Exception:
        return {}


def _tags(info):
    out = []
    for blob in [info.get("format", {})] + list(info.get("streams", [])):
        out += [str(v) for v in (blob.get("tags") or {}).values()]
    return out


# ----------------------------------------------------------------------------- agents (round 1)
def _report(agent, p=None, conf=0.0, rel=0.7, votes=True, evidence=None, flags=None):
    return {"agent": agent, "p": None if p is None else round(float(p), 3), "conf": round(float(conf), 2),
            "rel": round(float(rel), 2), "votes": bool(votes and p is not None),
            "evidence": evidence or [], "flags": flags or []}


def _model_group(case, names, label):
    pm = case["res"].get("per_model_chunks") or {}
    use = [n for n in names if n in pm]
    if not use:
        return None
    means = {n: float(np.mean(pm[n])) for n in use}
    p = float(np.mean(list(means.values())))
    spread = max(means.values()) - min(means.values()) if len(use) > 1 else 0.0
    margin = min(1.0, abs(p - 0.5) * 2)
    conf = 0.5 * margin + 0.5 * (1 - min(1.0, spread / 0.5))
    w = case.get("weights") or {}
    rel = float(np.mean([w.get(n, 0.7) for n in use]))
    ev = [f"{n}: {_pct(means[n])} fake ({int(np.sum(np.asarray(pm[n]) >= 0.5))}/{len(pm[n])} windows above 50%)"
          for n in use]
    return _report(label, p, conf, rel, evidence=ev)


def timeline_report(case):
    pm = case["res"].get("per_model_chunks") or {}
    if not pm:
        return None
    arr = np.mean([np.asarray(v, dtype=float) for v in pm.values()], axis=0)
    starts = list(case["res"].get("chunk_starts") or range(len(arr)))
    n = len(arr)
    hi, lo = arr >= 0.65, arr <= 0.35
    flags, ev = [], [f"{n} windows: mean {_pct(arr.mean())}, spread (std) {arr.std():.2f}, "
                     f"{int(hi.sum())} look fake, {int(lo.sum())} look real"]
    mixed = n >= 4 and hi.mean() >= 0.2 and lo.mean() >= 0.2
    ranges = []
    if mixed:
        i = 0
        while i < n:
            if hi[i]:
                j = i
                while j + 1 < n and hi[j + 1]:
                    j += 1
                ranges.append((float(starts[i]), float(starts[j]) + 3.0))
                i = j + 1
            else:
                i += 1
        flags.append("mixed: some parts look fake while others look real (possible edit or partial fake)")
    if n < 3:
        flags.append("too few windows to judge consistency")
    r = _report("timeline", float(arr.mean()), 0.3, 0.3, votes=False, evidence=ev, flags=flags)
    r["ranges"] = [(round(a, 1), round(b, 1)) for a, b in ranges]
    r["mixed"] = bool(mixed)
    return r


def quality_report(case):
    q = audio_quality(case["y"], case.get("sr", 16000))
    info = case.get("probe") or {}
    st = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), {})
    extra = []
    br = int(st.get("bit_rate") or info.get("format", {}).get("bit_rate") or 0)
    if st.get("codec_name") in ("opus", "aac", "mp3", "amr_nb", "amr_wb") and 0 < br < 64000:
        extra.append(f"low bitrate {st['codec_name']} (~{br // 1000} kbps): heavily compressed")
        q["risk"] = round(min(1.0, q["risk"] + 0.15), 2)
    r = _report("quality", None, 0.0, 1.0, votes=False, evidence=[
        f"length {q['duration_s']} s, dynamic range {q['snr_db']} dB, bandwidth ~{q['bandwidth_hz'] / 1000:.1f} kHz"],
        flags=q["flags"] + extra)
    r["metrics"] = q
    r["risk"] = q["risk"]
    return r


def denoise_report(case):
    """Second opinion on the SAME audio after background noise is removed."""
    dn = case.get("res_dn")
    if dn is None:
        return None
    po, pd = float(case["res"].get("raw_prob_fake", 0.5)), float(dn.get("raw_prob_fake", 0.5))
    pol = case.get("noise_policy", "original")
    sensitive = abs(po - pd) >= 0.30
    ev = [f"original {_pct(po)} fake, after removing noise {_pct(pd)} fake (policy: use {pol})"]
    r = _report("denoise", None, 0.0, 1.0, votes=False, evidence=ev,
                flags=["the answer changes a lot when noise is removed: noise is affecting this result"] if sensitive else [])
    r["sensitive"], r["p_orig"], r["p_denoised"] = bool(sensitive), po, pd
    return r


def familiarity_report(case):
    """How unlike the training audio is this voice/recording? (measured by src/familiarity.py)"""
    f = case.get("familiarity")
    if not f:
        return None
    unfamiliar = f["ratio"] > 1.0
    ev = [f"this voice/recording is {f['ratio']:.1f}x as unfamiliar as a typical new recording "
          f"({'above' if unfamiliar else 'within'} the usual range)"]
    fl = (["unfamiliar voice: on voices like this the models often call REAL voices fake"] if unfamiliar else [])
    r = _report("familiarity", None, 0.0, 1.0, votes=False, evidence=ev, flags=fl)
    r["unfamiliar"], r["ratio"], r["guard_p_max"] = bool(unfamiliar), float(f["ratio"]), float(f.get("guard_p_max", 0.9))
    return r


def memory_report(case):
    lr = case["res"].get("learned") or {}
    if not lr.get("used"):
        return None
    pm = lr.get("p_mem")
    r = _report("memory", pm, 0.0, 1.0, votes=False, evidence=[
        f"a very similar voice you taught me was {'FAKE' if (pm or 0) >= 0.5 else 'REAL'}; "
        f"influence {_pct(lr.get('influence', 0))} (from {lr.get('clips', 0)} taught clips)"])
    r["influence"] = float(lr.get("influence", 0.0))
    return r


def provenance_report(case):
    info = case.get("probe") or {}
    tags = _tags(info)
    if not tags:
        return None
    hit = sorted({m.group(0) for t in tags for pat in GENERATORS for m in [re.search(pat, t, re.I)] if m})
    if hit:
        return _report("provenance", 0.95, 0.85, 0.9, votes=True,
                       evidence=[f"file metadata mentions: {', '.join(hit)}"],
                       flags=["metadata names a speech generator (strong hint, though tags can be edited)"])
    return _report("provenance", None, 0, 0, votes=False,
                   evidence=["metadata has no speech-generator tags (this proves nothing: tags are easy to remove)"])


# ----------------------------------------------------------------------------- the discussion (rounds 1-3)
def run_agents(case, thr=0.5, band=0.05):
    """case: {'y', 'sr', 'res' (Detector.predict_waveform output), 'weights', 'src'} -> decision dict."""
    case = dict(case)
    case["probe"] = probe(case["src"]) if case.get("src") else {}
    dn, pol = case.get("res_dn"), case.get("noise_policy", "original")
    if dn is not None and pol in ("denoised", "average"):          # measured on your data: this is the better view
        res = case["res"]
        po, pd = res.get("per_model_chunks") or {}, dn.get("per_model_chunks") or {}
        m = min([len(v) for v in list(po.values()) + list(pd.values())] or [0])
        if m:
            merged = {k: (np.asarray(pd[k][:m]) if pol == "denoised" else
                          (np.asarray(po[k][:m]) + np.asarray(pd[k][:m])) / 2) for k in po if k in pd}
            case["res"] = {**res, "per_model_chunks": merged, "chunk_starts": list(res.get("chunk_starts", []))[:m]}
    reps = [r for r in (_model_group(case, ("rf", "knn"), "spectral"), _model_group(case, ("w2v_lr", "cnn"), "neural"),
                        provenance_report(case), timeline_report(case), quality_report(case), denoise_report(case),
                        familiarity_report(case), memory_report(case)) if r]
    by = {r["agent"]: r for r in reps}
    msgs = []

    def say(a, to, text):
        msgs.append({"from": a, "to": to, "text": text})

    # ---- round 1: opinions
    for r in reps:
        if r["agent"] in ("quality", "memory"):
            continue
        if r["agent"] == "familiarity":
            say("familiarity", "all", r["evidence"][0] + (". Careful: " + r["flags"][0] if r["flags"] else "") + ".")
            continue
        if r["agent"] == "denoise":
            say("denoise", "all", r["evidence"][0] + (". Careful: " + r["flags"][0] if r["flags"] else "") + ".")
            continue
        if r["p"] is not None and r["votes"]:
            say(r["agent"], "all", f"I hear {_pct(r['p'])} fake (confidence {_pct(r['conf'])}). " + "; ".join(r["evidence"]) + ".")
        elif r["agent"] == "timeline":
            say("timeline", "all", r["evidence"][0] + ("." if not r["flags"] else f". Heads-up: {r['flags'][0]}."))
            if r.get("ranges"):
                say("timeline", "all", "The fake-looking parts are around " +
                    ", ".join(f"{a:.0f}-{b:.0f} s" for a, b in r["ranges"]) + ".")
        else:
            say(r["agent"], "all", r["evidence"][0] + ".")

    # ---- round 2: conditions + cross-examination
    q = by["quality"]
    risk = q["risk"]
    adjust = {"spectral": 1 - 0.5 * risk, "neural": 1 - 0.2 * risk, "provenance": 1.0}
    if q["flags"]:
        say("quality", "all", "Conditions: " + "; ".join(q["flags"]) + f". Difficulty {_pct(risk)}.")
        if risk >= 0.3 and "spectral" in by:
            say("quality", "spectral", f"Hand-crafted features are fragile on audio like this, so I cut your weight by "
                f"{_pct(1 - adjust['spectral'])}." + (" Neural Agent, yours drops only slightly." if "neural" in by else ""))
    else:
        say("quality", "all", "Audio quality looks fine (clear, wide bandwidth, long enough). No reason to distrust anyone.")

    voters = [r for r in reps if r["votes"]]
    for r in voters:
        r["w"] = round(r["rel"] * (0.25 + r["conf"]) * adjust.get(r["agent"], 1.0), 4)
    unresolved = False
    if len(voters) >= 2:
        ps = [r["p"] for r in voters]
        if max(ps) - min(ps) >= SPREAD_DISAGREE:
            a, b = sorted(voters, key=lambda r: -r["w"])[:2]
            ratio = a["w"] / max(b["w"], 1e-9)
            na, nb = AGENTS[a["agent"]][0], AGENTS[b["agent"]][0]
            say(a["agent"], b["agent"], f"We disagree: I say {_pct(a['p'])}, you say {_pct(b['p'])}. "
                f"Under these conditions I am the more reliable one (trust {a['w']:.2f} vs {b['w']:.2f}).")
            if ratio >= DOMINANCE:
                say(b["agent"], a["agent"], f"Fair. I accept that {na} should count more here.")
                b["w"] = round(b["w"] * LOSER_DISCOUNT, 4)
            else:
                unresolved = True
                say(b["agent"], a["agent"], f"I do not agree: my evidence is as strong as yours. We cannot settle this alone.")

    # ---- round 3: the judge
    if voters:
        tw = sum(r["w"] for r in voters)
        consensus = sum(r["w"] * r["p"] for r in voters) / tw
    else:
        consensus = float(case["res"].get("raw_prob_fake", 0.5))
    cal = case.get("calibration")
    calibrated = False
    if cal and cal.get("has_s") == ("spectral" in by) and cal.get("has_n") == ("neural" in by) and voters:
        x, _, _ = judge_features(reps, risk)
        z = float(np.dot(cal["w"], x) + cal["b"])
        learned = float(1 / (1 + np.exp(-z)))
        src_note = cal.get("source") or "clips labeled for this kind of audio"
        say("judge", "all", f"I use the weights I learned from {cal['n']} clips ({src_note}; accuracy "
            f"{_pct(cal['cv']['stacker']['accuracy'])}): {_pct(consensus)} -> {_pct(learned)}.")
        consensus, calibrated = learned, True
        if unresolved and abs(learned - thr) >= 0.15:
            unresolved = False
            say("judge", "all", "The learned weights know who to trust on audio like this, so the disagreement is settled.")
    final = consensus
    mem = by.get("memory")
    if mem and mem.get("p") is not None:
        c = mem["influence"]
        final = (1 - c) * consensus + c * mem["p"]
        say("memory", "judge", mem["evidence"][0] + ".")
    mixed = bool(by.get("timeline", {}).get("mixed"))
    noise_flag = unfamiliar_flag = False
    verdict = "FAKE" if final >= thr + band else "REAL" if final <= thr - band else "UNCERTAIN"
    if unresolved and verdict != "UNCERTAIN":
        say("judge", "all", "The agents disagree and could not settle it, so I will not give a firm answer.")
        verdict = "UNCERTAIN"
    elif by.get("familiarity", {}).get("unfamiliar") and verdict == "FAKE" and final < by["familiarity"]["guard_p_max"]:
        say("judge", "all", f"This voice is unlike anything in my training audio (x{by['familiarity']['ratio']:.1f}). On such voices "
            "my FAKE verdicts are wrong far more often (measured on your data), so I will not accuse without more evidence.")
        verdict = "UNCERTAIN"
        unfamiliar_flag = True
    elif by.get("denoise", {}).get("sensitive") and pol == "original" and verdict != "UNCERTAIN":
        dr = by["denoise"]
        say("judge", "all", f"The result changes a lot when noise is removed ({_pct(dr['p_orig'])} -> {_pct(dr['p_denoised'])}), "
            "so I will not give a firm answer on this recording.")
        verdict = "UNCERTAIN"
        noise_flag = True
    elif mixed and verdict == "REAL":
        say("judge", "all", "Part of the clip looks fake, so I will not call the whole clip real.")
        verdict = "UNCERTAIN"
    margin = min(1.0, abs(final - thr) * 2 / max(1e-9, 1.0))
    confidence = float(np.clip(margin * (1 - 0.5 * risk) * (0.6 if unresolved else 1.0), 0, 1))
    actions = []
    if unfamiliar_flag:
        actions.append("Unfamiliar voice: scan another clip of the same speaker, or have a reviewer listen. "
                       "Adding more varied voices to the training data is the permanent fix.")
    if by.get("denoise", {}).get("sensitive"):
        actions.append("Background noise is affecting this result. Scan a cleaner recording, or the original file.")
    if verdict == "UNCERTAIN":
        actions.append("A human reviewer should listen to this clip (it can be sent for review).")
    if q["metrics"]["duration_s"] < 6:
        actions.append("Try a longer clip: 10 seconds or more gives much more reliable results.")
    if risk >= 0.3:
        actions.append("If you have the original file (not forwarded through WhatsApp or re-recorded), scan that instead.")
    if mixed:
        rng = ", ".join(f"{a:.0f}-{b:.0f} s" for a, b in by["timeline"]["ranges"])
        actions.append(f"Listen to {rng}: that part looks different from the rest.")
    if unresolved:
        actions.append("The agents could not agree, so do not rely on this result alone.")
    models_only = float(case["res"].get("raw_prob_fake", consensus))
    say("judge", "all", (f"Decision: {verdict} ({_pct(final)} fake, confidence {_pct(confidence)})." +
        (f" Models alone said {_pct(models_only)}." if abs(models_only - final) >= 0.03 else "")))
    return {"p_fake": round(float(final), 4), "consensus": round(float(consensus), 4), "verdict": verdict,
            "confidence": round(confidence, 2), "reports": reps, "messages": msgs, "actions": actions,
            "quality": q["metrics"], "unresolved": unresolved, "mixed": mixed, "risk": risk,
            "calibrated": calibrated}


# ----------------------------------------------------------------------------- words (offline) and optional LLM
EXPLAIN = {
    "English": {
        "FAKE": "I think this voice is **AI-generated**", "REAL": "I think this is a **real human voice**",
        "UNCERTAIN": "I **cannot say** whether this voice is real or AI-generated"},
    "Tanglish": {
        "FAKE": "Idhu **AI-generated voice** nu nenaikkiren", "REAL": "Idhu **unmaiyaana manidha kural** nu nenaikkiren",
        "UNCERTAIN": "Idhu real-a AI-a nu **sollavae mudiyala**"},
}


def explain(decision, lang="English"):
    d = decision
    t = EXPLAIN.get(lang, EXPLAIN["English"])
    n = len(d["reports"])
    if lang == "Tanglish":
        s = f"{t[d['verdict']]} ({_pct(d['p_fake'])} fake, confidence {_pct(d['confidence'])}). {n} agent{'s' if n != 1 else ''} paathaanga."
    else:
        s = f"{t[d['verdict']]} ({_pct(d['p_fake'])} fake, confidence {_pct(d['confidence'])}). {n} agent{'s' if n != 1 else ''} examined it."
    if d["quality"]["flags"]:
        s += (" Audio is hard to judge: " if lang != "Tanglish" else " Audio judge panna kastam: ") + "; ".join(d["quality"]["flags"]) + "."
    if d["unresolved"]:
        s += " The agents disagreed and could not settle it." if lang != "Tanglish" else " Agents ottukkala, mudivu edukka mudiyala."
    if d["actions"]:
        s += "\n\n" + "\n".join(f"- {a}" for a in d["actions"])
    return s


def _brief(decision):
    d = decision
    return {"verdict": d["verdict"], "p_fake": d["p_fake"], "confidence": d["confidence"],
            "agents": [{"agent": r["agent"], "p_fake": r["p"], "confidence": r["conf"], "evidence": r["evidence"],
                        "flags": r["flags"]} for r in d["reports"]],
            "discussion": [f"{m['from']} -> {m['to']}: {m['text']}" for m in d["messages"]],
            "actions": d["actions"], "audio_quality": d["quality"]}


def answer_question(question, decision, lang="English", llm=None):
    """Answer a follow-up question about THIS result. llm: callable(prompt)->str (optional)."""
    if llm is not None:
        style = "Reply in simple Tamil-English mix (Tanglish, English letters)." if lang == "Tanglish" else "Reply in simple English."
        prompt = ("You are the Judge of a team of deepfake-voice agents. Answer the user's question using ONLY this "
                  "result. Never change or invent numbers, never claim certainty, max 6 short lines. " + style +
                  f"\n\nRESULT:\n{json.dumps(_brief(decision))}\n\nQUESTION: {question}")
        try:
            out = llm(prompt)
            if out:
                return out
        except Exception:
            pass
    q = question.lower()
    d = decision
    if re.search(r"why|yen|en |epdi|eppadi|reason|explain|enna aachu", q) or "uncertain" in q:
        return explain(d, lang) + "\n\n" + "\n".join(f"- **{AGENTS[m['from']][0]}**: {m['text']}" for m in d["messages"][:6])
    if re.search(r"what (should|can)|do next|enna pann|next step|suggest", q):
        return "\n".join(f"- {a}" for a in d["actions"]) or "Nothing special: the result is clear."
    if re.search(r"agent|disagree|who|yaar", q):
        return "\n".join(f"- **{AGENTS[r['agent']][0]}**: " + (f"{_pct(r['p'])} fake. " if r["p"] is not None else "") +
                         " ".join(r["evidence"]) for r in d["reports"])
    return explain(d, lang) + "\n\n_Ask me: why is it uncertain? / which agents disagree? / what should I do next?_"
