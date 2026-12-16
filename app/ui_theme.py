"""Look & feel for the DeepFake Voice Detector (warm, calm, Claude-style).

Pure presentation: CSS + small HTML/SVG builders. No model logic in here.
Used by app/chat_app.py:   import ui_theme ; ui_theme.inject()
"""
import html
import math

import streamlit as st

# ------------------------------------------------------------------ palette
BG = "#FAF9F5"
SIDEBAR = "#F0EEE6"
CARD = "#FFFFFF"
INK = "#1F1E1D"
MUTED = "#6B6A64"
LINE = "#E6E2D6"
ACCENT = "#D97757"

TONE = {"FAKE": "#C4452D", "REAL": "#3F8A5E", "UNCERTAIN": "#C98A1B"}
BLURB = {
    "FAKE": "The models lean towards AI-generated speech.",
    "REAL": "The models lean towards a genuine human voice.",
    "UNCERTAIN": "The signals are mixed, so treat this result as inconclusive.",
}
MODEL_LABEL = {"rf": "Random Forest", "knn": "k-Nearest Neighbours",
               "cnn": "CNN (spectrogram)", "w2v_lr": "wav2vec 2.0"}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,500;8..60,600&display=swap');

html, body, .stApp, [class*="css"] { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.stApp { background: %(BG)s; color: %(INK)s; }
h1, h2, h3, .serif { font-family: 'Source Serif 4', Georgia, 'Times New Roman', serif !important;
                     font-weight: 500 !important; letter-spacing: -0.015em; color: %(INK)s; }

/* chrome we do not want */
#MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stAppDeployButton"], .stDeployButton { visibility: hidden; display: none; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { right: 1rem; }
.block-container { max-width: 900px; padding-top: 2.2rem; padding-bottom: 7rem; }

/* sidebar */
[data-testid="stSidebar"] { background: %(SIDEBAR)s; border-right: 1px solid %(LINE)s; }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1.2rem; }
.brand { display: flex; align-items: center; gap: .65rem; margin: .2rem 0 1.1rem; }
.brand .logo { width: 34px; height: 34px; border-radius: 10px; background: %(ACCENT)s;
               display: flex; align-items: center; justify-content: center; flex: none; }
.brand .name { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.12rem; font-weight: 600;
               line-height: 1.15; color: %(INK)s; }
.brand .tag { font-size: .72rem; color: %(MUTED)s; letter-spacing: .02em; }
.side-h { font-size: .72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
          color: %(MUTED)s; margin: 1.3rem 0 .35rem; }
.side-note { font-size: .78rem; color: %(MUTED)s; line-height: 1.45; }

/* nav radio -> pills */
[data-testid="stSidebar"] [role="radiogroup"] { gap: .2rem; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding: .5rem .75rem; border-radius: 10px;
        width: 100%%; cursor: pointer; transition: background .15s; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #E8E4D8; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background: #E3DFD1; }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-weight: 500; font-size: .93rem; }

/* buttons */
.stButton > button, .stDownloadButton > button { border-radius: 12px; border: 1px solid %(LINE)s;
        background: %(CARD)s; color: %(INK)s; font-weight: 500; padding: .45rem .9rem;
        transition: background .15s, border-color .15s, box-shadow .15s; box-shadow: 0 1px 0 rgba(0,0,0,.02); }
.stButton > button:hover, .stDownloadButton > button:hover { background: #F6F4EC; border-color: #D8D3C4; color: %(INK)s; }
.stButton > button[kind="primary"] { background: %(ACCENT)s; border-color: %(ACCENT)s; color: #fff; }
.stButton > button[kind="primary"]:hover { background: #C96A4B; border-color: #C96A4B; color: #fff; }
[data-testid="stSidebar"] .stButton > button { width: 100%%; justify-content: flex-start; text-align: left; }
[data-testid="stSidebar"] .stButton > button[kind="secondary"] { background: transparent; border-color: transparent;
        font-weight: 400; font-size: .88rem; }
[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover { background: #E8E4D8; }

/* expander, inputs */
[data-testid="stExpander"] { border: 1px solid %(LINE)s; border-radius: 14px; background: %(CARD)s; }
[data-testid="stExpander"] summary { font-weight: 500; }
[data-baseweb="input"], [data-baseweb="select"] > div, textarea { border-radius: 10px !important; }

/* chat */
[data-testid="stChatMessage"] { background: transparent; padding: .4rem 0; gap: .6rem; }
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessageAvatarCustom"] { display: none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #EFECE2; border-radius: 18px; padding: .65rem 1.1rem; width: fit-content;
        max-width: 85%%; margin-left: auto; }

/* chat input = floating rounded composer */
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: %(BG)s; }
[data-testid="stChatInput"] { border-radius: 22px; border: 1px solid #DAD5C6; background: %(CARD)s;
        box-shadow: 0 4px 22px rgba(70,55,30,.08); }
[data-testid="stChatInput"], [data-testid="stChatInput"] > div, [data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"], [data-testid="stChatInput"] textarea { background: #FFFFFF !important; }
[data-testid="stChatInput"] button { border-radius: 12px; }

/* metrics = cards (dashboard) */
[data-testid="stMetric"] { background: %(CARD)s; border: 1px solid %(LINE)s; border-radius: 16px;
        padding: .9rem 1.1rem; box-shadow: 0 1px 2px rgba(60,50,30,.04); }
[data-testid="stMetricLabel"] p { color: %(MUTED)s; font-size: .8rem; }
[data-testid="stMetricValue"] { font-family: 'Source Serif 4', Georgia, serif; font-weight: 500; }
[data-testid="stDataFrame"] { border: 1px solid %(LINE)s; border-radius: 14px; overflow: hidden; }

/* ------------------------------------------------ hero (empty state) */
.hero { text-align: center; padding: 4.2rem 0 1.2rem; }
.hero .mark { width: 58px; height: 58px; border-radius: 18px; background: %(ACCENT)s; margin: 0 auto 1.3rem;
              display: flex; align-items: center; justify-content: center;
              box-shadow: 0 8px 24px rgba(217,119,87,.28); }
.hero h1 { font-size: 2.45rem; line-height: 1.15; margin: 0 0 .7rem; padding: 0; }
.hero p { color: %(MUTED)s; font-size: 1.02rem; max-width: 560px; margin: 0 auto; line-height: 1.6; }
.chips { display: flex; flex-wrap: wrap; justify-content: center; gap: .55rem; margin: 1.6rem 0 0; }
.chip { display: inline-flex; align-items: center; gap: .4rem; padding: .42rem .85rem; border-radius: 999px;
        background: %(CARD)s; border: 1px solid %(LINE)s; font-size: .83rem; color: #4A4943; }
.chip b { font-weight: 600; }

/* ------------------------------------------------ result cards */
.card { background: %(CARD)s; border: 1px solid %(LINE)s; border-radius: 20px; padding: 1.2rem 1.4rem;
        box-shadow: 0 1px 3px rgba(60,50,30,.05); margin: .55rem 0; }
.card h4 { margin: 0 0 .15rem; font-family: 'Source Serif 4', Georgia, serif; font-weight: 500; font-size: 1.05rem; }
.card .sub { color: %(MUTED)s; font-size: .8rem; margin-bottom: .8rem; }

.vd { display: flex; align-items: center; gap: 1.6rem; border-left: 6px solid var(--tone); }
.vd .ring { flex: none; }
.vd .eyebrow { font-size: .72rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: %(MUTED)s; }
.vd .title { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.85rem; font-weight: 600;
             color: var(--tone); line-height: 1.15; margin: .15rem 0 .35rem; }
.vd .blurb { color: #4A4943; font-size: .95rem; line-height: 1.5; }
.vd .meta { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: .8rem; }
.vd .meta span.learn { background: #FBE9E1; color: #B4552F; font-weight: 500; }
.vd .meta span { font-size: .76rem; padding: .22rem .65rem; border-radius: 999px; background: #F3F1E9; color: #55544E; }
@media (max-width: 640px) { .vd { flex-direction: column; text-align: center; border-left: none; border-top: 6px solid var(--tone); }
                            .vd .meta { justify-content: center; } }

.mrow { display: grid; grid-template-columns: 150px 1fr 54px; align-items: center; gap: .8rem; margin: .62rem 0; }
.mrow .nm { font-size: .86rem; color: #3B3A36; font-weight: 500; }
.mrow .val { font-size: .86rem; font-weight: 600; text-align: right; font-variant-numeric: tabular-nums; }
.track { position: relative; height: 12px; border-radius: 999px; background: #EFECE2; }
.track .fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; }
.track .mid { position: absolute; left: 50%%; top: -4px; bottom: -4px; width: 2px; background: #8A887F; opacity: .55; border-radius: 2px; }
.legend { display: flex; justify-content: space-between; font-size: .72rem; color: %(MUTED)s; margin-top: .2rem; padding-left: 162px; padding-right: 66px; }
.tl svg { width: 100%%; height: auto; display: block; }
.arow { display: grid; grid-template-columns: 170px 1fr 50px 70px; align-items: center; gap: .7rem; margin: .5rem 0; }
.arow .an { font-size: .86rem; font-weight: 500; color: #3B3A36; }
.arow .av { font-size: .86rem; font-weight: 600; text-align: right; font-variant-numeric: tabular-nums; }
.arow .ac { font-size: .74rem; color: %(MUTED)s; text-align: right; }
.arow.adv { grid-template-columns: 170px 1fr; }
.arow.adv .note { font-size: .83rem; color: #55544E; line-height: 1.4; }
.acts { margin-top: .7rem; padding-top: .6rem; border-top: 1px dashed %(LINE)s; font-size: .85rem; color: #3B3A36; }
.acts li { margin: .15rem 0; }
.bub { margin: .55rem 0; padding: .6rem .9rem; border-radius: 14px; background: #F6F4EC; border: 1px solid %(LINE)s; }
.bub .who { font-weight: 600; font-size: .84rem; }
.bub .to { color: %(MUTED)s; font-size: .76rem; margin-left: .35rem; }
.bub .txt { font-size: .88rem; line-height: 1.5; margin-top: .15rem; color: #2B2A27; }
.bub.judge { background: #FBF1EC; border-color: #F0D9CE; }
@media (max-width: 640px) { .arow, .arow.adv { grid-template-columns: 1fr; gap: .2rem; } .arow .av, .arow .ac { text-align: left; } }
.disclaimer { color: %(MUTED)s; font-size: .78rem; margin: .5rem .2rem 0; }
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .ai-tag) { background: #FBF1EC; border: 1px solid #F0D9CE; border-radius: 16px; }
.ai-tag { font-size: .72rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: #B4552F; margin-bottom: .2rem; }
.ai-note-unused { background: #FBF1EC; border: 1px solid #F0D9CE; border-radius: 16px; padding: .9rem 1.1rem; margin: .55rem 0;
           font-size: .92rem; line-height: 1.55; }
"""

LOGO_SVG = ("<svg width='{s}' height='{s}' viewBox='0 0 24 24' fill='none' stroke='#fff' stroke-width='2.2' "
            "stroke-linecap='round'><path d='M4 10v4M8 6v12M12 3v18M16 7v10M20 10v4'/></svg>")


def inject():
    st.markdown(f"<style>{CSS % dict(BG=BG, SIDEBAR=SIDEBAR, CARD=CARD, INK=INK, MUTED=MUTED, LINE=LINE, ACCENT=ACCENT)}</style>",
                unsafe_allow_html=True)


def html_block(s):
    st.markdown(s.replace("\n", ""), unsafe_allow_html=True)


# ------------------------------------------------------------------ pieces
def brand():
    html_block(f"<div class='brand'><div class='logo'>{LOGO_SVG.format(s=20)}</div>"
               "<div><div class='name'>Voice Detector</div><div class='tag'>Real or AI-generated?</div></div></div>")


def side_heading(text):
    html_block(f"<div class='side-h'>{html.escape(text)}</div>")


def hero():
    html_block(
        f"<div class='hero'><div class='mark'>{LOGO_SVG.format(s=30)}</div>"
        "<h1>Is this voice real or AI&#8209;generated?</h1>"
        "<p>Attach a voice clip or a video below. We analyse it in 3&#8209;second windows with "
        "several models and show you where and how confident they are.</p>"
        "<div class='chips'><span class='chip'><b>Audio</b> wav · mp3 · m4a · opus</span>"
        "<span class='chip'><b>Video</b> mp4 · mov · mkv</span>"
        "<span class='chip'><b>Private</b> audio never leaves your PC</span></div></div>")


def _ring(p, color, size=128):
    r, sw = 50, 11
    c = 2 * math.pi * r
    return (f"<svg width='{size}' height='{size}' viewBox='0 0 128 128'>"
            f"<circle cx='64' cy='64' r='{r}' fill='none' stroke='#EFECE2' stroke-width='{sw}'/>"
            f"<circle cx='64' cy='64' r='{r}' fill='none' stroke='{color}' stroke-width='{sw}' stroke-linecap='round' "
            f"stroke-dasharray='{c * p:.1f} {c:.1f}' transform='rotate(-90 64 64)'/>"
            f"<text x='64' y='66' text-anchor='middle' font-family='Source Serif 4, Georgia, serif' "
            f"font-size='30' font-weight='600' fill='{INK}'>{p * 100:.0f}%</text>"
            f"<text x='64' y='88' text-anchor='middle' font-size='11' fill='{MUTED}' letter-spacing='.08em'>FAKE</text></svg>")


def verdict_card(s, long_label):
    lab, p = s["verdict"], float(s["prob_fake"])
    col = TONE[lab]
    n = len(s["per_model"])
    lr = s.get("learned") or {}
    learn = ""
    raw = float(s.get("raw_prob_fake", p))
    if lr.get("used"):
        learn = (f"<span class='learn'>Adjusted by what you taught me · models alone said {raw * 100:.0f}%</span>")
    elif s.get("agents") and s["agents"].get("calibrated"):
        learn = (f"<span class='learn'>Judge calibrated on your audio · models alone said {raw * 100:.0f}%</span>")
    elif s.get("agents") and abs(raw - p) >= 0.03:
        learn = (f"<span class='learn'>Agents weighed the audio conditions · models alone said {raw * 100:.0f}%</span>")
    html_block(
        f"<div class='card vd' style='--tone:{col}'><div class='ring'>{_ring(p, col)}</div><div>"
        "<div class='eyebrow'>Verdict</div>"
        f"<div class='title'>{html.escape(long_label)}</div>"
        f"<div class='blurb'>{BLURB[lab]}</div>"
        f"<div class='meta'><span>{s['duration_s']} s analysed</span><span>{n} model{'s' if n != 1 else ''}</span>"
        f"<span>threshold {s['threshold']:.2f}</span>{learn}</div></div></div>")


def _bar_color(p):
    return TONE["FAKE"] if p >= 0.55 else TONE["REAL"] if p <= 0.45 else TONE["UNCERTAIN"]


def model_bars(per_model):
    rows = ""
    for k, v in per_model.items():
        v = max(0.0, min(1.0, float(v)))
        col = _bar_color(v)
        rows += (f"<div class='mrow'><div class='nm'>{html.escape(MODEL_LABEL.get(k, k))}</div>"
                 f"<div class='track'><div class='fill' style='width:{max(v * 100, 1.5):.1f}%;background:{col}'></div>"
                 "<div class='mid'></div></div>"
                 f"<div class='val' style='color:{col}'>{v * 100:.0f}%</div></div>")
    html_block("<div class='card'><h4>What each model thinks</h4>"
               "<div class='sub'>Probability the voice is fake. The vertical mark is each model's own decision point (50%).</div>"
               f"{rows}<div class='legend'><span>more human</span><span>more AI</span></div></div>")


def timeline(starts, probs, thr, chunk_sec):
    if not probs:
        return
    W, H, L, R, T, B = 640, 230, 40, 14, 14, 30
    ts = [a + chunk_sec / 2 for a in starts]
    t0, t1 = min(ts), max(ts)
    span = (t1 - t0) or 1.0
    X = lambda t: L + (t - t0) / span * (W - L - R) if len(ts) > 1 else (L + W - R) / 2
    Y = lambda v: T + (1 - v) * (H - T - B)
    pts = [(X(t), Y(v)) for t, v in zip(ts, probs)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"{pts[0][0]:.1f},{Y(0):.1f} {line} {pts[-1][0]:.1f},{Y(0):.1f}"
    grid = ""
    for g in (0, .25, .5, .75, 1):
        grid += (f"<line x1='{L}' x2='{W - R}' y1='{Y(g):.1f}' y2='{Y(g):.1f}' stroke='#ECE8DC' stroke-width='1'/>"
                 f"<text x='{L - 8}' y='{Y(g) + 4:.1f}' text-anchor='end' font-size='11' fill='{MUTED}'>{int(g * 100)}%</text>")
    ticks = ""
    for i in range(5):
        t = t0 + span * i / 4
        ticks += (f"<text x='{L + (W - L - R) * i / 4:.1f}' y='{H - 8}' text-anchor='middle' font-size='11' "
                  f"fill='{MUTED}'>{t:.0f}s</text>")
    dots = "".join(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='4.2' fill='{_bar_color(v)}' stroke='#fff' stroke-width='1.6'/>"
                   for (x, y), v in zip(pts, probs))
    svg = (f"<svg viewBox='0 0 {W} {H}' xmlns='http://www.w3.org/2000/svg'>{grid}{ticks}"
           f"<polygon points='{area}' fill='{ACCENT}' opacity='.10'/>"
           f"<line x1='{L}' x2='{W - R}' y1='{Y(thr):.1f}' y2='{Y(thr):.1f}' stroke='{INK}' stroke-width='1.2' "
           "stroke-dasharray='5 5' opacity='.55'/>"
           f"<text x='{W - R}' y='{Y(thr) - 6:.1f}' text-anchor='end' font-size='11' fill='{INK}' opacity='.7'>threshold {thr:.2f}</text>"
           f"<polyline points='{line}' fill='none' stroke='{ACCENT}' stroke-width='2.4' stroke-linejoin='round' stroke-linecap='round'/>"
           f"{dots}</svg>")
    html_block("<div class='card tl'><h4>Timeline</h4><div class='sub'>Fake probability for every 3-second window "
               "(green = human-like, red = AI-like).</div>" + svg + "</div>")


def disclaimer(text):
    html_block(f"<div class='disclaimer'>{html.escape(text)}</div>")


def agent_panel(s):
    d = s.get("agents")
    if not d:
        return
    from src.agents import AGENTS
    rows = ""
    for r in d["reports"]:
        name, icon, color = AGENTS[r["agent"]]
        if r["votes"]:
            v = max(0.0, min(1.0, float(r["p"])))
            col = _bar_color(v)
            rows += (f"<div class='arow'><div class='an'>{icon} {html.escape(name)}</div>"
                     f"<div class='track'><div class='fill' style='width:{max(v * 100, 1.5):.1f}%;background:{col}'></div>"
                     "<div class='mid'></div></div>"
                     f"<div class='av' style='color:{col}'>{v * 100:.0f}%</div>"
                     f"<div class='ac'>sure {r['conf'] * 100:.0f}%</div></div>")
        else:
            note = " ".join(r["flags"][:2] or r["evidence"][:1])
            if r["agent"] == "timeline" and r.get("ranges"):
                note = "Parts that look fake: " + ", ".join(f"{a:.0f}-{b:.0f} s" for a, b in r["ranges"])
            if r["agent"] == "quality":
                note = ("; ".join(r["flags"]) or "Audio quality is fine") + f" · difficulty {d['risk'] * 100:.0f}%"
            rows += (f"<div class='arow adv'><div class='an'>{icon} {html.escape(name)}</div>"
                     f"<div class='note'>{html.escape(note)}</div></div>")
    acts = ""
    if d["actions"]:
        acts = "<div class='acts'><b>What to do next</b><ul>" + "".join(f"<li>{html.escape(a)}</li>" for a in d["actions"]) + "</ul></div>"
    html_block("<div class='card'><h4>The agents</h4><div class='sub'>Each agent looks at the audio its own way. "
               "The bar is its probability of fake; advisors only warn the others.</div>" + rows + acts + "</div>")
    with st.expander("Read the agents' discussion"):
        out = ""
        for m in d["messages"]:
            name, icon, color = AGENTS[m["from"]]
            to = "everyone" if m["to"] == "all" else AGENTS.get(m["to"], (m["to"],))[0]
            out += (f"<div class='bub {'judge' if m['from'] == 'judge' else ''}'><span class='who' style='color:{color}'>"
                    f"{icon} {html.escape(name)}</span><span class='to'>to {html.escape(to)}</span>"
                    f"<div class='txt'>{html.escape(m['text'])}</div></div>")
        html_block(out)
