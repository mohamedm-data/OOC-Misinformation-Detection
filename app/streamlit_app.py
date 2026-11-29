"""Live demo: is this caption consistent with this photo?

Run locally:  streamlit run app/streamlit_app.py
Model: the locked swap-aware LightGBM (step 11) on frozen CLIP ViT-B/32 embeddings.
"""
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ooc_model import ASSETS, THR_FLAG, THR_REVIEW, ClipEncoder, SwapScorer  # noqa: E402

Image.MAX_IMAGE_PIXELS = 60_000_000          # refuse decompression bombs
MAX_BYTES = 15 * 1024 * 1024
MIN_WORDS = 4
NAVY, BLUE, ORANGE, GREEN = "#1f2d4d", "#2a6fd6", "#e0622d", "#1fa37a"
REPO = "https://github.com/mohamedm-data/OOC-Misinformation-Detection"

st.set_page_config(page_title="Out-of-context caption detector", layout="centered")

st.markdown(f"""
<style>
.block-container {{padding-top: 2rem; max-width: 820px;}}
h1.ttl {{color:{NAVY}; font-size:2.1rem; line-height:1.15; margin:0 0 .3rem 0; font-weight:800;}}
.sub {{color:#555; font-style:italic; font-size:1.05rem; margin-bottom:.35rem;}}
.byline {{color:#333; font-size:.92rem; padding-bottom:.8rem; border-bottom:5px solid {NAVY}; margin-bottom:1.2rem;}}
.sec {{display:flex; align-items:center; gap:.6rem; margin:1.6rem 0 .6rem 0; padding-bottom:.35rem; border-bottom:2px solid #ddd;}}
.sec .n {{background:{BLUE}; color:#fff; border-radius:50%; width:2rem; height:2rem; display:flex; align-items:center;
          justify-content:center; font-weight:700;}}
.sec .t {{color:{NAVY}; font-size:1.45rem; font-weight:700;}}
.stats {{display:grid; grid-template-columns:repeat(4,1fr); gap:.5rem; margin:.4rem 0 1rem 0;}}
.stat {{background:#f3f3ef; padding:.7rem .4rem; text-align:center; border-radius:4px;}}
.stat b {{display:block; color:{BLUE}; font-size:1.6rem; line-height:1.1;}}
.stat span {{font-size:.8rem; color:#333;}}
@media (max-width:640px) {{ .stats {{grid-template-columns:repeat(2,1fr);}} h1.ttl {{font-size:1.6rem;}} }}
.res {{border:2px solid var(--c); border-radius:10px; padding:1rem 1.1rem; background:var(--bg); margin:.3rem 0 .6rem 0;}}
.res .top {{display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:.4rem;}}
.res .verdict {{color:var(--c); font-weight:800; font-size:1.25rem;}}
.res .score {{font-size:2.2rem; font-weight:800; color:{NAVY};}}
.res .score small {{font-size:.85rem; color:#666; font-weight:500;}}
.bar {{position:relative; height:14px; border-radius:7px; margin:.7rem 0 .25rem 0;
       background:linear-gradient(90deg,{GREEN} 0%,{GREEN} {THR_REVIEW*100:.0f}%,{ORANGE} {THR_REVIEW*100:.0f}%,{ORANGE} 100%);}}
.bar .flagline {{position:absolute; left:{THR_REVIEW*100:.1f}%; top:-5px; bottom:-5px; width:2px; background:{NAVY};}}
.bar .mark {{position:absolute; top:-7px; width:6px; height:28px; margin-left:-3px; background:{NAVY}; border-radius:3px;
             box-shadow:0 0 0 2px #fff;}}
.axis {{position:relative; height:1rem; font-size:.75rem; color:#666;}}
.axis span {{position:absolute; white-space:nowrap;}}
.cap {{border-left:5px solid var(--c); background:var(--bg); padding:.55rem .8rem; margin:.5rem 0; font-style:italic;}}
.cap b {{font-style:normal; color:var(--c); letter-spacing:.02em; margin-right:.35rem;}}
.ex {{border:1px solid #e3e3e3; border-radius:8px; padding:.8rem 1rem .4rem 1rem; margin:.7rem 0;}}
.ex .h {{display:flex; gap:.55rem; align-items:center; font-weight:700; color:{NAVY};}}
.ex .h .n {{background:{ORANGE}; color:#fff; border-radius:50%; min-width:1.6rem; height:1.6rem; display:flex;
            align-items:center; justify-content:center; font-size:.85rem;}}
.note {{font-size:.82rem; color:#666;}}
.box {{background:#f3f3ef; padding:.8rem 1rem; border-radius:4px; margin:.5rem 0;}}
.foot {{font-size:.78rem; color:#777; border-top:1px solid #ddd; margin-top:2rem; padding-top:.6rem;}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model (first visit only)...")
def get_scorer():
    return SwapScorer()


@st.cache_resource(show_spinner="Loading CLIP ViT-B/32 (first visit only, about 30 seconds)...")
def get_clip():
    return ClipEncoder()


@st.cache_data
def get_lab():
    lab = json.load(open(ASSETS / "lab.json"))
    e = np.load(ASSETS / "lab.npz")
    return lab, e["img"].astype(np.float32), e["txt"].astype(np.float32)


@st.cache_data
def get_test_scores():
    d = np.load(ASSETS / "test_scores.npz")
    return d["score"], d["y"].astype(int), d["method"].astype(str)


@st.cache_data(max_entries=256, show_spinner=False)
def text_embedding(caption):
    return get_clip().text(caption)[0]


def load_image(data):
    """Open any PIL-readable upload as an upright RGB image, or return (None, reason)."""
    if len(data) > MAX_BYTES:
        return None, "That file is larger than 15 MB. Please use a smaller image."
    try:
        im = Image.open(io.BytesIO(data))
        im.seek(0)                                   # first frame of GIF / animated WebP / multi-page TIFF
        im.load()
    except Image.DecompressionBombError:
        return None, "That image is too large in pixels to process safely."
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return None, ("That file couldn't be read as an image. JPEG, PNG, WebP, GIF, BMP and TIFF work; "
                      "for iPhone HEIC photos, export or screenshot as JPEG first.")
    try:
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    if min(im.size) < 16:
        return None, "That image is too small to analyse (under 16 pixels on a side)."
    return im, None


def verdict(p):
    if p >= THR_FLAG:
        return "Flagged: likely out of context", ORANGE, "#fdece4"
    if p >= THR_REVIEW:
        return "Flagged: possibly out of context", ORANGE, "#fdf3ee"
    return "Consistent: no mismatch detected", GREEN, "#e7f5ef"


def result_card(p, cos, truth=None):
    text, c, bg = verdict(p)
    truth_html = ""
    if truth is not None:
        right = (p >= THR_REVIEW) == bool(truth)
        truth_html = (f"<div class='note'>Ground truth: <b>{'fake (reused caption)' if truth else 'real pair'}</b>"
                      f" · the model got this {'right' if right else 'wrong'}</div>")
    st.markdown(f"""
<div class="res" style="--c:{c}; --bg:{bg}">
  <div class="top"><span class="verdict">{text}</span>
    <span class="score">{p:.2f} <small>mismatch score</small></span></div>
  <div class="bar"><div class="flagline"></div><div class="mark" style="left:{np.clip(p, 0, 1) * 100:.1f}%"></div></div>
  <div class="axis"><span style="left:0">0 · consistent</span>
    <span style="left:{THR_REVIEW*100:.1f}%; transform:translateX(-50%)">flag line {THR_REVIEW:.2f}</span>
    <span style="right:0">1 · mismatch</span></div>
  <div class="note" style="margin-top:.45rem">Strong flag at {THR_FLAG:.2f} (about 5% false alarms on real pairs);
    flag at {THR_REVIEW:.2f} (about 10%). Raw CLIP similarity {cos:.3f}.</div>
  {truth_html}
</div>""", unsafe_allow_html=True)


def section(n, title):
    st.markdown(f"<div class='sec'><div class='n'>{n}</div><div class='t'>{title}</div></div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ header
st.markdown(f"""
<h1 class="ttl">Detecting Out-of-Context Misinformation with CLIP</h1>
<div class="sub">Real photos, false captions: a model that flags when a news photo and its caption do not match</div>
<div class="byline"><b>Mohamed Mohamed</b> · Advisor: Dr. Weijie Pang · DATA5500 Senior Design, Wentworth Institute of Technology</div>
<div class="stats">
  <div class="stat"><b>0.82</b><span>AUC, all pairs</span></div>
  <div class="stat"><b>0.73</b><span>AUC, hardest fakes</span></div>
  <div class="stat"><b>52%</b><span>of fakes caught at 10% false alarms</span></div>
  <div class="stat"><b>73.5%</b><span>accuracy, full test set</span></div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ 1. caption lab
section(1, "Swap the caption")
st.markdown("<span class='note'>Pick a news photo from the held-out test set, then switch between its real caption, "
            "a caption the dataset reused from another story, or write your own. The score updates as you go. The "
            "photos are BBC News images (via VisualNews) that can't be redistributed here, so each is described in "
            "words; the model scores the stored CLIP embedding of the real photo.</span>", unsafe_allow_html=True)
lab, LI, LT = get_lab()
names = [x["photo"] for x in lab]
pick = st.selectbox("Photo", names, index=0)
item = lab[names.index(pick)]
opts = []
for c in item["captions"]:
    opts.append(("Real caption: " if c["y"] == 0 else "Reused caption: ") + c["text"])
opts.append("Write my own caption")
choice = st.radio("Caption", opts, index=len(opts) - 2 if len(opts) > 2 else 0, label_visibility="collapsed")
img_emb = LI[item["img"]][None]
if choice == "Write my own caption":
    own = st.text_input("Your caption", placeholder="Describe this photo, or invent a misleading caption",
                        max_chars=400, key=f"own_{item['img']}")
    own = " ".join(own.split())
    if own and any(ch.isalpha() for ch in own):
        try:
            with st.spinner("Reading your caption with CLIP..."):
                t = text_embedding(own)[None]
            p, cos = get_scorer().score(img_emb, t)
            if len(own.split()) < MIN_WORDS:
                st.warning("Very short captions give the model little to go on; treat this score with caution.")
            result_card(float(p[0]), float(cos[0]))
        except Exception as e:
            st.error("Couldn't read that caption right now. Please try again in a moment.")
            st.caption(f"{type(e).__name__}: {e}")
    else:
        st.markdown("<span class='note'>Type a caption above, then press Enter.</span>", unsafe_allow_html=True)
else:
    c = item["captions"][opts.index(choice)]
    if c["emb"] is None:
        try:
            with st.spinner("Reading the caption with CLIP..."):
                t = text_embedding(c["text"])[None]
        except Exception as e:
            st.error("Couldn't load CLIP right now. Please try again in a moment.")
            st.caption(f"{type(e).__name__}: {e}")
            t = None
    else:
        t = LT[c["emb"]][None]
    if t is not None:
        p, cos = get_scorer().score(img_emb, t)
        result_card(float(p[0]), float(cos[0]), truth=c["y"])

# ------------------------------------------------------------------ 2. your own photo
section(2, "Try your own photo")
st.markdown("<span class='note'>Upload any news photo and type a caption. Then try a second caption from a different "
            "story and watch the score move.</span>", unsafe_allow_html=True)
up = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp", "gif", "bmp", "tif", "tiff"],
                      accept_multiple_files=False)
caption = st.text_area("Caption", placeholder="e.g. Firefighters battle a wildfire near Los Angeles on Tuesday",
                       max_chars=1000, height=80)
go = st.button("Check the caption", type="primary", width="stretch")
if go:
    cap = " ".join(caption.split())
    img, err = (None, "Please upload a photo first.") if up is None else load_image(up.getvalue())
    if err:
        st.error(err)
    elif not cap:
        st.error("Please enter a caption.")
    elif not any(ch.isalpha() for ch in cap):
        st.error("The caption needs some words, not only numbers or symbols.")
    else:
        if len(cap.split()) < MIN_WORDS:
            st.warning(f"Short captions (under {MIN_WORDS} words) give the model little to go on, so treat this "
                       "score with extra caution. News captions are usually one full sentence.")
        try:
            clip = get_clip()
            with st.spinner("Scoring..."):
                I = clip.image(img)
                T, _ = clip.text(cap)
                if clip.n_tokens(cap) > 77:
                    st.warning("CLIP reads only the first ~70 words, so the end of this caption was ignored.")
                p, cos = get_scorer().score(I, T)
        except Exception as e:  # keep the page alive if the model download hiccups
            st.error("Something went wrong while scoring. Please try again in a moment.")
            st.caption(f"{type(e).__name__}: {e}")
        else:
            left, right = st.columns([2, 3], vertical_alignment="center")
            left.image(img, width="stretch")
            with right:
                st.markdown(f"<div class='cap' style='--c:{NAVY}; --bg:#f3f3ef'><b>CAPTION</b>“{html.escape(cap)}”</div>",
                            unsafe_allow_html=True)
                result_card(float(p[0]), float(cos[0]))
st.markdown("<div class='note'>The score is a prompt for human checking, not a verdict. It looks only at the photo and "
            "the caption, not at any facts outside them.</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ 3. threshold explorer
section(3, "Move the flag line")
st.markdown("<span class='note'>Every one of the 7,264 test pairs has a score. Drag the flag line to trade caught fakes "
            "against false alarms, and filter by how the fakes were made.</span>", unsafe_allow_html=True)
S, Y, M = get_test_scores()
kinds = {"All fakes": None, "Person swap": "person_sbert_text_text", "Scene swap": "scene_resnet_place",
         "Similar-text swap": "semantics_clip_text_text", "CLIP-matched swap (hardest)": "semantics_clip_text_image"}
kind = st.segmented_control("Swap type", list(kinds), default="All fakes", label_visibility="collapsed") or "All fakes"
thr = st.slider("Flag line", 0.20, 0.95, float(round(THR_REVIEW, 2)), 0.01)
sel = np.ones(len(S), bool) if kinds[kind] is None else (M == kinds[kind])
s_, y_ = S[sel], Y[sel]
tpr, fpr = float((s_[y_ == 1] >= thr).mean()), float((s_[y_ == 0] >= thr).mean())
prec50 = tpr / max(tpr + fpr, 1e-9)
prec5 = 0.05 * tpr / max(0.05 * tpr + 0.95 * fpr, 1e-9)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Fakes caught", f"{tpr:.0%}")
c2.metric("Real pairs flagged", f"{fpr:.0%}")
c3.metric("Flags correct", f"{prec50:.0%}", help="On this 50/50 test set.")
c4.metric("If 5% were fake", f"{prec5:.0%}", help="Share of flags that would be correct if only 5% of pairs were fake.")
import altair as alt
import pandas as pd
bins = np.linspace(0, 1, 21)
rows = []
for lab_, yy, col in [("Real pairs", 0, GREEN), ("Fake captions", 1, ORANGE)]:
    h, _ = np.histogram(s_[y_ == yy], bins=bins)
    rows += [{"score": (bins[i] + bins[i + 1]) / 2, "share": h[i] / max(h.sum(), 1), "pairs": lab_} for i in range(len(h))]
df = pd.DataFrame(rows)
area = alt.Chart(df).mark_area(opacity=0.45, interpolate="monotone").encode(
    x=alt.X("score:Q", title="Model score (0 = consistent, 1 = mismatch)", scale=alt.Scale(domain=[0, 1]),
          axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1], format=".2f", grid=False)),
    y=alt.Y("share:Q", title=None, axis=None, stack=None),
    color=alt.Color("pairs:N", scale=alt.Scale(domain=["Real pairs", "Fake captions"], range=[GREEN, ORANGE]),
                    legend=alt.Legend(orient="top", title=None)))
rule = alt.Chart(pd.DataFrame({"x": [thr]})).mark_rule(color=NAVY, strokeWidth=2.5).encode(x="x:Q")
band = alt.Chart(pd.DataFrame({"x": [thr], "x2": [1.0]})).mark_rect(color=ORANGE, opacity=0.08).encode(x="x:Q", x2="x2:Q")
st.altair_chart((band + area + rule).properties(height=230).configure_view(strokeWidth=0), width="stretch")
st.markdown(f"<span class='note'>The app uses {THR_REVIEW:.2f}, chosen on validation data to keep false alarms on real "
            f"pairs near 10%.</span>", unsafe_allow_html=True)

# ------------------------------------------------------------------ 3. how it works
section(4, "How it works")
st.markdown(f"""
<div class="box"><b>1 · Photo + caption → CLIP ViT-B/32</b> (pretrained, frozen): two vectors of 512 numbers each.<br>
<b>2 · Compare:</b> differences and products of the two vectors (2,049 features).<br>
<b>3 · + adapter &amp; checks</b> (15 swap-aware features): is this caption a suspiciously good match for this photo,
compared with thousands of other photos and captions?<br>
<b>4 · LightGBM</b> turns all 2,064 features into a score from 0 (consistent) to 1 (mismatch). Flag line {THR_REVIEW:.2f}.</div>
""", unsafe_allow_html=True)
with st.expander("The 15 swap-aware checks, in plain words"):
    st.markdown("""
- **Rank:** do any of 25,000 training captions fit the photo better than this one? And the same for photos.
  The reference pool comes from the **training data only**.
- **Hubness + CSLS:** discount photos and captions that match everything.
- **Adapter (4 of the 15):** the same checks on a small layer trained on CLIP's vectors. CLIP itself stays frozen.
  When each group is shuffled, **most of the gain comes from the adapter**; rank checks matter more on CLIP-matched
  fakes, consistent with the dataset shortcut.
""")
with st.expander("Results in detail"):
    st.markdown("""
- **Biggest gain on the hardest fakes (CLIP-matched swaps): AUC 0.63 → 0.73** with the adapter & checks added to
  CLIP features. Raw CLIP similarity scores **0.46** there, below chance by design: these fakes were picked because
  CLIP rates them a good fit. This gain is **partly the dataset shortcut**; **transfer is untested**.
- **Frozen CLIP + adapter + rank checks: 0.82 AUC overall.** Full test split (7,264 pairs): **73.5% accuracy**
  (95% CI 72.5 to 74.4), against 60% for the original CLIP baseline and 66% for humans. Web-search methods reach 85 to 93%.
- At the 10% false-alarm setting, **84% of flags are correct** on the 50/50 test set; calibration error **0.022**.
- **Closest work:** MUSE (Papadopoulos et al. 2025) also feeds CLIP similarities to simple classifiers; with the larger
  ViT-L/14 and no web evidence it reaches 80.7%.
""")
with st.expander("Limitations"):
    st.markdown("""
- NewsCLIPpings was filtered with the same CLIP ViT-B/32 used here, so the checks may partly learn how the dataset
  was built. Papadopoulos et al. (2025) show that such shortcuts can inflate scores.
- Precision depends on how common fakes are: if only 5% of pairs were fake, about 21% of flags would be correct.
- Trained on English news captions; memes, screenshots, artwork or other languages are less reliable. CLIP reads only
  the first 77 tokens of a caption, and the model can't check facts (dates, places, who is who) that aren't visible
  in the photo (try the Prince George photo above).
- Built as a triage aid for fact-checkers, not a verdict.
""")

st.markdown(f"""<div class="foot">DATA5500 Senior Design, Fall 2026 · Mohamed Mohamed · Advisor: Dr. Weijie Pang ·
<a href="{REPO}">Code and results on GitHub</a><br>Data: NewsCLIPpings (Luo et al. 2021), VisualNews (Liu et al. 2021).
CLIP: Radford et al. 2021.</div>""", unsafe_allow_html=True)
