"""Caption Check: a try-it demo of the out-of-context caption detector.

Run locally:  streamlit run app/streamlit_app.py
Upload (or take) a photo, type the caption that ran with it, and the model scores how likely it is
that the caption is out of context. Model and features live in ooc_model.py; result cards in ui/results.py.
"""
import hashlib
import html
import sys
import traceback
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ooc_model import MAX_CAPTIONS, THR_FLAG, THR_REVIEW, Detector, check_caption, load_image  # noqa: E402
from ui.results import render_results  # noqa: E402
from ui.style import LOGO_SVG, inject_css  # noqa: E402

REPO = "https://github.com/mohamedm-data/OOC-Misinformation-Detection"

st.set_page_config(page_title="Caption Check", page_icon=":material/fact_check:", layout="centered")
inject_css()

ss = st.session_state
ss.setdefault("cap_ids", [0])       # stable ids of the caption boxes on screen
ss.setdefault("next_cap", 1)
ss.setdefault("attempted", False)   # show blocking errors only after the first Analyze press
ss.setdefault("run", False)         # set by the Analyze button, consumed below the input card
ss.setdefault("last", None)         # last successful analysis: {"img", "results", "sig"}


@st.cache_resource(show_spinner="Loading the model, about 30 seconds the first time.")
def get_detector():
    return Detector()


def add_caption():
    if len(ss.cap_ids) < MAX_CAPTIONS:
        ss.cap_ids.append(ss.next_cap)
        ss.next_cap += 1


def remove_caption(cid):
    if cid in ss.cap_ids and len(ss.cap_ids) > 1:
        ss.cap_ids.remove(cid)
        ss.pop(f"cap_{cid}", None)


def request_run():
    ss.attempted = True
    ss.run = True


def step(n, title):
    st.markdown(f'<div class="cc-step"><span class="n">{n}</span><span class="t">{title}</span></div>',
                unsafe_allow_html=True)


def note(cls, text):
    st.markdown(f'<div class="{cls}">{html.escape(text)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- header
st.markdown(f"""
<div class="cc-head">
  <div class="cc-brand"><div class="cc-logo">{LOGO_SVG}</div><span class="cc-name">Caption Check</span>
    <span class="cc-tag">Out-of-context detector</span></div>
  <h1 class="cc-title">Is this caption really about this photo?</h1>
  <p class="cc-sub">Upload a news photo, paste its caption, and get a mismatch score in a few seconds.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- input card
img, img_bytes, photo_error = None, None, None
captions = []   # (cid, cleaned text or None, error or None)

with st.container(border=True, key="cc_card_input"):
    left, right = st.columns([1, 1], gap="large", vertical_alignment="top")

    with left:
        step(1, "Photo")
        use_cam = st.toggle("Use camera", key="cc_cam")
        if use_cam:
            shot = st.camera_input("Take a photo", key="cc_camera", label_visibility="collapsed")
        else:
            shot = st.file_uploader("Upload a photo", key="cc_upload", label_visibility="collapsed",
                                    type=["jpg", "jpeg", "png", "webp", "gif", "bmp", "tif", "tiff"])
        if shot is not None:
            img_bytes = shot.getvalue()
            img, photo_error = load_image(img_bytes)
            if photo_error:
                note("cc-err", photo_error)
            elif not use_cam:
                with st.container(key="cc_preview"):
                    st.image(img, width="stretch")
        elif ss.attempted:
            note("cc-err", "Add a photo first: upload one or switch on the camera.")

    with right:
        step(2, "Caption")
        multi = len(ss.cap_ids) > 1
        for k, cid in enumerate(ss.cap_ids):
            if multi:
                with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
                    st.markdown(f'<div class="cc-caplabel">Caption {k + 1}</div>', unsafe_allow_html=True)
                    st.button("Remove", key=f"cc_rm_{cid}", type="tertiary", on_click=remove_caption, args=(cid,))
            raw = st.text_area(f"Caption {k + 1}", key=f"cap_{cid}", height=110, label_visibility="collapsed",
                               placeholder="Paste or type the caption that ran with the photo")
            text, err, warns = check_caption(raw or "")
            if err and (ss.attempted or (raw or "").strip()):
                note("cc-err", err)
            for w in warns:
                note("cc-warn", w)
            captions.append((cid, text, err))
        if len(ss.cap_ids) < MAX_CAPTIONS:
            st.button("+ Compare another caption", key="cc_add", type="tertiary", on_click=add_caption)

    st.button("Analyze", key="cc_analyze", type="primary", width="stretch", on_click=request_run)

valid_caps = [t for _, t, e in captions if t and not e]
ready = img is not None and not photo_error and captions and all(t and not e for _, t, e in captions)
sig = None
if img_bytes is not None:
    sig = hashlib.sha1(img_bytes + "\x00".join(valid_caps).encode()).hexdigest()

# ---------------------------------------------------------------- analysis + results
if ss.run:
    ss.run = False
    if ready:
        try:
            detector = get_detector()
            with st.spinner("Checking the caption against the photo..."):
                results = detector.analyze(img, valid_caps)
            ss.last = {"img": img, "results": results, "sig": sig}
            ss.attempted = False
        except Exception:
            traceback.print_exc()
            st.error("Sorry, the model could not analyze this pair. Please try again, or try a different photo.")

if ss.last:
    st.markdown('<div class="cc-section">Result</div>', unsafe_allow_html=True)
    if ss.last["sig"] != sig:
        note("cc-stale", "You changed the photo or caption. Press Analyze to update this result.")
    render_results(ss.last["img"], ss.last["results"])

# ---------------------------------------------------------------- about
st.markdown('<div class="cc-section">About the model</div>', unsafe_allow_html=True)
with st.expander("How it works"):
    st.markdown(f"""
<ol class="cc-steps">
  <li>CLIP, an AI model that learned from millions of image and text pairs, turns the photo and the caption into
      numeric fingerprints.</li>
  <li>It checks how well the two fingerprints match, and whether thousands of other real news captions fit this
      photo better than yours (and other photos fit your caption better).</li>
  <li>A small decision-tree model, trained on real news pairs and pairs with swapped captions, turns those signals
      into a mismatch score from 0 to 1.</li>
  <li>Scores above {THR_REVIEW:.2f} are flagged for a closer look, above {THR_FLAG:.2f} strongly flagged. Real pairs
      get flagged by mistake about 10% and 5% of the time.</li>
</ol>
<div class="cc-stats"><span class="cc-stat">ROC-AUC <b>0.82</b></span>
  <span class="cc-stat"><b>73.5%</b> accuracy on <b>7,264</b> test pairs</span></div>
""", unsafe_allow_html=True)

with st.expander("Limits"):
    st.markdown("""
<ul class="cc-limits">
  <li>Trained on English news captions from 2000s and 2010s outlets. Other languages, eras and styles are untested.</li>
  <li>The test set was built with the same CLIP model, so part of the gain on the hardest fakes may be a dataset
      shortcut. How well it transfers to other data is untested.</li>
  <li>When fakes are rare, most flags are false alarms: if 5% of captions were out of context, only about 21% of
      flags would be real.</li>
  <li>It can only judge what is visible. It cannot check names, dates or places that the photo does not show.</li>
  <li>A prompt for human checking, not a verdict.</li>
</ul>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- footer
st.markdown(f"""
<div class="cc-foot">Built by Mohamed Mohamed for DATA5500 Senior Design, Wentworth Institute of Technology.<br>
Advisor: Dr. Weijie Pang. <a href="{REPO}" target="_blank" rel="noopener">Code on GitHub</a></div>
""", unsafe_allow_html=True)
