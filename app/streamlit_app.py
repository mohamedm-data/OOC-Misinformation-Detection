"""Live demo: is this caption consistent with this photo?

Run locally:  streamlit run app/streamlit_app.py
Model: the locked swap-aware LightGBM (step 11) on frozen CLIP ViT-B/32 embeddings.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ooc_model import ASSETS, THR_FLAG, THR_REVIEW, ClipEncoder, SwapScorer, verdict  # noqa: E402

Image.MAX_IMAGE_PIXELS = 60_000_000          # refuse decompression bombs
MAX_BYTES = 15 * 1024 * 1024
MIN_WORDS = 4
SWAP_NAMES = {"person_sbert_text_text": "person swap", "scene_resnet_place": "scene swap",
              "semantics_clip_text_text": "similar-text swap", "semantics_clip_text_image": "CLIP-matched swap"}

st.set_page_config(page_title="Out-of-context image-caption detector", page_icon="🔎", layout="centered")


@st.cache_resource(show_spinner="Loading the model (first visit only)...")
def get_scorer():
    return SwapScorer()


@st.cache_resource(show_spinner="Loading CLIP ViT-B/32 (first visit only, about 30 seconds)...")
def get_clip():
    return ClipEncoder()


@st.cache_data
def get_presets():
    meta = json.load(open(ASSETS / "presets.json"))
    e = np.load(ASSETS / "presets.npz")
    return meta, e["img"].astype(np.float32), e["txt"].astype(np.float32)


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


def show_result(p, cos, truth=None):
    kind, text = verdict(p)
    consistency = 1.0 - p
    box = {"flag": st.error, "review": st.warning, "ok": st.success}[kind]
    box(f"**{text}**")
    c1, c2 = st.columns(2)
    c1.metric("Mismatch score", f"{p:.2f}", help="Model probability that the caption is out of context (0 to 1).")
    c2.metric("Consistency score", f"{consistency:.2f}", help="1 minus the mismatch score.")
    st.progress(float(np.clip(p, 0, 1)))
    st.caption(f"Flagged at {THR_REVIEW:.2f} or above (about 10% false alarms on genuine pairs); strong flag at "
               f"{THR_FLAG:.2f} (about 5%). Raw CLIP cosine similarity: {cos:.3f}.")
    if truth is not None:
        st.caption(f"Ground truth in NewsCLIPpings: **{'out of context' if truth else 'genuine'}**.")


st.title("🔎 Out-of-context image-caption detector")
st.write("**The photo is real. Is the caption?** Upload a news photo and a caption to get a consistency score "
         "from frozen CLIP, a small adapter and swap-aware checks, trained on 71,072 news photo-caption pairs (NewsCLIPpings).")
st.info("This score is a prompt for human checking, not a verdict. It looks only at the photo and the caption, "
        "not at any facts outside them.", icon="ℹ️")

tab_try, tab_ex, tab_about = st.tabs(["Try your own", "Examples", "How it works"])

with tab_try:
    up = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp", "gif", "bmp", "tif", "tiff"],
                          accept_multiple_files=False)
    caption = st.text_area("Caption", placeholder="e.g. Firefighters battle a wildfire near Los Angeles on Tuesday",
                           max_chars=1000, height=90)
    go = st.button("Check consistency", type="primary", width="stretch")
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
                st.warning(f"Short captions (under {MIN_WORDS} words) give the model little to go on, so treat "
                           "this score with extra caution. News captions are usually one full sentence.")
            try:
                clip = get_clip()
                with st.spinner("Scoring..."):
                    I = clip.image(img)
                    T, n_tok = clip.text(cap)
                    if clip.n_tokens(cap) > 77:
                        st.warning("CLIP reads only the first ~70 words, so the end of this caption was ignored.")
                    p, cos = get_scorer().score(I, T)
            except Exception as e:  # keep the page alive if the model download hiccups
                st.error("Something went wrong while scoring. Please try again in a moment.")
                st.caption(f"{type(e).__name__}: {e}")
            else:
                left, right = st.columns([2, 3])
                left.image(img, width="stretch")
                with right:
                    show_result(float(p[0]), float(cos[0]))
                st.caption("Tip: keep the photo and try a second, unrelated caption to see the score move.")

with tab_ex:
    st.write("Real pairs from the held-out NewsCLIPpings test set. The first is the example on the poster; the "
             "others show one news photo with its genuine caption and with a caption reused from a different "
             "story. The photos are BBC News images (via VisualNews) that can't be redistributed here, so only "
             "the captions are shown; the scores use the stored CLIP embeddings of the real photos.")
    meta, PI, PT = get_presets()
    groups = list(dict.fromkeys(m["group"] for m in meta))
    g = st.selectbox("Example", groups)
    rows = [i for i, m in enumerate(meta) if m["group"] == g]
    st.markdown(f"**Photo (not shown):** {meta[rows[0]]['photo']}")
    p_all, cos_all = get_scorer().score(PI[rows], PT[rows])
    for j, i in enumerate(rows):
        with st.container(border=True):
            swap = "" if not meta[i]["y"] else f" · swap type: {SWAP_NAMES.get(meta[i]['method'], meta[i]['method'])}"
            st.markdown(f"*{meta[i]['label'].capitalize()}{swap}:* “{meta[i]['caption']}”")
            show_result(float(p_all[j]), float(cos_all[j]), truth=meta[i]["y"])

with tab_about:
    st.markdown(f"""
#### The problem
Out-of-context misinformation pairs an authentic, unedited photo with a caption from a different story. Pixel
forensics find nothing, because no pixel changed. This model checks whether the photo and the caption *mean* the
same thing.

#### How it works
1. **Photo + caption** go through **CLIP ViT-B/32**, frozen and pretrained, giving two vectors of 512 numbers each.
2. **Compare:** the two vectors, their differences and their products (2,049 numbers).
3. **+ adapter & checks** (15 swap-aware features), in plain words:
   - **Rank:** do any of 25,000 training captions fit the photo better than this one, and the same for photos?
     The reference pool comes from the **training data only**.
   - **Hubness + CSLS:** discount photos and captions that match everything.
   - **Adapter (4 of the 15):** the same checks on a small layer trained on CLIP's vectors. CLIP itself stays
     frozen. When each group is shuffled, **most of the gain comes from the adapter**; rank checks matter more on
     CLIP-matched fakes, consistent with the dataset shortcut.
4. **LightGBM** turns all of this into a mismatch score. A pair is **flagged at {THR_REVIEW:.2f}** or above
   (about 10% false alarms on genuine pairs), and **strongly flagged at {THR_FLAG:.2f}** (about 5%).

#### Results
- **Biggest gain on the hardest fakes (CLIP-matched swaps): AUC 0.63 → 0.73** with the adapter & checks added
  to CLIP features. Raw
  CLIP similarity scores **0.46** there, below chance by design: these fakes were picked because CLIP rates them a good fit.
  This gain is **partly the dataset shortcut** (see Limitations); **transfer is untested**.
- **Frozen CLIP + adapter + rank checks: 0.82 AUC overall.** On the full test split (7,264 pairs): **73.5% accuracy** (95% CI 72.5 to 74.4), against
  60% for the original CLIP baseline and 66% for humans. Web-search methods reach 85 to 93%.
- At the 10% false-alarm setting, **84% of flags are correct** on the 50/50 test set, and the scores are well
  calibrated (**calibration error 0.022**).
- **Closest work:** MUSE (Papadopoulos et al. 2025) also feeds CLIP similarities to simple classifiers; with the
  larger ViT-L/14 and no web evidence it reaches 80.7%.

#### Limitations
- NewsCLIPpings was filtered with the same CLIP ViT-B/32 used here, so the checks may partly learn how the
  dataset was built. Papadopoulos et al. (2025) show that such shortcuts can inflate scores.
- Precision depends on how common fakes are: if only 5% of pairs were fake, about 21% of flags would be correct.
- Trained on English news captions; memes, screenshots, artwork or other languages are less reliable. CLIP
  reads only the first 77 tokens of a caption, and the model can't check facts (dates, places) that aren't
  visible in the photo.
- **The score is a prompt for human checking, not a verdict.**

DATA5500 Senior Design, Fall 2026 · Mohamed Mohamed · Advisor: Dr. Weijie Pang ·
[Code and report on GitHub](https://github.com/mohamedm-data/OOC-Misinformation-Detection)
""")
