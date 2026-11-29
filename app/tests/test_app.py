"""Tests for the demo app (contract: /tmp/rebuild/CONTRACT.md).

Run: cd <repo> && python -m pytest app/tests -q
CLIP is stubbed (OOC_STUB_CLIP=1, set in conftest.py) because the weights download from Hugging Face.
"""
import io
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import APP_DIR, APP_FILE, ROOT, encode, scene

CAP = "Firefighters battle a wildfire near homes outside Los Angeles on Tuesday"
CAP2 = "The prime minister speaks to reporters outside parliament in London"
CAP3 = "A football team celebrates winning the championship trophy in Madrid"
KEYS = {"caption", "p", "consistency", "level", "cos", "truncated", "evidence", "elapsed_ms"}
EVIDENCE_KEYS = {"caption_rank", "photo_rank", "csls", "adapter_cos"}
LEVELS = {"consistent", "flag", "strong_flag"}
QUIET_LINE = "A prompt for human checking, not a verdict"


# --------------------------------------------------------------------------- constants and stub CLIP

def test_constants(ooc):
    assert ooc.THR_FLAG == pytest.approx(0.7319079472449423, abs=0)
    assert ooc.THR_REVIEW == pytest.approx(0.6503297375494236, abs=0)
    assert ooc.THR_REVIEW < ooc.THR_FLAG
    assert ooc.MAX_CAPTIONS == 3


def test_make_clip_uses_stub_and_is_deterministic(ooc, rgb_image):
    clip = ooc.make_clip()
    assert type(clip).__name__ == "StubClip"
    a, b = clip.image(rgb_image), clip.image(rgb_image)
    assert a.shape == (512,) and np.allclose(a, b)
    assert np.linalg.norm(a) == pytest.approx(1.0, abs=1e-4)
    t, n = clip.text(CAP)
    assert t.shape == (512,) and np.linalg.norm(t) == pytest.approx(1.0, abs=1e-4)
    assert isinstance(n, int) and n > 0
    assert np.allclose(t, clip.text(CAP)[0])
    assert not np.allclose(t, clip.text(CAP2)[0])
    assert isinstance(clip.n_tokens(CAP), int)


# --------------------------------------------------------------------------- load_image

def _ok(ooc, data):
    img, err = ooc.load_image(data)
    assert err is None, err
    assert isinstance(img, Image.Image) and img.mode == "RGB"
    return img


@pytest.mark.parametrize("fmt,mode,kw", [
    ("JPEG", "RGB", {"quality": 90}),
    ("PNG", "RGBA", {}),
    ("GIF", "P", {}),
    ("WEBP", "RGB", {}),
    ("TIFF", "CMYK", {}),
    ("BMP", "L", {}),
    ("PNG", "LA", {}),
    ("PNG", "I;16", {}),
])
def test_load_image_formats(ooc, fmt, mode, kw):
    im = scene().convert(mode) if mode not in ("I;16",) else Image.new("I;16", (320, 240), 30000)
    img = _ok(ooc, encode(im, fmt, **kw))
    assert img.size == (320, 240)


def test_load_image_transparency_goes_on_white(ooc):
    im = Image.new("RGBA", (64, 64), (255, 0, 0, 0))
    img = _ok(ooc, encode(im, "PNG"))
    assert img.getpixel((10, 10)) == (255, 255, 255)


def test_load_image_exif_rotation(ooc):
    im = scene((300, 200))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW on display
    img = _ok(ooc, encode(im, "JPEG", exif=exif.tobytes()))
    assert img.size == (200, 300)


def test_load_image_animated_gif_first_frame(ooc):
    frames = [Image.new("RGB", (80, 60), c) for c in ((200, 0, 0), (0, 200, 0), (0, 0, 200))]
    b = io.BytesIO()
    frames[0].save(b, "GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)
    img = _ok(ooc, b.getvalue())
    r, g, bl = img.getpixel((40, 30))
    assert r > 150 and g < 60 and bl < 60


@pytest.mark.parametrize("name,data", [
    ("corrupt", b"\xff\xd8\xff\xe0not really a jpeg at all"),
    ("empty", b""),
    ("text", b"hello, this is a text file"),
])
def test_load_image_unreadable(ooc, name, data):
    img, err = ooc.load_image(data)
    assert img is None and isinstance(err, str) and err
    if data:
        assert "HEIC" in err


def test_load_image_too_small(ooc):
    img, err = ooc.load_image(encode(Image.new("RGB", (5, 5), 128), "PNG"))
    assert img is None and isinstance(err, str) and err


def test_load_image_over_15mb(ooc):
    data = encode(Image.new("RGB", (64, 64), 128), "PNG") + b"\0" * (15 * 1024 * 1024 + 10)
    img, err = ooc.load_image(data)
    assert img is None and isinstance(err, str) and err


def test_load_image_decompression_bomb(ooc):
    data = encode(Image.new("L", (8000, 8000), 0), "PNG")  # 64 MP, a few hundred KB on disk
    assert len(data) < 15 * 1024 * 1024
    img, err = ooc.load_image(data)
    assert img is None and isinstance(err, str) and err


def test_load_image_errors_are_one_friendly_sentence(ooc):
    for data in (b"junk", encode(Image.new("RGB", (5, 5)), "PNG")):
        _, err = ooc.load_image(data)
        assert "Traceback" not in err and "\n" not in err.strip() and len(err) < 300


# --------------------------------------------------------------------------- check_caption

@pytest.mark.parametrize("text", ["", "   \n\t  ", "!!! 123 ???", "--- ... ###", "2024"])
def test_check_caption_blocking(ooc, text):
    cleaned, err, warns = ooc.check_caption(text)
    assert cleaned is None and isinstance(err, str) and err
    assert isinstance(warns, list)


def test_check_caption_clean_ok(ooc):
    cleaned, err, warns = ooc.check_caption("   " + CAP + "  \n")
    assert err is None and cleaned == CAP and warns == []


def test_check_caption_two_words_warns(ooc):
    cleaned, err, warns = ooc.check_caption("Obama speaks")
    assert err is None and cleaned == "Obama speaks" and len(warns) >= 1


def test_check_caption_200_words_warns(ooc):
    cleaned, err, warns = ooc.check_caption(" ".join(["word"] * 200))
    assert err is None and cleaned and len(warns) >= 1


@pytest.mark.parametrize("text", [
    "Пожарные тушат лесной пожар недалеко от Лос-Анджелеса во вторник",
    "消防员周二在洛杉矶附近扑灭山火并保护居民的房屋",
    "رجال الإطفاء يكافحون حريقا بالقرب من لوس أنجلوس يوم الثلاثاء",
])
def test_check_caption_non_english_warns(ooc, text):
    cleaned, err, warns = ooc.check_caption(text)
    assert err is None and cleaned and len(warns) >= 1


def test_check_caption_return_types(ooc):
    for t in ("", CAP, "Obama", "word " * 200):
        out = ooc.check_caption(t)
        assert isinstance(out, tuple) and len(out) == 3
        assert all(isinstance(w, str) and w for w in out[2])


# --------------------------------------------------------------------------- Detector

def _check_result(ooc, r, caption):
    assert KEYS <= set(r), set(r) ^ KEYS
    assert r["caption"] == caption
    assert 0.0 <= r["p"] <= 1.0
    assert r["consistency"] == pytest.approx(1 - r["p"], abs=1e-9)
    assert r["level"] in LEVELS
    expected = ("strong_flag" if r["p"] >= ooc.THR_FLAG else "flag" if r["p"] >= ooc.THR_REVIEW else "consistent")
    assert r["level"] == expected
    assert -1.0001 <= r["cos"] <= 1.0001
    assert isinstance(r["truncated"], (bool, np.bool_))
    assert r["elapsed_ms"] >= 0
    ev = r["evidence"]
    assert EVIDENCE_KEYS <= set(ev)
    assert 0.0 <= ev["caption_rank"] <= 1.0 and 0.0 <= ev["photo_rank"] <= 1.0
    for k in EVIDENCE_KEYS:
        assert np.isfinite(ev[k])


def test_embed_image(detector, rgb_image):
    e = detector.embed_image(rgb_image)
    assert e.shape == (512,) and np.linalg.norm(e) == pytest.approx(1.0, abs=1e-4)


def test_analyze_single(ooc, detector, rgb_image):
    res = detector.analyze(rgb_image, [CAP])
    assert isinstance(res, list) and len(res) == 1
    _check_result(ooc, res[0], CAP)
    assert res[0]["truncated"] is False or not res[0]["truncated"]


def test_analyze_compare_ordered(ooc, detector, rgb_image):
    caps = [CAP, CAP2, CAP3]
    res = detector.analyze(rgb_image, caps)
    assert [r["caption"] for r in res] == caps
    for r, c in zip(res, caps):
        _check_result(ooc, r, c)
    # batch and one-at-a-time agree, and order does not change scores
    for r, c in zip(res, caps):
        assert detector.analyze(rgb_image, [c])[0]["p"] == pytest.approx(r["p"], abs=1e-9)
    rev = detector.analyze(rgb_image, caps[::-1])
    assert [r["p"] for r in rev] == pytest.approx([r["p"] for r in res[::-1]], abs=1e-9)


def test_analyze_deterministic(detector, rgb_image):
    a = detector.analyze(rgb_image, [CAP])[0]
    b = detector.analyze(rgb_image.copy(), [CAP])[0]
    assert a["p"] == pytest.approx(b["p"], abs=1e-12) and a["cos"] == pytest.approx(b["cos"], abs=1e-12)


def test_analyze_long_caption_truncated(ooc, detector, rgb_image):
    cap = " ".join(["protesters gather downtown"] * 70)
    r = detector.analyze(rgb_image, [cap])[0]
    _check_result(ooc, r, cap)
    assert r["truncated"]


def test_analyze_edge_captions(ooc, detector, rgb_image):
    caps = ["Obama speaks", "Пожарные тушат лесной пожар недалеко от Лос-Анджелеса"]
    for r, c in zip(detector.analyze(rgb_image, caps), caps):
        _check_result(ooc, r, c)


def test_analyze_after_load_image_every_format(ooc, detector):
    for fmt, mode in [("PNG", "RGBA"), ("GIF", "P"), ("TIFF", "CMYK"), ("BMP", "L"), ("WEBP", "RGB")]:
        img, err = ooc.load_image(encode(scene().convert(mode), fmt))
        assert err is None, (fmt, err)
        _check_result(ooc, detector.analyze(img, [CAP])[0], CAP)


def test_detector_injectable_clip(ooc, rgb_image):
    det = ooc.Detector(clip=ooc.make_clip())
    _check_result(ooc, det.analyze(rgb_image, [CAP])[0], CAP)


# --------------------------------------------------------------------------- render_results (via AppTest.from_function)

def _fake_result(caption, p, ooc_level=None):
    level = "strong_flag" if p >= 0.7319079472449423 else "flag" if p >= 0.6503297375494236 else "consistent"
    return {"caption": caption, "p": p, "consistency": 1 - p, "level": level, "cos": 0.27, "truncated": False,
            "evidence": {"caption_rank": 0.12, "photo_rank": 0.4, "csls": 0.01, "adapter_cos": 0.31},
            "elapsed_ms": 42.0}


def _render_app(n):
    import sys
    sys.path.insert(0, APP_DIR_STR)  # noqa: F821  (injected below)
    from PIL import Image as _I
    from ui.results import render_results
    caps = ["A wildfire burns near homes in California", "The prime minister speaks in London",
            "A football team celebrates a title"]
    ps = [0.2, 0.69, 0.9]
    res = []
    for c, p in zip(caps[:n], ps[:n]):
        lvl = "strong_flag" if p >= 0.7319079472449423 else "flag" if p >= 0.6503297375494236 else "consistent"
        res.append({"caption": c, "p": p, "consistency": 1 - p, "level": lvl, "cos": 0.27, "truncated": p > 0.8,
                    "evidence": {"caption_rank": 0.12, "photo_rank": 0.4, "csls": 0.01, "adapter_cos": 0.31},
                    "elapsed_ms": 42.0})
    render_results(_I.new("RGB", (320, 240), (120, 160, 200)), res)


def _walk(node):
    yield node
    ch = getattr(node, "children", None)
    if isinstance(ch, dict):
        for c in ch.values():
            yield from _walk(c)


def page_text(at):
    """Everything the page shows as text (markdown/HTML/captions/alerts/metrics/labels)."""
    out = []
    for n in _walk(at._tree):
        for attr in ("value", "label", "body"):
            try:
                v = getattr(n, attr, None)
            except Exception:
                v = None
            if isinstance(v, str):
                out.append(v)
        proto = getattr(n, "proto", None)
        if proto is not None and type(n).__name__ in ("UnknownElement", "Html", "Element"):
            out.append(str(proto))
    return "\n".join(out)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_render_results(n):
    from streamlit.testing.v1 import AppTest
    import textwrap, inspect
    src = "APP_DIR_STR = %r\n" % str(APP_DIR) + textwrap.dedent(inspect.getsource(_render_app)) + "\n_render_app(%d)\n" % n
    at = AppTest.from_string(src, default_timeout=60).run()
    assert not at.exception, at.exception
    txt = page_text(at)
    assert QUIET_LINE.lower() in txt.lower()
    assert not EMOJI.search(txt), EMOJI.findall(txt)
    if n == 1:
        assert "consistent" in txt.lower()


# --------------------------------------------------------------------------- AppTest end to end

def new_app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP_FILE), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    return at


def button(at, word):
    for b in at.button:
        if word.lower() in (b.label or "").lower():
            return b
    raise AssertionError(f"no button containing {word!r}: {[b.label for b in at.button]}")


def caption_boxes(at):
    boxes = list(at.text_area) or list(at.text_input)
    assert boxes, "no caption input"
    return boxes


def analyze(at, upload, captions):
    if upload is not None:
        at.file_uploader[0].set_value(upload)
    for i, c in enumerate(captions):
        if i > 0 and len(caption_boxes(at)) <= i:
            button(at, "compare").click()
            at.run()
            assert not at.exception, at.exception
        caption_boxes(at)[i].input(c)
    button(at, "analyze").click()
    at.run()
    assert not at.exception, at.exception
    return at


def _md(at):
    """Values of every markdown and st.html element on the page."""
    out = []
    for n in _walk(at._tree):
        if type(n).__name__ in ("Markdown", "Html", "Caption"):
            v = getattr(n, "value", None)
            if isinstance(v, str):
                out.append(v)
    return out


def errors(at):
    """st.error messages plus the app's inline error notes (markdown with an *err* CSS class)."""
    return [e.value for e in at.error] + [m for m in _md(at) if re.search(r'class="[^"]*\berr\b|class="[^"]*-err\b', m)]


def warnings_(at):
    return [e.value for e in at.warning] + [m for m in _md(at) if re.search(r'class="[^"]*-warn\b', m)]


def alerts(at):
    return errors(at) + warnings_(at)


def result_shown(at):
    """render_results output is on the page (its HTML uses the oocr- CSS prefix and the quiet footnote)."""
    md = [m for m in _md(at) if "<style" not in m[:20] or "oocr-" in m]
    return any("oocr-" in m for m in md) and any(QUIET_LINE in m and "cc-limits" not in m for m in md)


def test_app_initial_page():
    at = new_app()
    assert len(at.file_uploader) >= 1
    button(at, "analyze")
    assert not result_shown(at)
    assert not errors(at)


def test_app_end_to_end_single(jpeg_bytes):
    at = analyze(new_app(), ("scene.jpg", jpeg_bytes, "image/jpeg"), [CAP])
    assert result_shown(at), page_text(at)[:2000]
    assert not errors(at), alerts(at)
    # the result survives an unrelated rerun
    at.run()
    assert result_shown(at)


@pytest.mark.parametrize("fmt,mode,mime", [("PNG", "RGBA", "image/png"), ("WEBP", "RGB", "image/webp"),
                                           ("GIF", "P", "image/gif")])
def test_app_other_formats(fmt, mode, mime):
    data = encode(scene().convert(mode), fmt)
    at = analyze(new_app(), ("photo." + fmt.lower(), data, mime), [CAP])
    assert result_shown(at) and not errors(at), alerts(at)


def test_app_compare_three(jpeg_bytes):
    at = analyze(new_app(), ("scene.jpg", jpeg_bytes, "image/jpeg"), [CAP, CAP2, CAP3])
    assert result_shown(at), page_text(at)[:2000]
    txt = page_text(at)
    for c in (CAP, CAP2, CAP3):
        assert c[:30] in txt
    # capped at MAX_CAPTIONS caption boxes: the compare button is gone or disabled
    assert len(caption_boxes(at)) == 3
    assert all(b.disabled for b in at.button if "compare" in (b.label or "").lower())


def test_app_no_image_errors():
    at = analyze(new_app(), None, [CAP])
    assert not result_shown(at)
    assert errors(at)


@pytest.mark.parametrize("name,data,mime", [
    ("broken.jpg", b"\xff\xd8\xff\xe0not really a jpeg", "image/jpeg"),
    ("tiny.png", encode(Image.new("RGB", (5, 5), 128), "PNG"), "image/png"),
])
def test_app_bad_image_errors(name, data, mime):
    at = analyze(new_app(), (name, data, mime), [CAP])
    assert errors(at), alerts(at)
    assert not result_shown(at)


@pytest.mark.parametrize("cap", ["   \n  ", "!!! 123 ???"])
def test_app_bad_caption_errors(jpeg_bytes, cap):
    at = analyze(new_app(), ("scene.jpg", jpeg_bytes, "image/jpeg"), [cap])
    assert errors(at), alerts(at)
    assert not result_shown(at)


@pytest.mark.parametrize("cap", ["Obama", " ".join(["word"] * 200),
                                 "Пожарные тушат лесной пожар недалеко от Лос-Анджелеса"])
def test_app_caption_warnings_still_score(jpeg_bytes, cap):
    at = analyze(new_app(), ("scene.jpg", jpeg_bytes, "image/jpeg"), [cap])
    assert result_shown(at), alerts(at)
    assert not errors(at), alerts(at)
    assert warnings_(at)


def test_app_has_how_it_works_and_footer():
    at = new_app()
    txt = page_text(at)
    labels = " ".join(e.label for e in at.expander).lower()
    assert "how it works" in labels and "limit" in labels
    for s in ("Mohamed Mohamed", "DATA5500", "Wentworth", "Weijie Pang",
              "github.com/mohamedm-data/OOC-Misinformation-Detection"):
        assert s in txt, s


# --------------------------------------------------------------------------- no emoji anywhere

EMOJI = re.compile("[" + "".join(f"{chr(a)}-{chr(b)}" for a, b in [(0x1F300, 0x1FAFF), (0x2600, 0x27BF), (0x1F000, 0x1F2FF)]) + chr(0xFE0F) + "]")


def _scanned_files():
    files = sorted(p for p in APP_DIR.rglob("*.py") if "__pycache__" not in p.parts)
    files += [ROOT / ".streamlit" / "config.toml", APP_DIR / "README.md"]
    return files


@pytest.mark.parametrize("path", _scanned_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_emoji(path):
    if not path.exists():
        pytest.skip(f"{path} missing")
    bad = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        for m in EMOJI.finditer(line):
            bad.append(f"{path.name}:{i}: U+{ord(m.group()):04X}")
    assert not bad, bad


def test_page_icon_not_emoji():
    src = APP_FILE.read_text(encoding="utf-8")
    m = re.search(r"page_icon\s*=\s*([\"'])(.*?)\1", src)
    if m:
        icon = m.group(2)
        assert not EMOJI.search(icon), icon
        assert not icon.startswith(":") or icon.startswith(":material/"), icon  # emoji shortcodes like :mag:


# --------------------------------------------------------------------------- numerical parity with recorded scores

FULL = Path("/mnt/user-data/uploads/DATA5500/data/full_export")
STEP9 = ROOT / "outputs" / "metrics" / "step9_scores.npz"
FULL_SCORES = APP_DIR / "assets" / "test_scores.npz"


@pytest.fixture(scope="module")
def full_scores(ooc):
    needed = [FULL / "test_image.npy", FULL / "test_text.npy", FULL / "test_meta.npz", STEP9]
    if not all(p.exists() for p in needed):
        pytest.skip("full_export test embeddings or step9 scores not available")
    I, T = np.load(FULL / "test_image.npy"), np.load(FULL / "test_text.npy")
    scorer = ooc.SwapScorer()
    ps = [scorer.score(I[i:i + 512], T[i:i + 512])[0] for i in range(0, len(I), 512)]
    return np.concatenate(ps), np.load(FULL / "test_meta.npz", allow_pickle=True)


def test_parity_full_test_scores(full_scores):
    p, _ = full_scores
    if not FULL_SCORES.exists():
        pytest.skip("app/assets/test_scores.npz absent")
    ref = np.load(FULL_SCORES)["score"]
    assert p.shape == ref.shape
    assert np.abs(p - ref).max() < 1e-5


def test_parity_curated_step9(full_scores):
    """The 2,400 curated test pairs are a subset of the 7,264 full test pairs: every recorded step 9 score
    must equal (to 1e-5) one of the recomputed full-split scores."""
    p, meta = full_scores
    ref = np.load(STEP9, allow_pickle=True)["test__LightGBM + swap features"]
    pool = np.sort(p)
    j = np.clip(np.searchsorted(pool, ref), 1, len(pool) - 1)
    d = np.minimum(np.abs(pool[j] - ref), np.abs(pool[j - 1] - ref))
    assert len(ref) == 2400 and d.max() < 1e-5, d.max()
    roc_auc_score = pytest.importorskip("sklearn.metrics").roc_auc_score
    assert roc_auc_score(meta["y"], p) == pytest.approx(0.8197, abs=2e-3)


def test_clip_vs_model_block():
    from ui.results import _versus_html
    fooled = _versus_html({"cos": 0.35, "p": 0.85}, "strong_flag")
    assert "CLIP similarity alone" in fooled and "Plain CLIP is fooled" in fooled
    agree = _versus_html({"cos": 0.35, "p": 0.2}, "consistent")
    assert "Both agree" in agree
    assert _versus_html({"p": 0.5}, "consistent") == ""
