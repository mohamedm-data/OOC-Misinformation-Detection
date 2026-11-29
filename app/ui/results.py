"""Results view for the out-of-context caption demo.

Public API (see the shared contract):

    render_results(img, results) -> None

``results`` is the list of dicts returned by ``Detector.analyze``. One result
gets a hero verdict card, a 0-1 score gauge and a "Why this score" panel. Two or
three results get a ranked comparison first, then the same detail view for the
caption the user picks (best match by default).

Everything is plain Streamlit plus HTML/CSS rendered with ``st.html``. All user
text goes through ``html.escape``.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io

import streamlit as st

# Same values as ooc_model.THR_REVIEW / THR_FLAG. Kept local so this module has
# no torch import and can be rendered on its own.
THR_REVIEW = 0.6503297375494236
THR_FLAG = 0.7319079472449423
BANK_CAPTIONS = "about 18,000"

COLORS = {
    "consistent": "#1fa37a",
    "flag": "#e8a33d",
    "strong_flag": "#e0622d",
}
ACCENT = "#2a6fd6"
TEXT = "#e6e9f0"
MUTED = "#9aa4b8"

VERDICT = {
    "consistent": "Looks consistent",
    "flag": "Worth checking",
    "strong_flag": "Likely out of context",
}
PILL = {
    "consistent": "Consistent",
    "flag": "Check this",
    "strong_flag": "Strong flag",
}
SUBLINE = {
    "consistent": "This caption fits the photo about as well as genuine news captions do.",
    "flag": "The overall pattern resembles captions reused from a different story.",
    "strong_flag": "The overall pattern strongly resembles captions reused from a different story.",
}
FOOTNOTE = "A prompt for human checking, not a verdict."

_CSS = f"""
<style>
.oocr {{ color:{TEXT}; font-family:inherit; line-height:1.45; }}
.oocr * {{ box-sizing:border-box; }}
.oocr-card {{ background:#161b26; border:1px solid #2a3242; border-radius:18px;
  box-shadow:0 1px 2px rgba(0,0,0,.16),0 8px 24px rgba(0,0,0,.24); overflow:hidden; }}
.oocr-hero {{ display:flex; gap:22px; padding:22px; position:relative; }}
.oocr-hero::before {{ content:""; position:absolute; left:0; top:0; right:0; height:4px; background:var(--lvl); }}
.oocr-photo {{ flex:0 0 230px; max-width:230px; }}
.oocr-photo img {{ width:100%; max-height:260px; object-fit:cover; border-radius:12px; display:block;
  border:1px solid #2a3242; }}
.oocr-body {{ flex:1 1 auto; min-width:0; }}
.oocr-pill {{ display:inline-flex; align-items:center; gap:6px; font-size:.74rem; font-weight:700;
  letter-spacing:.04em; text-transform:uppercase; padding:3px 10px; border-radius:999px;
  color:var(--lvl); background:color-mix(in srgb, var(--lvl) 20%, #161b26); white-space:nowrap; }}
.oocr-pill::before {{ content:""; width:7px; height:7px; border-radius:50%; background:var(--lvl); }}
.oocr-verdict {{ font-size:1.75rem; font-weight:750; letter-spacing:-.01em; margin:8px 0 2px; line-height:1.15; }}
.oocr-sub {{ color:{MUTED}; font-size:.95rem; margin:0 0 12px; }}
.oocr-cap {{ font-size:.93rem; color:#c9cfdb; background:#1f2533; border-radius:10px; padding:8px 12px;
  margin:0 0 16px; }}
.oocr-cap span {{ display:-webkit-box; -webkit-line-clamp:3; -webkit-box-orient:vertical; overflow:hidden;
  overflow-wrap:anywhere; }}
.oocr-stats {{ display:flex; align-items:flex-end; gap:28px; flex-wrap:wrap; margin-bottom:14px; }}
.oocr-big {{ font-size:2.7rem; font-weight:800; line-height:1; color:var(--lvl); font-variant-numeric:tabular-nums; }}
.oocr-mid {{ font-size:1.45rem; font-weight:700; line-height:1; font-variant-numeric:tabular-nums; }}
.oocr-lab {{ font-size:.78rem; color:{MUTED}; margin-top:5px; }}
.oocr-gauge {{ margin-top:4px; }}
.oocr-track {{ position:relative; height:12px; border-radius:999px;
  background:linear-gradient(90deg,
    color-mix(in srgb,{COLORS['consistent']} 18%, #161b26) 0%,
    color-mix(in srgb,{COLORS['consistent']} 18%, #161b26) {THR_REVIEW*100:.2f}%,
    color-mix(in srgb,{COLORS['flag']} 26%, #161b26) {THR_REVIEW*100:.2f}%,
    color-mix(in srgb,{COLORS['flag']} 26%, #161b26) {THR_FLAG*100:.2f}%,
    color-mix(in srgb,{COLORS['strong_flag']} 22%, #161b26) {THR_FLAG*100:.2f}%,
    color-mix(in srgb,{COLORS['strong_flag']} 22%, #161b26) 100%); }}
.oocr-fill {{ position:absolute; left:0; top:0; bottom:0; border-radius:999px; background:var(--lvl);
  animation:oocr-grow 1.1s cubic-bezier(.2,.8,.2,1) both; }}
.oocr-tick {{ position:absolute; top:-4px; bottom:-4px; width:2px; margin-left:-1px; background:{TEXT};
  opacity:.35; border-radius:1px; }}
.oocr-marker {{ position:absolute; top:50%; width:22px; height:22px; margin:-11px 0 0 -11px; border-radius:50%;
  background:#161b26; border:4px solid var(--lvl); box-shadow:0 2px 6px rgba(0,0,0,.99);
  animation:oocr-slide 1.1s cubic-bezier(.2,.8,.2,1) both; }}
@keyframes oocr-grow {{ from {{ width:0; }} }}
@keyframes oocr-slide {{ from {{ left:0; }} }}
.oocr-scale {{ position:relative; height:18px; margin-top:7px; font-size:.74rem; color:{MUTED};
  font-variant-numeric:tabular-nums; }}
.oocr-scale span {{ position:absolute; top:0; white-space:nowrap; }}
.oocr-ends {{ display:flex; justify-content:space-between; font-size:.74rem; color:{MUTED}; margin-top:2px; }}
.oocr-why {{ padding:18px 22px 8px; margin-top:14px; }}
.oocr-h {{ font-size:.8rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:{MUTED};
  margin:0 0 6px; }}
.oocr-row {{ display:flex; gap:12px; padding:10px 0; border-top:1px solid #2a3242; font-size:.95rem; }}
.oocr-row:first-of-type {{ border-top:0; }}
.oocr-vs {{ display:grid; grid-template-columns:1fr 1fr; gap:10px 16px; margin-top:16px; padding-top:14px;
  border-top:1px solid #2a3242; }}
.oocr-vs-v {{ font-weight:700; font-size:1.02rem; margin:2px 0; }}
.oocr-vs-note {{ grid-column:1 / -1; font-size:.86rem; color:#9aa4b8; }}
.oocr-vs-note.hl {{ color:#e6e9f0; background:rgba(42,111,214,.16); border-left:3px solid {ACCENT}; padding:8px 10px;
  border-radius:6px; }}
.oocr-note {{ font-size:.82rem; color:#9aa4b8; margin:0 0 8px 0; }}
.oocr-dot {{ flex:0 0 10px; height:10px; border-radius:50%; margin-top:7px; }}
.oocr-row b {{ font-variant-numeric:tabular-nums; }}
.oocr-foot {{ text-align:center; color:#7d879b; font-size:.8rem; margin:14px 0 4px; }}
.oocr-list {{ padding:6px 8px; }}
.oocr-item {{ display:grid; grid-template-columns:34px minmax(0,1fr) 210px; gap:14px; align-items:center;
  padding:12px 12px; border-radius:12px; }}
.oocr-item + .oocr-item {{ border-top:1px solid #2a3242; border-radius:0; }}
.oocr-item.best {{ background:color-mix(in srgb,{ACCENT} 5%, #161b26); border-radius:12px; }}
.oocr-rank {{ width:30px; height:30px; border-radius:50%; display:flex; align-items:center; justify-content:center;
  font-weight:700; font-size:.9rem; background:#222a3a; color:{TEXT}; }}
.oocr-item.best .oocr-rank {{ background:{ACCENT}; color:#fff; }}
.oocr-best {{ font-size:.72rem; font-weight:700; letter-spacing:.05em; text-transform:uppercase; color:{ACCENT};
  margin-bottom:2px; }}
.oocr-ctext {{ font-size:.95rem; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical;
  overflow:hidden; overflow-wrap:anywhere; }}
.oocr-meter {{ display:flex; flex-direction:column; gap:6px; align-items:flex-end; }}
.oocr-mini {{ display:flex; align-items:center; gap:10px; width:100%; }}
.oocr-mtrack {{ position:relative; flex:1; height:8px; border-radius:999px; background:#2a3242; }}
.oocr-mtrack .oocr-fill {{ animation-duration:.9s; }}
.oocr-mtrack .oocr-tick {{ top:-3px; bottom:-3px; opacity:.28; }}
.oocr-mval {{ font-weight:700; font-size:.92rem; font-variant-numeric:tabular-nums; min-width:34px; text-align:right; }}
@media (max-width:640px) {{
  .oocr-hero {{ flex-direction:column; gap:16px; padding:18px; }}
  .oocr-photo {{ display:none; }}
  .oocr-photo img {{ max-height:240px; }}
  .oocr-verdict {{ font-size:1.5rem; }}
  .oocr-big {{ font-size:2.4rem; }}
  .oocr-why {{ padding:16px 18px 6px; }}
  .oocr-item {{ grid-template-columns:30px minmax(0,1fr); gap:10px 12px; }}
  .oocr-meter {{ grid-column:2; flex-direction:row-reverse; align-items:center; justify-content:space-between; gap:12px; }}
  .oocr-mini {{ flex:1; }}
}}
@media (prefers-reduced-motion: reduce) {{ .oocr-fill, .oocr-marker {{ animation:none; }} }}
</style>
"""


# ---------------------------------------------------------------- helpers


def _e(text) -> str:
    return html.escape(str(text), quote=True)


def _html(markup: str) -> None:
    """Render markup without Markdown processing (captions may contain * or _)."""
    st.html(_CSS + markup)


def _level(r: dict) -> str:
    lvl = r.get("level")
    if lvl in COLORS:
        return lvl
    p = float(r.get("p", 0.0))
    return "strong_flag" if p >= THR_FLAG else "flag" if p >= THR_REVIEW else "consistent"


def _clamp01(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0.0
    if x != x:  # NaN
        return 0.0
    return min(1.0, max(0.0, x))


def _pct(share: float) -> str:
    n = share * 100
    if n >= 10:
        return f"{n:.0f}%"
    s = f"{n:.1f}".rstrip("0").rstrip(".")
    return f"{s}%"


def _thumb_uri(img) -> str | None:
    if img is None:
        return None
    try:
        im = img.convert("RGB")
        im.thumbnail((640, 640))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:  # never let a thumbnail break the results
        return None


# ----------------------------------------------------- evidence -> sentences

_GOOD, _MID, _BAD = COLORS["consistent"], "#7d879b", COLORS["strong_flag"]


def _rank_sentence(share: float, kind: str) -> tuple[str, str]:
    """kind 'caption': other captions vs this photo; 'photo': other photos vs this caption."""
    if kind == "caption":
        who = f"of {BANK_CAPTIONS} news captions from the training set fit this photo better than yours"
    else:
        who = "of the news photos in the training set fit your caption better than this photo"
    if share < 0.01:
        return f"<b>Fewer than 1%</b> {who}. On its own, this points to a match.", _GOOD
    p = _pct(share)
    if share < 0.10:
        return f"Only <b>{p}</b> {who}. On its own, this points to a match.", _GOOD
    if share < 0.30:
        return f"<b>{p}</b> {who}: a fair fit, not a tight one.", _MID
    if share < 0.60:
        return f"<b>{p}</b> {who}. On its own, this points to a mismatch.", _BAD
    return f"<b>{p}</b> {who}. Most of them match better, which points to a mismatch.", _BAD


def _cos_sentence(cos: float) -> tuple[str, str]:
    c = f"{cos:.2f}"
    if cos >= 0.30:
        ctx, col = "high: CLIP alone sees a close match", _GOOD
    elif cos >= 0.25:
        ctx, col = "in the usual range for a genuine news pair", _GOOD
    elif cos >= 0.20:
        ctx, col = "on the low side for a genuine news pair", _MID
    else:
        ctx, col = "low, closer to unrelated photo-caption pairs", _BAD
    return (
        f"Raw CLIP similarity is <b>{c}</b>, {ctx}. CLIP alone is easy to fool with a same-topic caption.",
        col,
    )


def _evidence_rows(r: dict) -> list[tuple[str, str]]:
    ev = r.get("evidence") or {}
    rows: list[tuple[str, str]] = []
    if "caption_rank" in ev:
        rows.append(_rank_sentence(_clamp01(ev["caption_rank"]), "caption"))
    if "photo_rank" in ev:
        rows.append(_rank_sentence(_clamp01(ev["photo_rank"]), "photo"))
    if "cos" in r:
        try:
            rows.append(_cos_sentence(float(r["cos"])))
        except (TypeError, ValueError):
            pass
    if r.get("truncated"):
        rows.append((
            "Your caption is longer than CLIP's 77-token limit, so only its first part was read.",
            COLORS["flag"],
        ))
    return rows


# ------------------------------------------------------------- HTML pieces


def _gauge(p: float) -> str:
    w = p * 100
    r_, f_ = THR_REVIEW * 100, THR_FLAG * 100
    return (
        '<div class="oocr-gauge">'
        '<div class="oocr-track">'
        f'<div class="oocr-fill" style="width:{w:.2f}%"></div>'
        f'<div class="oocr-tick" style="left:{r_:.2f}%"></div>'
        f'<div class="oocr-tick" style="left:{f_:.2f}%"></div>'
        f'<div class="oocr-marker" style="left:{w:.2f}%"></div>'
        "</div>"
        '<div class="oocr-scale">'
        f'<span style="left:{r_:.2f}%;transform:translateX(calc(-100% - 4px))">0.65</span>'
        f'<span style="left:{f_:.2f}%;transform:translateX(4px)">0.73</span>'
        "</div>"
        '<div class="oocr-ends"><span>0 &middot; fits</span><span>out of context &middot; 1</span></div>'
        "</div>"
    )


CLIP_BASELINE_THR = 0.2811  # step 3: plain CLIP similarity at or below this -> "out of context" (chosen on validation)


def _versus_html(r: dict, lvl: str) -> str:
    """Plain CLIP similarity vs this model, side by side."""
    try:
        cos = float(r["cos"])
    except (KeyError, TypeError, ValueError):
        return ""
    clip_flags = cos <= CLIP_BASELINE_THR
    model_flags = lvl != "consistent"
    clip_txt, clip_col = (("Out of context", COLORS["strong_flag"]) if clip_flags
                          else ("Looks consistent", COLORS["consistent"]))
    if clip_flags == model_flags:
        note = "Both agree on this one."
    elif model_flags:
        note = ("Plain CLIP is fooled here, but this model is not: the caption fits the photo's topic, yet the "
                "swap-aware checks see the pattern of a caption reused from another story.")
    else:
        note = ("Plain CLIP would flag this pair, but this model looks past the low similarity and finds the "
                "caption consistent.")
    return (
        '<div class="oocr-vs">'
        '<div class="oocr-vs-col"><div class="oocr-lab">CLIP similarity alone</div>'
        f'<div class="oocr-vs-v" style="color:{clip_col}">{clip_txt}</div>'
        f'<div class="oocr-lab">similarity {cos:.2f}, cut-off {CLIP_BASELINE_THR:.2f}</div></div>'
        '<div class="oocr-vs-col"><div class="oocr-lab">This model</div>'
        f'<div class="oocr-vs-v" style="color:{COLORS[lvl]}">{VERDICT[lvl]}</div>'
        f'<div class="oocr-lab">score {_clamp01(r.get("p", 0.0)):.2f}, flag at {THR_REVIEW:.2f}</div></div>'
        f'<div class="oocr-vs-note{" hl" if clip_flags != model_flags else ""}">{note}</div>'
        "</div>"
    )


def _detail_html(img_uri: str | None, r: dict) -> str:
    lvl = _level(r)
    p = _clamp01(r.get("p", 0.0))
    cons = _clamp01(r.get("consistency", 1.0 - p))
    photo = (
        f'<div class="oocr-photo"><img src="{img_uri}" alt="Your photo"></div>' if img_uri else ""
    )
    cap = r.get("caption", "")
    cap_html = f'<div class="oocr-cap" title="{_e(cap)}"><span>&ldquo;{_e(cap)}&rdquo;</span></div>' if cap else ""
    hero = (
        f'<div class="oocr-card oocr-hero" style="--lvl:{COLORS[lvl]}">'
        f"{photo}"
        '<div class="oocr-body">'
        f'<span class="oocr-pill">{PILL[lvl]}</span>'
        f'<div class="oocr-verdict">{VERDICT[lvl]}</div>'
        f'<p class="oocr-sub">{SUBLINE[lvl]}</p>'
        f"{cap_html}"
        '<div class="oocr-stats">'
        f'<div><div class="oocr-big">{p:.2f}</div><div class="oocr-lab">Out-of-context score</div></div>'
        f'<div><div class="oocr-mid">{cons * 100:.0f}%</div><div class="oocr-lab">Consistency</div></div>'
        "</div>"
        f"{_gauge(p)}"
        f"{_versus_html(r, lvl)}"
        "</div></div>"
    )
    rows = "".join(
        f'<div class="oocr-row"><span class="oocr-dot" style="background:{col}"></span><div>{txt}</div></div>'
        for txt, col in _evidence_rows(r)
    )
    why = (
        (f'<div class="oocr-card oocr-why"><div class="oocr-h">Signals behind this score</div>'
         f'<p class="oocr-note">The model weighs these together with about 2,000 other features, so a single signal '
         f'can point the other way from the verdict.</p>{rows}</div>') if rows else ""
    )
    return f'<div class="oocr">{hero}{why}</div>'


def _comparison_html(ranked: list[dict]) -> str:
    items = []
    r_, f_ = THR_REVIEW * 100, THR_FLAG * 100
    for i, r in enumerate(ranked):
        lvl = _level(r)
        p = _clamp01(r.get("p", 0.0))
        best = i == 0
        tag = '<div class="oocr-best">Best match</div>' if best else ""
        items.append(
            f'<div class="oocr-item{" best" if best else ""}" style="--lvl:{COLORS[lvl]}">'
            f'<div class="oocr-rank">{i + 1}</div>'
            f'<div>{tag}<div class="oocr-ctext">{_e(r.get("caption", ""))}</div></div>'
            '<div class="oocr-meter">'
            f'<span class="oocr-pill">{PILL[lvl]}</span>'
            '<div class="oocr-mini"><div class="oocr-mtrack">'
            f'<div class="oocr-fill" style="width:{p * 100:.2f}%"></div>'
            f'<div class="oocr-tick" style="left:{r_:.2f}%"></div>'
            f'<div class="oocr-tick" style="left:{f_:.2f}%"></div>'
            f'</div><span class="oocr-mval">{p:.2f}</span></div>'
            "</div></div>"
        )
    return (
        '<div class="oocr"><div class="oocr-card oocr-list">'
        + "".join(items)
        + "</div></div>"
    )


def _footer_html(results: list[dict]) -> str:
    ms = [float(r["elapsed_ms"]) for r in results if isinstance(r.get("elapsed_ms"), (int, float))]
    timing = ""
    if ms:
        total = sum(ms)
        timing = (
            f" &middot; analyzed in {total:.0f} ms" if total < 1000 else f" &middot; analyzed in {total / 1000:.1f} s"
        )
    return f'<div class="oocr"><div class="oocr-foot">{FOOTNOTE}{timing}</div></div>'


# ------------------------------------------------------------------ public


def render_results(img, results: list[dict]) -> None:
    """Render the verdict for one caption, or a ranked comparison for 2-3 captions."""
    results = [r for r in (results or []) if isinstance(r, dict)]
    if not results:
        return
    uri = _thumb_uri(img)

    if len(results) == 1:
        _html(_detail_html(uri, results[0]))
        _html(_footer_html(results))
        return

    ranked = sorted(results, key=lambda r: _clamp01(r.get("p", 0.0)))
    st.markdown("**How your captions compare**")
    _html(_comparison_html(ranked))

    sig = hashlib.sha1(
        "|".join(f"{r.get('caption', '')}:{r.get('p', 0)}" for r in ranked).encode("utf-8", "replace")
    ).hexdigest()[:12]
    def _short(t, n=26):
        t = str(t)
        return t if len(t) <= n else t[: n - 1].rstrip() + "..."

    labels = [("Best match: " if i == 0 else "") + _short(r.get("caption", f"Caption {i + 1}")) for i, r in enumerate(ranked)]
    pick = st.segmented_control(
        "Show details for",
        options=list(range(len(ranked))),
        default=0,
        required=True,
        format_func=lambda i: labels[i],
        key=f"oocr_pick_{sig}",
    )
    if pick is None:
        pick = 0
    _html(_detail_html(uri, ranked[int(pick)]))
    _html(_footer_html(results))
