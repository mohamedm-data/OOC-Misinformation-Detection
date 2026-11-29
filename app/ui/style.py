"""Page-level CSS for the Caption Check demo. Injected once per run by inject_css()."""
import streamlit as st

ACCENT = "#2a6fd6"
TEXT = "#1c2333"
MUTED = "#5b6478"

CSS = f"""
<style>
:root {{
  --cc-accent: {ACCENT};
  --cc-text: {TEXT};
  --cc-muted: {MUTED};
  --cc-line: #e3e7ef;
  --cc-card: #ffffff;
  --cc-radius: 18px;
  --cc-shadow: 0 1px 2px rgba(28,35,51,.05), 0 8px 24px rgba(28,35,51,.06);
}}

/* Streamlit chrome: keep it out of the way */
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ visibility: hidden; height: 0; }}
header[data-testid="stHeader"] {{ background: transparent; height: 2.5rem; }}
[data-testid="stToolbar"] {{ opacity: .35; transition: opacity .2s; }}
[data-testid="stToolbar"]:hover {{ opacity: 1; }}

[data-testid="stMainBlockContainer"] {{
  max-width: 860px;
  padding: 2.6rem 1.4rem 3rem 1.4rem;
}}

/* Header */
.cc-head {{ margin: 0 0 1.4rem 0; }}
.cc-brand {{ display: flex; align-items: center; gap: .6rem; }}
.cc-logo {{
  width: 38px; height: 38px; border-radius: 11px; flex: none;
  background: linear-gradient(135deg, {ACCENT} 0%, #5b93ea 100%);
  box-shadow: 0 4px 12px rgba(42,111,214,.28);
  display: flex; align-items: center; justify-content: center;
}}
.cc-logo svg {{ width: 22px; height: 22px; }}
.cc-name {{ font-size: 1.05rem; font-weight: 700; letter-spacing: -.01em; color: var(--cc-text); }}
.cc-tag {{
  font-size: .8rem; font-weight: 650; color: #1d4f9e; background: rgba(42,111,214,.14);
  padding: .18rem .55rem; border-radius: 999px; letter-spacing: .02em;
}}
.cc-title {{
  font-size: 2.35rem; line-height: 1.12; font-weight: 750; letter-spacing: -.025em;
  color: var(--cc-text); margin: 1.1rem 0 .5rem 0;
}}
.cc-sub {{ font-size: 1.06rem; color: var(--cc-muted); line-height: 1.5; margin: 0; max-width: 40rem; }}

/* Cards (st.container(border=True, key="cc_card...")) */
div[class*="st-key-cc_card"] {{
  background: var(--cc-card);
  border: 1px solid var(--cc-line) !important;
  border-radius: var(--cc-radius) !important;
  box-shadow: var(--cc-shadow);
  padding: 1.4rem 1.5rem 1.5rem 1.5rem !important;
}}

.cc-step {{ display: flex; align-items: center; gap: .55rem; margin: 0 0 .15rem 0; }}
.cc-step .n {{
  width: 24px; height: 24px; border-radius: 50%; flex: none;
  background: rgba(42,111,214,.1); color: var(--cc-accent);
  font-size: .78rem; font-weight: 700; display: flex; align-items: center; justify-content: center;
}}
.cc-step .t {{ font-weight: 650; font-size: 1rem; color: var(--cc-text); }}
.cc-hint {{ font-size: .84rem; color: var(--cc-muted); margin: .1rem 0 .2rem 0; }}
.cc-caplabel {{ font-size: .84rem; font-weight: 600; color: var(--cc-muted); margin: 0; line-height: 2rem; }}
div[class*="st-key-cc_card"] [data-testid="stMarkdownContainer"]:has(.cc-caplabel) {{ margin-bottom: 0; }}
div[class*="st-key-cc_card"] [data-testid="stElementContainer"]:has(.cc-caplabel) p {{ margin: 0; }}
.cc-warn {{ font-size: .82rem; color: #8a5a12; margin: -.35rem 0 .35rem .1rem; }}
.cc-err {{
  font-size: .88rem; color: #a3341a; background: #fdf0eb; border: 1px solid #f6d4c7;
  border-radius: 10px; padding: .5rem .75rem; margin: .1rem 0 .5rem 0;
}}
.cc-stale {{
  font-size: .86rem; color: var(--cc-muted); background: #eef3fc; border-radius: 10px;
  padding: .5rem .8rem; margin: .2rem 0 .6rem 0;
}}

/* Photo preview inside the input card */
div[class*="st-key-cc_preview"] img {{
  max-height: 260px; width: 100%; object-fit: contain; border-radius: 12px; background: #f1f3f8;
}}

/* Inputs */
[data-testid="stFileUploaderDropzone"] {{
  border-radius: 14px; background: #f8faff; border: 1.5px dashed #c7d3ea;
}}
[data-testid="stTextArea"] textarea {{ font-size: 1rem; line-height: 1.45; }}
[data-testid="stTextArea"] > div > div, [data-testid="stTextArea"] [data-baseweb="textarea"] {{ border-radius: 12px; }}

/* Buttons */
div[class*="st-key-cc_analyze"] button {{
  min-height: 3rem; border-radius: 12px; font-size: 1.02rem; font-weight: 650;
  box-shadow: 0 6px 16px rgba(42,111,214,.25);
}}
div[class*="st-key-cc_analyze"] button:focus, div[class*="st-key-cc_analyze"] button:focus-visible,
div[class*="st-key-cc_analyze"] button:active {{
  background: #2a6fd6; border-color: #2a6fd6; color: #fff; outline: none;
}}
div[class*="st-key-cc_analyze"] button:hover {{ background: #2463c2; border-color: #2463c2; }}
div[class*="st-key-cc_add"] button {{ color: var(--cc-accent); font-weight: 600; padding-left: 0; }}
div[class*="st-key-cc_rm"] button {{ color: var(--cc-muted); font-size: .85rem; }}

/* Expanders */
[data-testid="stExpander"] details {{
  border-radius: 14px; border: 1px solid var(--cc-line); background: var(--cc-card);
}}
[data-testid="stExpander"] summary p {{ font-weight: 600; }}
.cc-steps {{ counter-reset: s; list-style: none; padding: 0; margin: .2rem 0 .4rem 0; }}
.cc-steps li {{ counter-increment: s; position: relative; padding: 0 0 .7rem 2.2rem; line-height: 1.5; }}
.cc-steps li::before {{
  content: counter(s); position: absolute; left: 0; top: .05rem; width: 1.55rem; height: 1.55rem;
  border-radius: 50%; background: rgba(42,111,214,.1); color: var(--cc-accent);
  font-size: .78rem; font-weight: 700; display: flex; align-items: center; justify-content: center;
}}
.cc-stats {{ display: flex; flex-wrap: wrap; gap: .5rem; margin: .3rem 0 .1rem 0; }}
.cc-stat {{ background: #f3f6fb; border-radius: 10px; padding: .45rem .7rem; font-size: .85rem; color: var(--cc-muted); }}
.cc-stat b {{ color: var(--cc-text); font-weight: 700; }}
.cc-limits {{ padding-left: 1.1rem; margin: .2rem 0; }}
.cc-limits li {{ margin-bottom: .45rem; line-height: 1.5; }}

.cc-section {{ font-size: .78rem; font-weight: 700; color: var(--cc-muted); text-transform: uppercase;
  letter-spacing: .08em; margin: 2rem 0 .6rem .1rem; }}

/* Footer */
.cc-foot {{
  margin-top: 2.4rem; padding-top: 1rem; border-top: 1px solid var(--cc-line);
  font-size: .8rem; color: var(--cc-muted); line-height: 1.6; text-align: center;
}}
.cc-foot a {{ color: var(--cc-accent); text-decoration: none; font-weight: 600; }}
.cc-foot a:hover {{ text-decoration: underline; }}

/* Phone */
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"] {{ padding: 1.6rem .9rem 2rem .9rem; }}
  .cc-title {{ font-size: 1.8rem; margin-top: .9rem; }}
  .cc-sub {{ font-size: .98rem; }}
  div[class*="st-key-cc_card"] {{ padding: 1.05rem 1rem 1.15rem 1rem !important; border-radius: 16px !important; }}
  .cc-tag {{ display: none; }}
  div[class*="st-key-cc_preview"] img {{ max-height: 190px; }}
  div[class*="st-key-cc_card"] [data-testid="stHorizontalBlock"] {{ gap: 1.1rem; }}
}}
</style>
"""

LOGO_SVG = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true"><rect x="3" y="4" width="18" height="13" rx="2.5"/>'
    '<path d="M3 14l4.5-4 3.5 3 3-2.5L21 15"/><path d="M7 20.5h6"/><path d="M15.5 20l1.6 1.5 3-3.2"/></svg>'
)


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
