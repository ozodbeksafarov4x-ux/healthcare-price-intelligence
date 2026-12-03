"""Healthcare Price Intelligence — Streamlit application.

    streamlit run app/streamlit_app.py

Two pages, not four. The original layout had a separate Estimator and Checker
built on the same form, differing only by one optional field, and split the
market and model views apart although both are reference material a user
consults rather than acts on. Merging them removes a navigation decision the
user gained nothing from making:

* **Price check** — search, estimate, and (if a quoted price is entered)
  the anomaly assessment, in a single flow.
* **Market & model** — distributions, regions, clinic profiles, and the
  methodology page, as tabs.

Service names shown here come from :mod:`src.display`, never from
``service_canonical``. The canonical form is a matching key produced by
normalization — it folds ``Общий анализ крови`` to ``оак`` — and showing it was
a design error: users saw an opaque acronym and could not search for it either.
The canonical key is still what the model consumes; it appears in the interface
only in the diagnostics line of the comparables panel, labelled as such.

Colours come from the validated data-visualisation palette: categorical slot 1
for the accent, and the reserved status ramp for the anomaly states, which are
always paired with an icon and a text label so meaning never rests on colour
alone.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import display  # noqa: E402
from src.config import MODELS_DIR, RESULTS_DIR, read_json  # noqa: E402
from src.i18n import LANGUAGES, t  # noqa: E402
from src.models.inference import PriceIntelligence  # noqa: E402

try:
    from streamlit_searchbox import st_searchbox
    HAS_SEARCHBOX = True
except ImportError:  # optional; the app degrades to search-on-Enter
    HAS_SEARCHBOX = False

st.set_page_config(page_title="Healthcare Price Intelligence", page_icon="🩺",
                   layout="wide", initial_sidebar_state="collapsed")

# --------------------------------------------------------------------------- #
# Design tokens
# --------------------------------------------------------------------------- #

INK = "#0f1729"          # primary ink
INK_2 = "#414c63"        # secondary ink
MUTED = "#7b8497"        # axis / meta
FAINT = "#a8afbe"
LINE = "#e4e8ef"         # hairline
LINE_SOFT = "#eef1f6"
SURFACE = "#ffffff"
CANVAS = "#f5f7fa"
ACCENT = "#2a78d6"       # validated categorical slot 1
ACCENT_DEEP = "#17457f"
ACCENT_SOFT = "#eef4fc"

STATUS = {                        # reserved status ramp — never a series colour
    "typical": ("#0ca30c", "#f0f9f0", "✓"),
    "somewhat_unusual": ("#fab219", "#fdf7e8", "!"),
    "unusual": ("#ec835a", "#fdf2ec", "!"),
    "highly_unusual": ("#d03b3b", "#fbeded", "!"),
}
STATUS_INK = {                    # readable text on the pale status washes
    "typical": "#0a6b0a",
    "somewhat_unusual": "#8a5c05",
    "unusual": "#9c4a24",
    "highly_unusual": "#96201f",
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;450;500;600;700&display=swap');

.stApp {{ background: {CANVAS}; }}
html, body, [class*="css"], .stMarkdown, input, select, textarea,
[data-baseweb="select"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    -webkit-font-smoothing: antialiased;
}}
.block-container {{ padding-top: 1.1rem; padding-bottom: 4rem; max-width: 1080px; }}
#MainMenu, footer, header {{ visibility: hidden; }}
h1, h2, h3, h4, h5 {{ letter-spacing: -.02em; color: {INK}; }}

/* ====================== masthead ====================== */
.masthead {{
    display:flex; align-items:flex-start; gap:14px; padding:2px 0 16px;
}}
.mark {{
    flex:none; width:38px; height:38px; border-radius:11px;
    background:linear-gradient(150deg,{ACCENT} 0%,{ACCENT_DEEP} 100%);
    color:#fff; font-weight:700; font-size:1rem; letter-spacing:-.04em;
    display:flex; align-items:center; justify-content:center;
    box-shadow:0 2px 6px rgba(23,69,127,.22);
}}
.masthead h1 {{
    font-size:1.34rem; font-weight:680; letter-spacing:-.028em;
    color:{INK}; margin:0 !important; padding:0 !important; line-height:1.25;
}}
.masthead .sub {{ font-size:.845rem; color:{MUTED}; margin-top:2px;
                  line-height:1.4; max-width:62ch; }}

/* stat rail under the masthead */
.rail {{
    display:flex; flex-wrap:wrap; gap:0; background:{SURFACE};
    border:1px solid {LINE}; border-radius:13px; overflow:hidden;
    margin:0 0 22px;
}}
.rail .r {{ flex:1 1 140px; padding:11px 16px; border-right:1px solid {LINE_SOFT}; }}
.rail .r:last-child {{ border-right:none; }}
.rail .rk {{ font-size:.685rem; font-weight:600; letter-spacing:.075em;
             text-transform:uppercase; color:{FAINT}; }}
.rail .rv {{ font-size:1.02rem; font-weight:650; color:{INK}; margin-top:2px;
             font-variant-numeric:tabular-nums; letter-spacing:-.015em; }}

/* ====================== section headers ====================== */
.sect {{ display:flex; align-items:center; gap:10px; margin:26px 0 11px; }}
.sect .num {{
    flex:none; width:21px; height:21px; border-radius:7px; background:{ACCENT_SOFT};
    color:{ACCENT_DEEP}; font-size:.7rem; font-weight:700;
    display:flex; align-items:center; justify-content:center;
}}
.sect .txt {{ font-size:.735rem; font-weight:650; letter-spacing:.085em;
              text-transform:uppercase; color:{INK_2}; }}
.sect .rule {{ flex:1; height:1px; background:{LINE}; }}

/* ====================== cards ====================== */
.card {{
    background:{SURFACE}; border:1px solid {LINE}; border-radius:15px;
    padding:20px 22px; box-shadow:0 1px 2px rgba(15,23,41,.035);
}}
.empty {{
    background:{SURFACE}; border:1px dashed {LINE}; border-radius:15px;
    padding:30px 26px; text-align:center;
}}
.empty h4 {{ font-size:1rem; font-weight:620; margin:0 0 6px; color:{INK}; }}
.empty p {{ font-size:.865rem; color:{MUTED}; margin:0 auto; max-width:52ch;
            line-height:1.55; }}
.chips {{ display:flex; gap:7px; justify-content:center; flex-wrap:wrap;
          margin-top:15px; }}
.chip {{ font-size:.78rem; color:{ACCENT_DEEP}; background:{ACCENT_SOFT};
         border:1px solid #d9e6f7; border-radius:8px; padding:4px 10px; }}

/* ====================== hero result ====================== */
.hero {{
    background:{SURFACE}; border:1px solid {LINE}; border-radius:17px;
    padding:22px 26px 20px; box-shadow:0 1px 3px rgba(15,23,41,.05);
    margin-top:4px;
}}
.hero .eyebrow {{
    font-size:.685rem; font-weight:650; letter-spacing:.09em;
    text-transform:uppercase; color:{FAINT};
}}
.hero .svc {{ font-size:1.16rem; font-weight:640; color:{INK}; margin-top:3px;
              line-height:1.3; letter-spacing:-.018em; }}
.hero .svc2 {{ font-size:.815rem; color:{MUTED}; margin-top:3px; line-height:1.4; }}
.hero .divider {{ height:1px; background:{LINE_SOFT}; margin:17px 0 15px; }}
.hero .amountrow {{ display:flex; align-items:baseline; gap:13px;
                    flex-wrap:wrap; }}
.hero .amount {{
    font-size:2.75rem; font-weight:700; letter-spacing:-.04em; color:{INK};
    line-height:1; font-variant-numeric:tabular-nums;
}}
.hero .cur {{ font-size:1.05rem; font-weight:600; color:{MUTED};
              letter-spacing:0; }}
.pill {{
    font-size:.715rem; font-weight:620; letter-spacing:.02em;
    padding:4px 10px; border-radius:999px; white-space:nowrap;
}}

/* ====================== range figure ====================== */
.rangewrap {{ margin:26px 2px 2px; }}
.rangebar {{
    position:relative; height:9px; border-radius:999px; background:{LINE};
}}
.rangebar .band {{
    position:absolute; height:100%; border-radius:999px;
    background:{ACCENT}; opacity:.22;
}}
.rangebar .tick {{ position:absolute; border-radius:2px; }}
.rangebar .exp {{ top:-6px; width:3px; height:21px; background:{ACCENT_DEEP};
                  transform:translateX(-1px); }}
.rangebar .med {{ top:-4px; width:2px; height:17px; background:{MUTED};
                  opacity:.75; }}
.rangebar .act {{ top:-9px; width:3px; height:27px;
                  box-shadow:0 0 0 2px {SURFACE}; }}
.rangebar .lab {{
    position:absolute; white-space:nowrap; font-size:.735rem;
    font-weight:650; font-variant-numeric:tabular-nums;
}}
.rangebar .lab.up {{ top:-33px; color:{ACCENT_DEEP}; }}
.rangebar .lab.edge {{ top:19px; color:{FAINT}; font-weight:500; }}
.rangebar .lab.dn {{ top:38px; }}
.legend {{ display:flex; gap:17px; flex-wrap:wrap;
           padding-top:12px; border-top:1px solid {LINE_SOFT};
           font-size:.735rem; color:{MUTED}; }}
.legend i {{ display:inline-block; width:8px; height:8px; border-radius:2px;
             margin-right:6px; vertical-align:baseline; }}

/* ====================== stat strip ====================== */
.strip {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(148px,1fr));
          gap:1px; background:{LINE}; border:1px solid {LINE};
          border-radius:13px; overflow:hidden; margin-top:14px; }}
.strip .cell {{ background:{SURFACE}; padding:14px 17px; }}
.strip .k {{ font-size:.685rem; font-weight:600; letter-spacing:.075em;
             text-transform:uppercase; color:{FAINT}; margin-bottom:5px; }}
.strip .v {{ font-size:1.08rem; font-weight:650; color:{INK};
             font-variant-numeric:tabular-nums; letter-spacing:-.015em; }}
.strip .n {{ font-size:.715rem; color:{MUTED}; margin-top:2px;
             font-variant-numeric:tabular-nums; }}

/* ====================== assessment ====================== */
.verdict {{ display:flex; align-items:flex-start; gap:13px; padding:15px 18px;
            border-radius:13px; margin-top:14px; }}
.verdict .ic {{ flex:none; width:22px; height:22px; border-radius:7px;
                color:#fff; font-weight:700; font-size:.78rem;
                display:flex; align-items:center; justify-content:center;
                margin-top:1px; }}
.verdict .badge {{ font-weight:700; font-size:.705rem; letter-spacing:.075em;
                   display:block; margin-bottom:4px; }}
.verdict .body {{ font-size:.86rem; line-height:1.55; color:{INK_2}; }}

.note {{ font-size:.83rem; color:{INK_2}; background:{SURFACE};
         border:1px solid {LINE}; border-left:3px solid {FAINT};
         padding:13px 16px; border-radius:0 12px 12px 0; margin-top:14px;
         line-height:1.55; }}
.warn {{ font-size:.83rem; color:#7a4a0e; background:#fdf7e8;
         border:1px solid #f5e3b8; border-left:3px solid #fab219;
         padding:13px 16px; border-radius:0 12px 12px 0; margin-top:14px;
         line-height:1.55; }}
.hint {{ font-size:.795rem; color:{MUTED}; margin:7px 0 0; line-height:1.5; }}
.foot {{ font-size:.79rem; color:{MUTED}; line-height:1.6; margin-top:38px;
         padding-top:16px; border-top:1px solid {LINE}; }}

/* ====================== streamlit widget overrides ====================== */
/* Tabs are restyled as a segmented control. Streamlit's own tabs are an
   underlined row that reads as page navigation; these are a view switch. */
[data-testid="stTabs"] > div > div[role="tablist"] {{
    display:inline-flex !important; width:fit-content !important;
    gap:3px; background:{SURFACE};
    border:1px solid {LINE}; border-radius:11px; padding:4px;
    margin-bottom:4px; border-bottom:none !important;
}}
[data-testid="stTabs"] > div > div[role="tablist"]::after {{ display:none; }}
[data-testid="stTab"] {{
    height:33px; border-radius:8px; padding:0 15px !important;
    display:flex; align-items:center; border:none !important;
    transition:background .12s;
}}
[data-testid="stTab"] p {{
    font-size:.85rem !important; font-weight:550 !important;
    color:{INK_2} !important; margin:0 !important;
}}
[data-testid="stTab"]:hover {{ background:{CANVAS}; }}
/* Tabs nested inside a tab panel are a sub-level: same shape, no chrome, so
   they do not compete with the primary switch above them. */
[data-testid="stTabs"] [data-testid="stTabs"] > div > div[role="tablist"] {{
    background:transparent; border:none; padding:0; margin-bottom:2px;
}}
[data-testid="stTabs"] [data-testid="stTab"] {{ height:29px; padding:0 12px !important; }}
[data-testid="stTabs"] [data-testid="stTab"] p {{ font-size:.815rem !important; }}
[data-testid="stTab"][aria-selected="true"] {{ background:{ACCENT_SOFT}; }}
[data-testid="stTab"][aria-selected="true"] p {{
    color:{ACCENT_DEEP} !important; font-weight:640 !important;
}}
.react-aria-SelectionIndicator,
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{
    display:none !important;
}}
input, [data-baseweb="select"] > div {{
    border-radius:10px !important; border-color:{LINE} !important;
    background:{SURFACE} !important; font-size:.9rem !important;
}}
input:focus, [data-baseweb="select"] > div:focus-within {{
    border-color:{ACCENT} !important;
    box-shadow:0 0 0 3px {ACCENT_SOFT} !important;
}}
label p {{ font-size:.735rem !important; font-weight:620 !important;
           letter-spacing:.03em; color:{INK_2} !important; }}
div[role="radiogroup"] > label {{
    background:{SURFACE}; border:1px solid {LINE}; border-radius:10px;
    padding:9px 14px !important; margin-bottom:5px !important; width:100%;
    transition:border-color .12s, background .12s;
}}
div[role="radiogroup"] > label:hover {{ border-color:{ACCENT};
                                        background:{ACCENT_SOFT}; }}
div[role="radiogroup"] p {{ font-size:.865rem !important; color:{INK}; }}
.stExpander {{ border-radius:12px !important; border-color:{LINE} !important; }}
[data-testid="stDataFrame"] {{ border-radius:11px; overflow:hidden; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

#: Wordmark glyph: a price step read as a pulse trace. Inline SVG rather than an
#: emoji or a currency character — emoji render differently on every platform,
#: and no currency symbol exists for the som.
MARK = (
    '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="2.1" stroke-linecap="round" '
    'stroke-linejoin="round"><path d="M2 14h4l2.5-7 3.5 12 3-9 2 4h5"/></svg>'
)

#: react-select lives in an iframe, so page CSS cannot reach it. The component
#: accepts style overrides instead — without these the one control users touch
#: most is the only one that does not match the design.
SEARCHBOX_STYLE = {
    "searchbox": {
        "control": {"border": f"1px solid {LINE}", "borderRadius": "10px",
                    "minHeight": "44px", "boxShadow": "none",
                    "backgroundColor": SURFACE, "fontSize": "0.95rem"},
        "input": {"color": INK, "fontSize": "0.95rem"},
        "placeholder": {"color": FAINT, "fontSize": "0.93rem"},
        "singleValue": {"color": INK, "fontWeight": 550},
        "menuList": {"borderRadius": "10px", "padding": "4px",
                     "fontSize": "0.87rem"},
        "option": {"color": INK, "backgroundColor": SURFACE,
                   "highlightColor": ACCENT_SOFT},
    },
    "dropdown": {"fill": FAINT},
    "clear": {"fill": FAINT, "stroke": FAINT},
}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

@st.cache_resource(show_spinner="Loading model…")
def load_engine() -> PriceIntelligence:
    return PriceIntelligence()


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_meta() -> dict:
    p = MODELS_DIR / "metadata.json"
    return read_json(p) if p.exists() else {}


@st.cache_data(show_spinner=False)
def search_cached(query: str) -> list[dict]:
    """Cached so typing does not re-run fuzzy matching on every keystroke.

    Deliberately not keyed on language: the search itself is language-agnostic
    (every query is expanded into Russian before matching), and keying on
    language would triple the cache for identical work.
    """
    return load_engine().search_services(query, limit=7, with_stats=True)


def uzs(v: float | None) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:,.0f}".replace(",", " ")


def num(v: float | int | None) -> str:
    if v is None:
        return "—"
    return f"{v:,.0f}".replace(",", " ")


def sect(number: str, text: str) -> str:
    """Numbered step header, for the sequence the price check walks through."""
    return (f'<div class="sect"><div class="num">{number}</div>'
            f'<div class="txt">{text}</div><div class="rule"></div></div>')


def sect_plain(text: str) -> str:
    """Unnumbered header, for reference material that is not a step."""
    return (f'<div class="sect"><div class="txt">{text}</div>'
            f'<div class="rule"></div></div>')


# --------------------------------------------------------------------------- #
# Components
# --------------------------------------------------------------------------- #

def range_bar(lo: float, hi: float, expected: float, median: float | None,
              actual: float | None, lang: str, actual_colour: str,
              actual_ink: str) -> str:
    """Horizontal range figure: the interval band with markers on it.

    A hero number plus a one-dimensional range is the right form here — there
    is a single observation to place against a single interval, which is not a
    job for a chart with axes. The quoted-price marker is drawn in the
    assessment's own status colour so the figure and the verdict below it agree,
    and every marker is named in the legend so colour never carries meaning
    alone.
    """
    vals = [v for v in (lo, hi, expected, median, actual) if v and np.isfinite(v)]
    if not vals:
        return ""
    lo_b, hi_b = min(vals) * 0.90, max(vals) * 1.10
    span = max(hi_b - lo_b, 1)
    pct = lambda v: max(1.0, min(99.0, (v - lo_b) / span * 100))

    def label(p: float, text: str, cls: str, colour: str | None = None) -> str:
        """A label centred on ``p`` — pulled inward near the ends so it never
        overflows the figure."""
        shift = -10 if p < 12 else (-90 if p > 88 else -50)
        style = f"left:{p}%;transform:translateX({shift}%)"
        if colour:
            style += f";color:{colour}"
        return f'<div class="lab {cls}" style="{style}">{text}</div>'

    band = f'<div class="band" style="left:{pct(lo)}%;width:{pct(hi)-pct(lo)}%"></div>'
    # Direct-label the expected value on the bar; a legend alone makes the
    # reader map colour to meaning before they can read the number. The
    # interval ends are labelled under the band they bound, not at the edges of
    # the figure, which would overstate the interval.
    # The expected value is not re-labelled on the bar: it is the hero figure
    # directly above, and printing it twice reads as two different numbers.
    marks = (f'<div class="tick exp" style="left:{pct(expected)}%"></div>'
             + label(pct(lo), uzs(lo), "edge")
             + label(pct(hi), f"{uzs(hi)} UZS", "edge"))
    legend = (f'<span><i style="background:{ACCENT_DEEP}"></i>'
              f'{t("expected", lang)}</span>'
              f'<span><i style="background:{ACCENT};opacity:.30"></i>'
              f'80% {t("range", lang)}</span>')

    if median and np.isfinite(median):
        marks += f'<div class="tick med" style="left:{pct(median)}%"></div>'
        legend += (f'<span><i style="background:{MUTED};opacity:.75"></i>'
                   f'{t("median", lang)}</span>')
    gap = 46
    if actual and np.isfinite(actual):
        marks += (f'<div class="tick act" style="left:{pct(actual)}%;'
                  f'background:{actual_colour}"></div>'
                  # The mark carries the status hue; the number beside it uses
                  # the darker ink of the same status. Status yellow measures
                  # 1.79:1 on this surface — fine for a 3px mark, unreadable
                  # as text.
                  + label(pct(actual), uzs(actual), "dn", actual_ink))
        legend += (f'<span><i style="background:{actual_colour}"></i>'
                   f'{t("quoted", lang)}</span>')
        gap = 64

    return (f'<div class="rangewrap">'
            f'<div class="rangebar" style="margin-bottom:{gap}px">'
            f'{band}{marks}</div>'
            f'<div class="legend">{legend}</div></div>')


def stat_strip(cells: list[tuple[str, str, str]]) -> str:
    inner = "".join(
        f'<div class="cell"><div class="k">{k}</div><div class="v">{v}</div>'
        f'<div class="n">{n}&nbsp;</div></div>' for k, v, n in cells)
    return f'<div class="strip">{inner}</div>'


# --------------------------------------------------------------------------- #
# Page 1 — price check
# --------------------------------------------------------------------------- #

_CYRILLIC = re.compile(r"[а-яёА-ЯЁ]")


def _option_label(m: dict, lang: str) -> str:
    """One suggestion row: human-readable name, then how well it is observed."""
    label, secondary = display.bilingual(m["service"], m.get("example"), lang)
    tail = f"{num(m['n'])} {t('listings', lang)}"
    if m["median"]:
        tail += f" · {uzs(m['median'])} UZS"
    # The published name is only worth repeating when the label is fully
    # translated. A partly-translated label already carries the Russian
    # remainder, and printing the original after it doubles the row length for
    # no information — which is what pushed suggestions onto two lines.
    if secondary and not _CYRILLIC.search(label):
        return f"{label}  ·  {secondary}  —  {tail}"
    return f"{label}  —  {tail}"


def _suggest(term: str) -> list[tuple[str, str]]:
    """Keystroke callback for the searchbox: (display label, returned value)."""
    if not term or len(term.strip()) < 2:
        return []
    lang = st.session_state.get("lang", "ru")
    return [(_option_label(m, lang), m["service"])
            for m in search_cached(term.strip())]


def page_price(eng: PriceIntelligence, lang: str) -> None:
    st.markdown(sect("1", t("step_service", lang)), unsafe_allow_html=True)

    if HAS_SEARCHBOX:
        # Real as-you-type search: the callback runs server-side on every
        # keystroke, so cross-language expansion works during typing rather
        # than only after Enter.
        try:
            service = st_searchbox(_suggest, placeholder=t("service_ph", lang),
                                   key="svc_search", rerun_on_update=True,
                                   debounce=180,
                                   style_overrides=SEARCHBOX_STYLE)
        except TypeError:
            # `debounce` and `style_overrides` arrived in streamlit-searchbox
            # 0.1.20. An older install still searches correctly; it just wears
            # the component's default styling.
            service = st_searchbox(_suggest, placeholder=t("service_ph", lang),
                                   key="svc_search", rerun_on_update=True)
        st.markdown(f'<p class="hint">{t("service_help", lang)}</p>',
                    unsafe_allow_html=True)
    else:
        # Fallback when streamlit-searchbox is not installed: search on Enter,
        # then pick from a list. Same results, one extra keypress.
        service = None
        query = st.text_input(t("service_label", lang), key="query",
                              placeholder=t("service_ph", lang),
                              label_visibility="collapsed")
        st.markdown(f'<p class="hint">{t("service_help", lang)}</p>',
                    unsafe_allow_html=True)
        if query and len(query.strip()) >= 2:
            matches = search_cached(query.strip())
            if not matches:
                st.markdown(f'<div class="note">{t("no_matches", lang)}</div>',
                            unsafe_allow_html=True)
                return
            st.markdown(f'<p class="hint" style="margin-top:14px">'
                        f'{t("suggestions", lang)}</p>', unsafe_allow_html=True)
            service = st.radio("m", matches,
                               format_func=lambda m: _option_label(m, lang),
                               index=0, label_visibility="collapsed")["service"]

    if not service:
        examples = {
            "uz": ("qon tahlili", "qalqonsimon bez uzi", "bosh miya mrt",
                   "kardiolog konsultatsiyasi"),
            "ru": ("анализ крови", "узи щитовидной железы",
                   "мрт головного мозга", "консультация кардиолога"),
            "en": ("blood test", "ultrasound thyroid", "brain mri",
                   "cardiologist consultation"),
        }[lang]
        chips = "".join(f'<span class="chip">{e}</span>' for e in examples)
        st.markdown(
            f'<div class="empty"><h4>{t("empty_state_title", lang)}</h4>'
            f'<p>{t("empty_state_body", lang)}</p>'
            f'<div class="chips">{chips}</div></div>', unsafe_allow_html=True)
        return

    st.markdown(sect("2", t("step_context", lang)), unsafe_allow_html=True)
    c1, c2, c3 = st.columns([3, 4, 3])
    with c1:
        regions = eng.regions
        idx = regions.index("г. Ташкент") if "г. Ташкент" in regions else 0
        region = st.selectbox(t("region_label", lang), regions, index=idx)
    with c2:
        # Only clinics that actually have listings in the selected region. The
        # previous list offered all 319 nationwide, so a user could ask for a
        # Tashkent clinic's price in Samarkand — a combination that does not
        # exist and that the model should never have been asked about.
        in_region, offers = eng.clinics_in(region, service)
        any_label = t("clinic_any", lang)
        clinic = st.selectbox(
            t("clinic_label", lang), [any_label] + in_region,
            format_func=lambda c: (
                c if c == any_label
                else (f"{c}  ·  {uzs(offers[c])} UZS" if c in offers
                      else f"{c}  ·  {t('no_listing', lang)}")))
        clinic = None if clinic == any_label else clinic
        st.markdown(
            f'<p class="hint">{len(offers)} {t("of", lang)} {len(in_region)} '
            f'{t("clinics_offer_this", lang)}</p>', unsafe_allow_html=True)
    with c3:
        actual = st.number_input(t("quoted_label", lang), min_value=0.0,
                                 value=None, step=10_000.0, format="%.0f",
                                 placeholder="—")
        actual = float(actual or 0.0)

    est = eng.estimate(service, region, clinic)
    check = eng.check(service, region, actual, clinic) if actual > 0 else None

    published = eng.published_name(service)
    label, secondary = display.bilingual(service, published, lang)
    where = f"{region}" + (f" · {clinic}" if clinic else "")
    conf_colour = {"high": "#0a6b0a", "medium": ACCENT_DEEP,
                   "low": "#8a5c05", "very_low": "#96201f"}[est.confidence]
    conf_bg = {"high": "#f0f9f0", "medium": ACCENT_SOFT,
               "low": "#fdf7e8", "very_low": "#fbeded"}[est.confidence]
    act_colour = STATUS[check.assessment][0] if check else ACCENT_DEEP
    act_ink = STATUS_INK[check.assessment] if check else ACCENT_DEEP

    st.markdown(sect("3", t("step_result", lang)), unsafe_allow_html=True)
    st.markdown(
        f'<div class="hero">'
        f'<div class="eyebrow">{t("estimate_for", lang)}</div>'
        f'<div class="svc">{label}</div>'
        f'<div class="svc2">'
        + (f'{t("published_as", lang)}: {secondary} &nbsp;·&nbsp; '
           if secondary else "")
        + f'{where}</div>'
        f'<div class="divider"></div>'
        f'<div class="eyebrow">{t("expected", lang)}</div>'
        f'<div class="amountrow">'
        f'<span class="amount">{uzs(est.expected_price)}</span>'
        f'<span class="cur">UZS</span>'
        f'<span class="pill" style="color:{conf_colour};background:{conf_bg}">'
        f'{t("conf_" + est.confidence, lang)} {t("confidence", lang)}</span>'
        f'</div>'
        + range_bar(est.range_low, est.range_high, est.expected_price,
                    est.market_median, actual if actual > 0 else None,
                    lang, act_colour, act_ink)
        + '</div>', unsafe_allow_html=True)

    # Say which comparison set the market figures came from. "39 comparable
    # listings" means something different when the 39 are nationwide, or belong
    # to the service family rather than the service, than when they are the
    # service in the region the user picked.
    basis = " · ".join(
        p for p in (
            t("basis_family", lang) if est.comparable_level.startswith("family")
            else t("basis_service", lang),
            t("basis_region", lang) if "+region" in est.comparable_level
            else t("basis_national", lang),
        ) if p)
    cells = [
        (t("median", lang), f"{uzs(est.market_median)} UZS", basis),
        (t("comparables", lang), num(est.comparable_observations), basis),
    ]
    if check:
        sign = "+" if check.pct_deviation >= 0 else ""
        cells.insert(0, (t("quoted", lang), f"{uzs(check.actual_price)} UZS", ""))
        cells.append((t("difference", lang), f"{sign}{check.pct_deviation:.0f}%",
                      f"{check.anomaly_score:+.2f} σ"))
    st.markdown(stat_strip(cells), unsafe_allow_html=True)

    if check:
        colour, bg, icon = STATUS[check.assessment]
        ink = STATUS_INK[check.assessment]
        st.markdown(
            f'<div class="verdict" style="background:{bg};'
            f'border:1px solid {colour}40">'
            f'<div class="ic" style="background:{colour}">{icon}</div>'
            f'<div><span class="badge" style="color:{ink}">'
            f'{t(check.assessment, lang)}</span>'
            f'<span class="body">{t("interp_" + check.assessment, lang)}</span>'
            f'</div></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="note">{t("no_quote_hint", lang)}</div>',
                    unsafe_allow_html=True)

    if est.confidence in ("low", "very_low"):
        st.markdown(
            f'<div class="warn">{t("low_data", lang)} '
            f'({num(est.comparable_observations)} {t("listings", lang)})</div>',
            unsafe_allow_html=True)

    st.markdown(f'<div class="note">{t("range_help", lang)}</div>',
                unsafe_allow_html=True)

    # Who publishes this, and for how much. This is the single most useful
    # thing the dataset can tell someone, so it is on the page rather than
    # folded into an expander.
    st.markdown(sect("4", t("where_listed", lang)), unsafe_allow_html=True)
    rows = eng.listings_for(service, region, est.service_family)
    scope = rows.attrs.get("scope", "service")
    if len(rows):
        note = {
            "service": t("scope_service", lang),
            "service_national": t("scope_service_national", lang),
            "family": t("scope_family", lang),
            "family_national": t("scope_family_national", lang),
        }[scope]
        st.markdown(f'<p class="hint" style="margin:0 0 8px">{note}</p>',
                    unsafe_allow_html=True)
        show = rows.head(60).copy()
        # Formatted in Python rather than through column_config: printf
        # formats have no thousands separator, and "50000" in a price column
        # is exactly the kind of number a reader misreads by a factor of ten.
        show["price"] = show["price"].map(lambda v: f"{uzs(v)} UZS")
        show.columns = [t("col_clinic", lang), t("col_region", lang),
                        t("col_service", lang), t("col_price", lang)]
        st.dataframe(show, use_container_width=True, hide_index=True,
                     height=min(380, 36 * len(show) + 42))
    else:
        st.markdown(f'<div class="note">{t("no_listings", lang)}</div>',
                    unsafe_allow_html=True)

    # The canonical form is a matching key, shown as a diagnostic and labelled
    # as one — never as the service's name.
    st.caption(f"{t('matching_key', lang)}: `{est.service_canonical}` · "
               f"`{est.service_family}`")


# --------------------------------------------------------------------------- #
# Page 2 — market & model
# --------------------------------------------------------------------------- #

def page_market(eng: PriceIntelligence, lang: str) -> None:
    """Reference material a price-checker would actually consult.

    Previously this page carried four nested tabs, two of which were model
    diagnostics. Pricing is what the tool is for, so the model evidence moved
    to its own page and what remains here is the market itself: where the
    prices are, what they cost, and which clinics sit above or below the market
    once service mix is accounted for.
    """
    ref = eng.reference
    st.markdown(sect_plain(t("by_region", lang)), unsafe_allow_html=True)
    g = (ref.groupby("region")
         .agg(listings=("price", "size"), clinics=("clinic", "nunique"),
              services=("service_canonical_id", "nunique"),
              median=("price", "median"))
         .sort_values("listings", ascending=False))
    g["share"] = (g["listings"] / g["listings"].sum() * 100).round(1)
    g.index.name = t("col_region", lang)
    g.columns = [t("listings", lang), t("clinics", lang),
                 t("services", lang), t("median", lang), "%"]
    st.dataframe(g.style.format({t("median", lang): "{:,.0f}"}),
                 use_container_width=True)
    st.markdown(f'<div class="warn">{t("coverage_warning", lang)}</div>',
                unsafe_allow_html=True)

    st.markdown(sect_plain(t("top_categories", lang)), unsafe_allow_html=True)
    c = (ref.groupby("category")
         .agg(listings=("price", "size"), clinics=("clinic", "nunique"),
              median=("price", "median"))
         .sort_values("listings", ascending=False).head(20))
    c.index.name = t("col_category", lang)
    c.columns = [t("listings", lang), t("clinics", lang), t("median", lang)]
    st.dataframe(c.style.format({t("median", lang): "{:,.0f}"}),
                 use_container_width=True)

    st.markdown(sect_plain(t("tab_clinics", lang)), unsafe_allow_html=True)
    prof = load_csv(str(RESULTS_DIR / "clinic_profiles.csv"))
    st.markdown(f'<div class="note" style="margin-top:0">'
                f'{t("clinic_profile_note", lang)}</div>', unsafe_allow_html=True)
    if prof.empty:
        st.info("Run `python train.py` to generate clinic profiles.")
    else:
        ok = prof[prof["status"] == "ok"][
            ["clinic", "region", "n_listings", "premium_pct",
             "ci_low_pct", "ci_high_pct", "significant"]]
        ok.columns = [t("col_clinic", lang), t("col_region", lang),
                      t("listings", lang), t("premium", lang),
                      "CI low", "CI high", t("significant", lang)]
        st.dataframe(ok.style.format({
            t("premium", lang): "{:+.1f}%", "CI low": "{:+.1f}%",
            "CI high": "{:+.1f}%"}), use_container_width=True,
            hide_index=True, height=420)


def page_method(eng: PriceIntelligence, lang: str) -> None:
    """How the estimate is produced, and where it fails.

    Kept as its own page rather than mixed into the market view: a user
    checking a price does not need it, and someone assessing whether to trust
    the number needs all of it in one place — including the limitations, which
    are part of the result, not a footnote to it.
    """
    ref, meta = eng.reference, load_meta()
    if not meta:
        st.warning("No trained model found. Run `python train.py`.")
        return

    st.markdown(sect_plain(t("how_it_works", lang)), unsafe_allow_html=True)
    st.markdown(f'<div class="note" style="margin-top:0">'
                f'{t("method_summary", lang)}</div>', unsafe_allow_html=True)

    st.markdown(sect_plain(t("accuracy", lang)), unsafe_allow_html=True)
    tm, lm, iv = (meta["test_metrics"], meta["test_log_metrics"],
                  meta["interval"])
    st.markdown(stat_strip([
        ("MAE", f"{uzs(tm['mae'])}", "UZS · mean absolute error"),
        ("Median AE", f"{uzs(tm['median_ae'])}", "UZS · half are closer"),
        ("R²", f"{tm['r2']:.3f}", "tail-dominated"),
        ("log RMSE", f"{lm['log_rmse']:.3f}", "multiplicative error"),
        ("Coverage", f"{iv['coverage']:.1f}%",
         f"nominal {iv['nominal_coverage']:.0%}"),
    ]), unsafe_allow_html=True)
    st.caption(f"`{meta['model_name']}` · target `{meta['target']}` · "
               f"{num(meta['rows_test'])} held-out listings · "
               f"`{meta['split']}` split. No service in the test set appears "
               f"in training.")

    st.markdown(sect_plain(t("price_distribution", lang)),
                unsafe_allow_html=True)
    lp = np.log10(ref["price"].clip(lower=1)).round(1)
    st.bar_chart(lp.value_counts().sort_index(), height=250, color=ACCENT)
    st.caption(t("dist_caption", lang))

    comp = load_csv(str(RESULTS_DIR / "model_comparison.csv"))
    if not comp.empty:
        st.markdown(sect_plain(t("model_comparison", lang)),
                    unsafe_allow_html=True)
        c = comp[["model", "split", "mae", "median_ae", "r2", "log_rmse"]]
        st.dataframe(c.style.format({
            "mae": "{:,.0f}", "median_ae": "{:,.0f}", "r2": "{:.3f}",
            "log_rmse": "{:.3f}"}), use_container_width=True,
            hide_index=True, height=320)

    st.markdown(sect_plain(t("limitations", lang)), unsafe_allow_html=True)
    st.markdown("\n".join(f"- {line}" for line in t("limits", lang).split("|")))


# --------------------------------------------------------------------------- #

def main() -> None:
    if not (MODELS_DIR / "final_model.joblib").exists():
        st.error("Model artifacts not found.")
        st.code("python setup_data.py\npython -m src.cleaning.pipeline\n"
                "python -m src.matching.pipeline\npython train.py", language="bash")
        return

    eng = load_engine()
    meta = load_meta()

    # The language widget is created before anything that reads `lang`.
    # Reading st.session_state first and creating the widget afterwards renders
    # the header in the old language and the body in the new one.
    head, langsel = st.columns([8, 2])
    with langsel:
        lang = st.selectbox("lang", list(LANGUAGES), key="lang",
                            format_func=lambda k: LANGUAGES[k],
                            label_visibility="collapsed")
    with head:
        st.markdown(
            f'<div class="masthead"><div class="mark">{MARK}</div>'
            f'<div><h1>{t("app_title", lang)}</h1>'
            f'<div class="sub">{t("app_tagline", lang)}</div></div></div>',
            unsafe_allow_html=True)

    rail = [(t("listings", lang), num(meta.get("rows_total", 0))),
            (t("clinics", lang), num(meta.get("clinics", 0))),
            (t("regions", lang), num(meta.get("regions", 0))),
            (t("services", lang), num(meta.get("services", 0)))]
    st.markdown('<div class="rail">' + "".join(
        f'<div class="r"><div class="rk">{k}</div><div class="rv">{v}</div></div>'
        for k, v in rail) + '</div>', unsafe_allow_html=True)

    if eng.reference_source == "demo":
        st.markdown(f'<div class="warn" style="margin-top:0;margin-bottom:16px">'
                    f'{t("demo_notice", lang)}</div>', unsafe_allow_html=True)

    # Tabs rather than a nav radio: the suggestion list is itself a radio, and a
    # second radiogroup on the page inherits its styling.
    tab_price, tab_market, tab_method = st.tabs(
        [t("nav_price", lang), t("nav_market", lang), t("nav_method", lang)])
    with tab_price:
        page_price(eng, lang)
    with tab_market:
        page_market(eng, lang)
    with tab_method:
        page_method(eng, lang)

    st.markdown(f'<div class="foot">{t("disclaimer", lang)}</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
