"""Visual identity: an actuarial-report look (paper, ink, one green accent) instead of Streamlit's default.

No external fonts or images, so it works offline and inside the browser build.
"""
import streamlit as st

PAPER, PANEL, INK, MUTED, RULE = "#F4EFE4", "#EAE3D2", "#1E2823", "#5E665F", "#D4CCB8"
ACCENT, CLAY = "#2C5A4C", "#A4472A"
OPTION_COLORS = {"Fully insured": "#66768A", "Self-funded": ACCENT, "Level-funded": "#BF8A2A", "Group captive": CLAY}

# Streamlit config keys, shared by .streamlit/config.toml and the browser build (index.html).
CONFIG = {
    "theme.base": "light", "theme.primaryColor": ACCENT, "theme.backgroundColor": PAPER,
    "theme.secondaryBackgroundColor": PANEL, "theme.textColor": INK,
    "client.toolbarMode": "viewer",
}

SERIF = "'Iowan Old Style','Palatino Linotype',Palatino,'Book Antiqua',Georgia,serif"

CSS = f"""
<style>
:root {{ --paper:{PAPER}; --panel:{PANEL}; --ink:{INK}; --muted:{MUTED}; --rule:{RULE}; --accent:{ACCENT}; --clay:{CLAY}; }}
.stApp {{ background: var(--paper); color: var(--ink); }}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ visibility: hidden; height: 0; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1180px; padding-top: 2.2rem; }}

h1, h2, h3, [data-testid="stMetricValue"] {{ font-family: {SERIF}; font-weight: 600; letter-spacing: -.01em; color: var(--ink); }}
h2, h3 {{ border-bottom: 1px solid var(--rule); padding-bottom: .3rem; }}

.masthead {{ border-top: 3px solid var(--ink); border-bottom: 1px solid var(--ink); padding: .55rem 0 .7rem; margin-bottom: 1.1rem; }}
.masthead .kicker {{ font: 600 .72rem/1 system-ui, sans-serif; letter-spacing: .16em; text-transform: uppercase; color: var(--clay); }}
.masthead .title {{ font: 600 2.15rem/1.15 {SERIF}; letter-spacing: -.015em; margin: .35rem 0 .2rem; }}
.masthead .deck {{ color: var(--muted); font-size: .95rem; max-width: 46rem; }}

.notice {{ border-left: 3px solid var(--clay); background: var(--panel); padding: .55rem .8rem; font-size: .88rem; color: var(--ink); margin: 0 0 1.2rem; }}

[data-testid="stMetric"] {{ border-top: 2px solid var(--ink); padding-top: .45rem; background: transparent; }}
[data-testid="stMetricLabel"] p {{ font: 600 .72rem/1.2 system-ui, sans-serif; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); }}
[data-testid="stMetricValue"] {{ font-size: 2rem; font-variant-numeric: tabular-nums; }}

[data-testid="stSidebar"] {{ background: var(--panel); border-right: 1px solid var(--rule); }}
[data-testid="stSidebar"] h2 {{ font: 600 .75rem/1 system-ui, sans-serif; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); border: 0; margin-top: 1rem; }}

button[role="tab"] p {{ font: 600 .8rem/1 system-ui, sans-serif; letter-spacing: .06em; text-transform: uppercase; }}
.stButton > button, .stDownloadButton > button {{ border-radius: 2px; border: 1px solid var(--ink); background: transparent; color: var(--ink); }}
.stButton > button:hover, .stDownloadButton > button:hover {{ background: var(--ink); color: var(--paper); border-color: var(--ink); }}
[data-testid="stCaptionContainer"] {{ color: var(--muted); }}
[data-testid="stAlert"] {{ border-radius: 2px; }}
</style>
"""


def apply():
    """Inject the stylesheet. Call once, right after set_page_config."""
    st.markdown(CSS, unsafe_allow_html=True)


def masthead(kicker, title, deck):
    st.markdown(f'<div class="masthead"><div class="kicker">{kicker}</div><div class="title">{title}</div>'
                f'<div class="deck">{deck}</div></div>', unsafe_allow_html=True)


def notice(text):
    st.markdown(f'<div class="notice">{text}</div>', unsafe_allow_html=True)


def option_colors(columns):
    """Fixed colour per funding option so the same option looks the same on every chart."""
    return [OPTION_COLORS[c] for c in columns]
