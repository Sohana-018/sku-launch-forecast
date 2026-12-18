"""Reusable UI components and theme for the Streamlit dashboard (CONTRACTS.md 9.2: all return None)."""

import streamlit as st

THEME = {
    "background": "#0F172A",
    "card_surface": "#1A2437",
    "border": "#2C3A52",
    "text": "#E8EDF5",
    "muted": "#94A3B8",
    "accent": "#3B82F6",
    "positive": "#22C55E",
    "warning": "#F59E0B",
    "negative": "#EF4444",
}

CHART_SERIES = (
    "#3B82F6",
    "#22C55E",
    "#F59E0B",
    "#A78BFA",
)


def theme_css() -> str:
    """Return CSS styling using THEME colours and hiding the sidebar on non-sidebar tabs."""
    t = THEME
    return f"""<style>
.stApp {{
    background-color: {t["background"]};
    color: {t["text"]};
}}
section[data-testid="stSidebar"] {{
    background-color: {t["card_surface"]};
    border-right: 1px solid {t["border"]};
}}
.block-container {{
    padding-top: 1.1rem;
    padding-bottom: 1.5rem;
}}
div[data-testid="stMetric"] {{
    background: {t["card_surface"]};
    border: 1px solid {t["border"]};
    border-radius: 10px;
    padding: 0.75rem 0.95rem;
}}
div[data-testid="stMetricLabel"] p {{
    color: {t["muted"]};
}}
div[data-testid="stMetricValue"] {{
    color: {t["text"]};
}}
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: {t["card_surface"]};
    border-color: {t["border"]} !important;
    border-radius: 10px;
}}
div[data-testid="stExpander"] {{
    background: {t["card_surface"]};
    border: 1px solid {t["border"]};
    border-radius: 10px;
}}
.quiet-source {{
    font-size: 0.75rem;
    color: {t["muted"]};
    margin-top: 0.75rem;
}}
/* Hide sidebar on tabs that do not use sidebar controls (New product = 4th, Holiday impact = 5th) */
.stApp:has([data-baseweb="tab-list"] [role="tab"]:nth-child(4)[aria-selected="true"]) section[data-testid="stSidebar"],
.stApp:has([data-baseweb="tab-list"] [role="tab"]:nth-child(5)[aria-selected="true"]) section[data-testid="stSidebar"],
.stApp:has([data-baseweb="tab-list"] [role="tab"]:nth-child(4)[aria-selected="true"]) [data-testid="collapsedControl"],
.stApp:has([data-baseweb="tab-list"] [role="tab"]:nth-child(5)[aria-selected="true"]) [data-testid="collapsedControl"] {{
    display: none !important;
}}
</style>"""


def apply_theme() -> None:
    """Inject the dashboard CSS theme into the current Streamlit page."""
    st.markdown(theme_css(), unsafe_allow_html=True)


def card(title, value, description=None):
    """Display a bordered card: a bold title, a large value and an optional caption."""
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.subheader(str(value))

        if description:
            st.caption(description)


def metric_row(metrics):
    """Display metrics side by side.

    metrics: list of {"label", "value"} dicts, optionally with "delta", "delta_color"
    ("normal", "inverse" or "off"; default "off" so a text note is not drawn as a rise or fall)
    and "help".
    """
    if not metrics:
        return
    columns = st.columns(len(metrics))

    for column, metric in zip(columns, metrics):
        with column:
            st.metric(
                label=metric["label"],
                value=metric["value"],
                delta=metric.get("delta"),
                delta_color=metric.get("delta_color", "off"),
                help=metric.get("help"),
            )


def statement_block(title, statements):
    """Display plain-language statements in a bordered box; empty statements are skipped."""
    with st.container(border=True):
        if title:
            st.markdown(f"### {title}")

        for statement in statements:
            if statement:
                st.write(statement)
