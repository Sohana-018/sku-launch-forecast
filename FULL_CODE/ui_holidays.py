"""Holiday impact tab: how past holiday weeks changed sales, by holiday and by sub-category,
and which forecast weeks are holiday weeks. Explanatory only: forecasts are not changed."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import ui_theme

DATA_ERRORS = (FileNotFoundError, ValueError, KeyError, OSError, ImportError)
NO_PACK_MESSAGE = "Holiday analysis needs the data pack (pack/data)."
CALENDAR_END = dt.date(2026, 12, 28)
BAR_COLOUR = ui_theme.THEME["accent"]
LESS_COLOUR = ui_theme.THEME["negative"]
DISCLAIMER = (
    "These are average uplifts seen in past sales. Our forecasts stay unchanged; "
    "the expected extra units are shown beside holiday weeks."
)


def _data_dir() -> Path:
    """The data folder: R4_DATA when it is set (it must be complete), else the usual lookup."""
    import data as data_mod

    env_dir = os.environ.get("R4_DATA")
    return data_mod.resolve_data_dir(env_dir) if env_dir else data_mod.resolve_data_dir()


@st.cache_data(show_spinner=False)
def _lift_table(data_dir: str) -> pd.DataFrame:
    """holiday_effects.lift_table() for one data folder (the folder is the cache key)."""
    import holiday_effects

    return holiday_effects.lift_table()


@st.cache_data(show_spinner=False)
def _lift_by_subcategory(data_dir: str, flag: str) -> pd.DataFrame:
    import holiday_effects

    return holiday_effects.lift_by_subcategory(flag)


def _first_forecast_monday(data_dir: str) -> pd.Timestamp:
    """Start of the forecast window: the earliest launch_date in new_skus.csv, never before
    catalog.launch_window()'s first Monday (which alone reaches back to the calendar's start)."""
    import catalog

    first_monday = pd.Timestamp(catalog.launch_window()[0])
    path = Path(data_dir) / "new_skus.csv"
    if path.is_file():
        launches = pd.to_datetime(pd.read_csv(path, usecols=["launch_date"])["launch_date"], errors="coerce").dropna()
        if not launches.empty:
            first_monday = max(first_monday, launches.min().normalize())
    return first_monday


@st.cache_data(show_spinner=False)
def _calendar_rows(data_dir: str) -> pd.DataFrame:
    """Holiday weeks from the first forecast Monday to the calendar end: the calendar's names,
    then the labels of switched-on flags not already named ("National holiday" only for a week
    the calendar did not name)."""
    import holiday_effects

    rows = []
    week = _first_forecast_monday(data_dir)
    while week.date() <= CALENDAR_END:
        info = holiday_effects.week_flags(week)
        names = [str(n) for n in info.get("holidays", [])]
        has_calendar_name = bool(names)
        for flag, on in info.get("flags", {}).items():
            label = holiday_effects.FLAG_LABELS.get(flag)
            if not label or int(on or 0) != 1:
                continue
            if has_calendar_name and flag == "has_national_holiday":
                continue
            if not any(label.lower() in n.lower() for n in names):
                names.append(label)
        if names:
            rows.append({"Week starting": week.strftime("%d %b %Y"), "Holidays": ", ".join(names)})
        week += pd.Timedelta(weeks=1)
    return pd.DataFrame(rows, columns=["Week starting", "Holidays"])


def _pct(lift: float) -> int:
    return int(round((float(lift) - 1.0) * 100.0))


def _signed(pct: int) -> str:
    return f"+{pct}%" if pct > 0 else f"{pct}%"


def _plain_sub_category(name: object) -> str:
    text = str(name).strip().lower().replace("t_shirts", "t-shirts")
    return text.replace("_", " ")


def _statements(table: pd.DataFrame) -> list[str]:
    lines = []
    for row in table.sort_values("lift", ascending=False).head(3).itertuples(index=False):
        pct = _pct(row.lift)
        if pct == 0:
            lines.append(f"In {row.label} weeks, past products sold about the same as in ordinary weeks.")
        else:
            more_less = "more" if pct > 0 else "less"
            lines.append(f"In {row.label} weeks, past products sold about {abs(pct)}% {more_less} than in ordinary weeks.")
    lines.append(DISCLAIMER)
    return lines


def _lift_display(table: pd.DataFrame) -> pd.DataFrame:
    shown = table.sort_values("lift", ascending=False)
    return pd.DataFrame({
        "Holiday": shown["label"].astype(str),
        "Extra sales (%)": [_pct(v) for v in shown["lift"]],
        "Weeks seen": shown["n_flagged_weeks"].astype(int),
        "Range across sub-categories": [
            f"{_signed(_pct(lo))} to {_signed(_pct(hi))}" for lo, hi in zip(shown["min_lift"], shown["max_lift"])
        ],
    }).reset_index(drop=True)


def _sub_category_chart(by_sub: pd.DataFrame, label: str) -> alt.Chart:
    chart_df = by_sub.dropna(subset=["lift"]).copy()
    chart_df["Sub-category"] = chart_df["sub_category"].map(_plain_sub_category)
    chart_df["Extra sales (%)"] = [_pct(v) for v in chart_df["lift"]]
    chart_df["Direction"] = ["More" if v >= 0 else "Less" for v in chart_df["Extra sales (%)"]]
    order = chart_df.sort_values("Extra sales (%)", ascending=False)["Sub-category"].tolist()
    return (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Extra sales (%):Q", title=f"Extra sales in {label} weeks (%)"),
            y=alt.Y("Sub-category:N", sort=order, title=None),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(domain=["More", "Less"], range=[BAR_COLOUR, LESS_COLOUR]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Sub-category:N"),
                alt.Tooltip("Extra sales (%):Q", format="+d"),
            ],
        )
        .properties(height=max(160, 28 * len(chart_df)))
    )


def render_holiday_tab() -> None:
    """Draw the Holiday impact tab (CONTRACTS.md 9.2); shows a note instead of failing without the pack."""
    try:
        data_dir = str(_data_dir())
        table = _lift_table(data_dir)
        if table.empty:
            raise ValueError("lift_table() is empty")
    except DATA_ERRORS:
        st.info(NO_PACK_MESSAGE)
        return

    ui_theme.statement_block("How holidays change sales", _statements(table))

    st.markdown("#### Extra sales by holiday")
    st.dataframe(_lift_display(table), hide_index=True, width="stretch")

    st.markdown("#### By sub-category")
    labels = table.sort_values("lift", ascending=False)["label"].astype(str).tolist()
    flag_by_label = dict(zip(table["label"].astype(str), table["flag"].astype(str)))
    label = st.selectbox("Holiday", labels)
    try:
        by_sub = _lift_by_subcategory(data_dir, flag_by_label[label])
    except DATA_ERRORS:
        by_sub = pd.DataFrame()
    if by_sub.empty or by_sub["lift"].dropna().empty:
        st.info(f"No sub-category figures for {label}.")
    else:
        st.altair_chart(_sub_category_chart(by_sub, label), width="stretch")

    st.markdown("#### Holiday weeks in the forecast window")
    try:
        calendar = _calendar_rows(data_dir)
    except DATA_ERRORS:
        st.info(NO_PACK_MESSAGE)
        return
    if calendar.empty:
        st.info("No holiday weeks fall in the forecast window.")
    else:
        st.dataframe(calendar, hide_index=True, width="stretch")
