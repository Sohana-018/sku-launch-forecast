"""Reusable UI components for the Streamlit dashboard (CONTRACTS.md 9.2: all return None)."""

import streamlit as st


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
