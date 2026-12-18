"""Reusable UI components for the Streamlit dashboard."""

import streamlit as st


def card(title, value, description=None):
    """Display a reusable metric card."""
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.subheader(value)

        if description:
            st.caption(description)


def metric_row(metrics):
    """Display metrics in a horizontal row."""
    columns = st.columns(len(metrics))

    for column, metric in zip(columns, metrics):
        with column:
            st.metric(
                label=metric["label"],
                value=metric["value"],
                delta=metric.get("delta"),
            )


def statement_block(title, statements):
    """Display plain-language forecast statements."""
    with st.container(border=True):
        st.markdown(f"### {title}")

        for statement in statements:
            st.write(statement)