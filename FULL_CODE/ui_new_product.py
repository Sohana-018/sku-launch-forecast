"""New-product interactive tab for the Streamlit dashboard."""

from __future__ import annotations

from collections.abc import Mapping
import datetime as dt
import math

import pandas as pd
import streamlit as st

import catalog
import predict

try:
    import ui_theme
except ImportError:
    ui_theme = None  # TODO(D): style with ui_theme.card() and ui_theme.metric_row() when available

OTHER_OPTION = "Other (type it)"
BRAND_TIERS = ("private_label", "national_brand", "premium_brand")
_LABEL_OVERRIDES = {
    "t_shirts": "T-Shirts",
    "home_textiles": "Home Textiles",
    "ethnic_footwear": "Ethnic Footwear",
    "private_label": "Private label",
    "national_brand": "National brand",
    "premium_brand": "Premium brand",
    "value": "Value",
    "mid": "Mid",
    "premium": "Premium",
}


def _display_label(raw: str) -> str:
    """Convert an internal identifier into a plain-English label."""
    key = str(raw).strip()
    if key in _LABEL_OVERRIDES:
        return _LABEL_OVERRIDES[key]
    return key.replace("_", " ").strip().title()


def allowed_mondays(first_monday: dt.date, last_monday: dt.date) -> list[dt.date]:
    """Return every Monday date inside [first_monday, last_monday] inclusive."""
    if not isinstance(first_monday, dt.date) or not isinstance(last_monday, dt.date):
        raise ValueError("Launch window bounds must be dates.")
    if first_monday > last_monday:
        return []
    days_to_monday = (0 - first_monday.weekday()) % 7
    current = first_monday + dt.timedelta(days=days_to_monday)
    mondays: list[dt.date] = []
    while current <= last_monday:
        mondays.append(current)
        current += dt.timedelta(days=7)
    return mondays


def _parse_launch_date(value: object) -> dt.date:
    """Parse a launch date into a datetime.date and verify it falls on a Monday."""
    if isinstance(value, dt.datetime):
        parsed = value.date()
    elif isinstance(value, dt.date):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = dt.date.fromisoformat(value.strip()[:10])
        except ValueError as exc:
            raise ValueError("Please pick a valid launch date (YYYY-MM-DD).") from exc
    else:
        raise ValueError("Please choose a launch Monday.")

    if parsed.weekday() != 0:
        raise ValueError(f"Launch date {parsed.isoformat()} must be a Monday.")
    return parsed


def _resolve_custom_choice(selected: object, custom_text: object, field_label: str) -> str:
    """Return selected value or validated custom text when 'Other (type it)' is active."""
    choice = "" if selected is None else str(selected).strip()
    if not choice:
        raise ValueError(f"Please choose a {field_label.lower()}.")
    if choice == OTHER_OPTION:
        custom = "" if custom_text is None else str(custom_text).strip()
        if not custom:
            raise ValueError(f"Please enter a custom {field_label.lower()}.")
        return custom
    return choice


def build_product(form_values: Mapping[str, object]) -> dict[str, object]:
    """Build a CONTRACTS.md 9.1 product dict from form widget values."""
    if not isinstance(form_values, Mapping):
        raise ValueError("Product form values must be a mapping.")

    category = str(form_values.get("category") or "").strip().lower()
    sub_category = str(form_values.get("sub_category") or "").strip().lower()
    if not category:
        raise ValueError("Please choose a category.")
    if not sub_category:
        raise ValueError("Please choose a sub-category.")

    colour = _resolve_custom_choice(
        form_values.get("colour"), form_values.get("custom_colour"), "Colour"
    )
    material = _resolve_custom_choice(
        form_values.get("material"), form_values.get("custom_material"), "Material"
    )

    raw_price = form_values.get("price_inr")
    try:
        price_num = float(raw_price)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError("Please enter a valid price in INR.") from exc
    if not math.isfinite(price_num) or price_num <= 0.0:
        raise ValueError("Price must be a positive amount in INR.")
    price_inr = int(round(price_num))

    raw_band = str(form_values.get("price_band") or "").strip().lower()
    price_band = raw_band if raw_band in ("value", "mid", "premium") else catalog.price_band_for(sub_category, price_inr)

    brand_tier = str(form_values.get("brand_tier") or "").strip().lower()
    if brand_tier not in BRAND_TIERS:
        raise ValueError("Please choose a valid brand tier.")

    launch_dt = _parse_launch_date(form_values.get("launch_date"))
    raw_mkt = form_values.get("marketing_support", form_values.get("marketing_spend_flag", 0))
    marketing_spend_flag = 1 if bool(int(raw_mkt) if isinstance(raw_mkt, (int, float)) else raw_mkt) else 0

    sku_id = str(form_values.get("sku_id") or "").strip() or "NEW-0001"
    product: dict[str, object] = {"sku_id": sku_id}

    sku_name = str(form_values.get("sku_name") or "").strip()
    if sku_name:
        product["sku_name"] = sku_name

    product.update(
        {
            "category": category,
            "sub_category": sub_category,
            "colour": colour,
            "material": material,
            "price_inr": price_inr,
            "price_band": price_band,
            "brand_tier": brand_tier,
            "launch_date": launch_dt.isoformat(),
            "launch_month": int(launch_dt.month),
            "marketing_spend_flag": marketing_spend_flag,
        }
    )
    return product


def _render_summary_metrics(total: Mapping[str, object], buy: Mapping[str, object], conf: Mapping[str, object]) -> None:
    """Render Phase 1 minimal forecast metrics using ui_theme when available."""
    p50 = float(total["p50"])
    p10 = float(total["p10"])
    p90 = float(total["p90"])
    buy_qty = int(buy["qty"])
    level = str(conf["level"])
    score = float(conf["score"])
    metrics = [
        {"label": "Expected 8-week demand", "value": f"{p50:,.0f} units"},
        {"label": "8-week range (P10–P90)", "value": f"{p10:,.0f} – {p90:,.0f}"},
        {"label": "Recommended buy", "value": f"{buy_qty:,} units", "delta": f"{level} confidence"},
        {"label": "Uncertainty rank score", "value": f"{score:.1f} / 100"},
    ]
    if ui_theme is not None:
        ui_theme.metric_row(metrics)
    else:
        cols = st.columns(len(metrics))
        for col, m in zip(cols, metrics):
            col.metric(m["label"], m["value"], delta=m.get("delta"))


def _render_result(result: Mapping[str, object]) -> None:
    """Render warnings, forecast summary, and 5 look-alike past products."""
    for warning_text in result.get("warnings", ()):
        st.warning(str(warning_text))

    _render_summary_metrics(result["total"], result["buy"], result["confidence"])  # type: ignore[arg-type]

    neighbours = result.get("neighbours", ())
    if neighbours:
        st.markdown("#### Five closest past products")
        nbr_df = pd.DataFrame(
            [
                {
                    "SKU": str(row["sku_id"]),
                    "Product": str(row["sku_name"]),
                    "Distance": round(float(row["distance"]), 3),
                    "8-week units": round(float(row["units_8wk"]), 0),
                }
                for row in neighbours
            ]
        )
        st.dataframe(nbr_df, width="stretch", hide_index=True)


def _format_forecast_error(exc: Exception) -> str:
    """Format forecast submission errors into a plain banner without leaking file paths."""
    if isinstance(exc, FileNotFoundError):
        detail = f"{exc} {getattr(exc, 'filename', '') or ''}".lower()
        data_markers = ("dataset", "sku_attributes", "weekly_sales", "holiday_calendar", "new_skus")
        if any(marker in detail for marker in data_markers):
            return (
                "Could not generate forecast: the competition dataset could not be found "
                "on this machine."
            )
        return (
            "Could not generate forecast: the forecasting model has not been fitted on this "
            "machine. Run `python run.py --mode final` first to fit and save the model."
        )
    if isinstance(exc, KeyError):
        missing = exc.args[0] if exc.args else str(exc)
        return f"Could not generate forecast: missing expected field '{missing}'."
    return f"Could not generate forecast: {exc}"


def render_new_product_tab() -> None:
    """Render the interactive New Product forecasting form and minimal forecast view."""
    st.subheader("Forecast a New Product")
    st.caption("Describe a hypothetical launch to estimate 8-week demand, uncertainty, and similar past launches.")

    try:
        options = catalog.get_options()
        first_monday, last_monday = catalog.launch_window()
    except (FileNotFoundError, ValueError) as exc:
        st.info(f"Product catalog could not be loaded: {exc}")
        return

    if not options:
        st.info("No historical product options are available yet.")
        return

    mondays = allowed_mondays(first_monday, last_monday)
    if not mondays:
        st.info("No valid launch Mondays fall inside the holiday calendar window.")
        return

    categories = sorted(options.keys())
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        category = st.selectbox(
            "Category",
            categories,
            format_func=_display_label,
            key="new_prod_category",
        )
    sub_categories = sorted(options[category].keys())
    with col_b:
        sub_category = st.selectbox(
            "Sub-category",
            sub_categories,
            format_func=_display_label,
            key="new_prod_sub_category",
        )
    with col_c:
        brand_tier = st.selectbox(
            "Brand tier",
            list(BRAND_TIERS),
            format_func=_display_label,
            key="new_prod_brand_tier",
        )

    sub_info = options[category][sub_category]
    colour_options = [*sub_info["colours"], OTHER_OPTION]
    material_options = [*sub_info["materials"], OTHER_OPTION]

    col_col, col_mat = st.columns(2)
    with col_col:
        colour_choice = st.selectbox("Colour", colour_options, key="new_prod_colour")
        custom_colour = ""
        if colour_choice == OTHER_OPTION:
            custom_colour = st.text_input("Custom colour", placeholder="e.g. Teal", key="new_prod_custom_colour")
    with col_mat:
        material_choice = st.selectbox("Material", material_options, key="new_prod_material")
        custom_material = ""
        if material_choice == OTHER_OPTION:
            custom_material = st.text_input(
                "Custom material", placeholder="e.g. Tencel Lyocell", key="new_prod_custom_material"
            )

    price_info = sub_info["price"]
    p_min = max(1, int(price_info["min"]))
    p_typ_low = max(1, int(price_info["typical_low"]))
    p_typ_high = max(1, int(price_info["typical_high"]))
    p_max = max(1, int(price_info["max"]))
    default_price = max(1, int(round(0.5 * (p_typ_low + p_typ_high))))

    col_price, col_band, col_date = st.columns(3)
    with col_price:
        price_inr = st.number_input(
            "Price (INR)",
            min_value=1,
            value=default_price,
            step=50,
            help=f"Typical {_display_label(sub_category)} range: INR {p_typ_low:,} – {p_typ_high:,} (past range: {p_min:,} – {p_max:,}).",
            key=f"new_prod_price_{sub_category}",
        )
    auto_band = catalog.price_band_for(sub_category, float(price_inr))
    with col_band:
        if ui_theme is not None:
            ui_theme.card("Price band", _display_label(auto_band), f"Auto-assigned for {_display_label(sub_category)}")
        else:
            st.text_input("Price band", value=_display_label(auto_band), disabled=True, key="new_prod_price_band")

    default_launch = dt.date(2026, 7, 6)
    default_date_idx = mondays.index(default_launch) if default_launch in mondays else len(mondays) - 1
    with col_date:
        launch_date = st.selectbox(
            "Launch Monday",
            mondays,
            index=default_date_idx,
            format_func=lambda d: d.strftime("%Y-%m-%d (%a)"),
            key="new_prod_launch_date",
        )

    col_name, col_mkt = st.columns([2, 1])
    with col_name:
        sku_name = st.text_input("Product name (optional)", placeholder="e.g. Cotton Straight Kurta", key="new_prod_name")
    with col_mkt:
        marketing_support = st.toggle("Marketing support", value=False, key="new_prod_marketing")

    submitted = st.button("Forecast demand", type="primary", key="new_prod_submit")
    if submitted:
        try:
            product = build_product(
                {
                    "sku_name": sku_name,
                    "category": category,
                    "sub_category": sub_category,
                    "colour": colour_choice,
                    "custom_colour": custom_colour,
                    "material": material_choice,
                    "custom_material": custom_material,
                    "price_inr": price_inr,
                    "price_band": auto_band,
                    "brand_tier": brand_tier,
                    "launch_date": launch_date,
                    "marketing_support": marketing_support,
                }
            )
            result = predict.predict_one(product)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            st.error(_format_forecast_error(exc))
            return
        _render_result(result)
