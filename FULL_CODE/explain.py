"""SHAP-based demand driver explanations for the P50 median model."""

from __future__ import annotations

from collections.abc import Mapping
import math

import pandas as pd
import shap

from config import TOP_N_DRIVERS

# Plain names for the model's non-one-hot feature columns (bundle["feature_columns"]).
PLAIN_NAMES = {
    "analogue_blend": "sales of the 5 most similar past products",
    "price_inr_scaled": "price compared with others in its sub-category",
    "launch_month_sin": "launch month",
    "launch_month_cos": "launch month",
    "marketing_spend_flag": "marketing campaign",
    "week_number": "week after launch",
}
# One-hot prefixes, longest first so "sub_category_" wins over "category_".
_ONE_HOT_PREFIXES = (
    ("sub_category_", "sub-category"),
    ("brand_tier_", "brand tier"),
    ("price_band_", "price band"),
    ("category_", "category"),
    ("colour_", "colour"),
    ("material_", "material"),
)
_VALUE_NAMES = {"t_shirts": "t-shirts"}


def _plain_value(value: str) -> str:
    """A one-hot value as a buyer would write it: t_shirts -> t-shirts, private_label -> private label."""
    return _VALUE_NAMES.get(value, value.replace("_", " ").strip())


def _split_one_hot(feature: str) -> tuple[str, str] | None:
    """(kind, plain value) for a one-hot column such as brand_tier_private_label, else None."""
    for prefix, kind in _ONE_HOT_PREFIXES:
        if feature.startswith(prefix):
            return kind, _plain_value(feature[len(prefix):])
    return None


def plain_label(feature: object) -> str:
    """Plain buyer-facing label for a model feature column; never a raw column name.

    analogue_blend -> "sales of the 5 most similar past products",
    brand_tier_private_label -> "brand tier: private label", colour_Black -> "colour: Black".
    Unknown columns get their underscores replaced by spaces.
    """
    name = str(feature).strip()
    if name in PLAIN_NAMES:
        return PLAIN_NAMES[name]
    one_hot = _split_one_hot(name)
    if one_hot is not None:
        return f"{one_hot[0]}: {one_hot[1]}"
    return " ".join(name.replace("_", " ").split())


def drivers(p50_model, X_new, columns, top_n: int = TOP_N_DRIVERS) -> pd.Series:
    """Compute top_n mean SHAP values for p50_model on X_new, sorted by |value| descending."""
    shap_vals = shap.TreeExplainer(p50_model).shap_values(X_new)
    series = pd.Series(shap_vals.mean(axis=0), index=columns)
    return series.reindex(series.abs().sort_values(ascending=False).index).head(top_n)


def plain_names(series: pd.Series) -> pd.Series:
    """Rename driver Series index labels to plain-English display names."""
    return series.rename(index=PLAIN_NAMES)


DRIVER_UNITS_COLUMNS = ["feature", "label", "units"]


def driver_units(bundle, feature_rows):
    """
    Calculate SHAP driver contributions in demand units
    for one product across its 8 forecast weeks.
    """
    model = bundle["models"][0.5]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(feature_rows)

    # Sum SHAP values across all 8 weeks.
    # Multiply by 0.5 to match the existing explanation pipeline.
    contributions = 0.5 * shap_values.sum(axis=0)

    result = pd.DataFrame({
        "feature": feature_rows.columns,
        "label": [plain_label(col) for col in feature_rows.columns],
        "units": contributions
    })

    # Sort by absolute contribution, highest first.
    result = result.reindex(
        result["units"].abs().sort_values(
            ascending=False,
            kind="mergesort"
        ).index
    ).reset_index(drop=True)

    return result


# ---------------------------------------------------------------------------
# explain_text(): plain sentences for one predict_one() result (CONTRACTS.md 9.2 / 9.3)
# ---------------------------------------------------------------------------
_FALLBACK_REASONS = (
    "This forecast is based on how similar past products sold in their first 8 weeks.",
    "Its price, brand and launch timing also shape the forecast.",
)


def round_units(value: object) -> int:
    """Round a unit count for display: nearest 5 under 100, nearest 10 under 1,000, else nearest 50."""
    num = _num(value)
    if num is None:
        return 0
    size = abs(num)
    step = 5 if size < 100 else 10 if size < 1000 else 50
    return int(step * round(size / step)) * (1 if num >= 0 else -1)


def format_units(value: object) -> str:
    """round_units() with comma thousands separators, e.g. 8302.45 -> "8,300"."""
    return f"{round_units(value):,}"


def _num(value: object) -> float | None:
    try:
        num = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _get(mapping: object, key: str, default: object = None) -> object:
    return mapping.get(key, default) if isinstance(mapping, Mapping) else default


def _clean(text: object) -> str:
    """Display-safe text: no underscores, no 'nan', single spaces."""
    out = "" if text is None else str(text)
    if out.strip().lower() in ("nan", "none"):
        return ""
    return " ".join(out.replace("_", " ").split())


def _same(a: object, b: str) -> bool:
    return _clean(a).lower().replace("-", " ") == b.lower().replace("-", " ")


def _driver_subject(feature: str, product: Mapping) -> tuple[str, str | None]:
    """(subject, fixed sentence or None) describing one driver for this product.

    A one-hot driver (sub_category_, category_, brand_tier_, price_band_, colour_, material_)
    is only described when the product has that value; otherwise, or when the product's
    attribute is unknown, it returns ("", "skip") so the next driver is used instead.
    """
    if feature == "analogue_blend":
        return "", "similar"
    if feature == "price_inr_scaled":
        return "", "price"
    if feature in ("launch_month_sin", "launch_month_cos"):
        return "Its launch month", None
    if feature == "marketing_spend_flag":
        return "Its marketing plan", None
    if feature == "week_number":
        return "The usual week-by-week sales pattern after launch", None
    one_hot = _split_one_hot(feature)
    if one_hot is None:
        return f"Its {plain_label(feature)}", None
    kind, value = one_hot
    key = {"sub-category": "sub_category", "brand tier": "brand_tier", "price band": "price_band"}.get(kind, kind)
    own = product.get(key) if isinstance(product, Mapping) else None
    shown = value.lower() if kind in ("colour", "material") else value
    if own is None or _clean(own) == "" or not _same(own, value):
        return "", "skip"
    phrases = {
        "sub-category": "Being in {v}",
        "category": "Being in the {v} category",
        "brand tier": "Being {v}",
        "price band": "Being in the {v} price band",
        "colour": "Its {v} colour",
        "material": "Its {v} material",
    }
    return phrases[kind].format(v=shown), None


def _reason(driver: Mapping, product: Mapping) -> str | None:
    """One plain sentence for a driver, or None if it is unusable or rounds to 0 units."""
    units = _num(_get(driver, "units"))
    feature = str(_get(driver, "feature", "") or "")
    if units is None or round_units(units) == 0 or not feature:
        return None
    amount = format_units(abs(units))
    adds = units > 0
    subject, fixed = _driver_subject(feature, product)
    if fixed == "skip":
        return None
    if fixed == "similar":
        return (f"Similar past products sold well, which adds about {amount} units." if adds
                else f"Similar past products sold slowly, which takes away about {amount} units.")
    if fixed == "price":
        verb = "adds" if adds else "takes away"
        return f"Its price compared with similar products {verb} about {amount} units."
    verb = "adds" if adds else "takes away"
    return f"{subject} {verb} about {amount} units."


def _join_reasons(reasons: list[str]) -> str:
    parts = [r.strip().rstrip(".") for r in reasons if _clean(r)]
    parts = [p[0].lower() + p[1:] if len(p) > 1 and not p[:2].isupper() else p for p in parts]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0] + "."
    return ", ".join(parts[:-1]) + " and " + parts[-1] + "."


def explain_text(result):
    """Plain-language statements for one predict_one() result (CONTRACTS.md 9.2).

    Returns {"headline", "range", "reasons": [2-3 str], "confidence", "buy", "holiday"}; every
    value is a str except reasons, and holiday may be "". Missing keys never raise.
    """
    result = result if isinstance(result, Mapping) else {}
    total = _get(result, "total", {})
    product = _get(result, "product", {}) or {}

    p50 = _num(_get(total, "p50"))
    headline = (f"Expect about {format_units(p50)} units in the first 8 weeks." if p50 is not None
                else "A forecast for this product is not available yet.")

    p10, p90 = _num(_get(total, "p10")), _num(_get(total, "p90"))
    range_text = (
        f"Sales will most likely land between {format_units(p10)} and {format_units(p90)} units (8 in 10 chance)."
        if p10 is not None and p90 is not None else ""
    )

    drivers = _get(result, "drivers", []) or []
    usable = [d for d in drivers if isinstance(d, Mapping) and _num(d.get("units")) is not None]
    usable.sort(key=lambda d: abs(float(d["units"])), reverse=True)
    reasons: list[str] = []
    for driver in usable:
        sentence = _reason(driver, product)
        if sentence and sentence not in reasons:
            reasons.append(_clean(sentence))
        if len(reasons) == 3:
            break
    for fallback in _FALLBACK_REASONS:
        if len(reasons) >= 2:
            break
        reasons.append(fallback)

    conf = _get(result, "confidence", {}) or {}
    level = _clean(_get(conf, "level", ""))
    conf_reasons = [_clean(r) for r in (_get(conf, "reasons", []) or []) if _clean(r)]
    if level:
        joined = _join_reasons(conf_reasons)
        confidence = f"Confidence is {level}: {joined}" if joined else f"Confidence is {level}."
    else:
        confidence = ""

    buy = _get(result, "buy", {}) or {}
    qty = _num(_get(buy, "qty"))
    if qty is None:
        buy_text = ""
    elif bool(_get(buy, "low_conf", False)):
        buy_text = (f"Buy about {format_units(qty)} units. We added extra cover because this product "
                    "is unlike most past launches.")
    else:
        buy_text = (f"Buy about {format_units(qty)} units. This balances the risk of running out "
                    "against the cost of leftover stock.")

    # The holiday week to describe: the named week with the largest holiday_units (ties go to the
    # earliest week); when no week has holiday_units > 0, the first week with holiday names.
    holiday = ""
    named = []
    for week in _get(result, "weeks", []) or []:
        names = [_clean(n) for n in (_get(week, "holidays", []) or []) if _clean(n)]
        if names:
            units = _num(_get(week, "holiday_units"))
            named.append((units if units is not None and units > 0 else 0.0, week, names))
    if named:
        best = max(named, key=lambda item: item[0])  # max() keeps the first, i.e. earliest, on ties
        _, week, names = best if best[0] > 0 else named[0]
        number = _get(week, "week", "")
        wk_p50, extra = _num(_get(week, "p50")), _num(_get(week, "holiday_units"))
        name = " and ".join(names)
        week_label = f"Week {number} is {name} week" if number not in ("", None) else f"{name} falls in the forecast"
        if wk_p50 and extra is not None and wk_p50 > 0 and extra > 0:
            pct = int(round(100.0 * extra / wk_p50))
            holiday = f"{week_label}: about {pct}% more sales expected."
        else:
            holiday = f"{week_label}."
        if _get(result, "holiday_source") == "average lift" and extra is not None and extra > 0:
            holiday = holiday[:-1] + " (based on past average holiday lift)."

    return {
        "headline": _clean(headline),
        "range": _clean(range_text),
        "reasons": reasons,
        "confidence": confidence,
        "buy": _clean(buy_text),
        "holiday": _clean(holiday),
    }
