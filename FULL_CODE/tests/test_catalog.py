"""Role A: catalog.validate_product and launch_window contract (CONTRACTS.md 9.2), R4_DATA unset."""

from __future__ import annotations

import datetime as dt

import pytest

import catalog


@pytest.fixture(autouse=True)
def _no_r4_data(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("R4_DATA", raising=False)


def _product() -> dict[str, object]:
    return {
        "sku_id": "NEW-TEST-1",
        "sku_name": "Test kurta",
        "category": "ethnic_wear",
        "sub_category": "kurtas",
        "colour": "Maroon",
        "material": "cotton",
        "price_inr": 1499,
        "brand_tier": "private_label",
        "launch_date": "2026-08-03",
        "marketing_spend_flag": 1,
    }


def test_keeps_every_input_key_and_derives_month_and_band() -> None:
    clean, _ = catalog.validate_product(_product())
    assert set(_product()) <= set(clean)
    assert clean["sku_name"] == "Test kurta"
    assert clean["launch_date"] == "2026-08-03"
    assert clean["launch_month"] == 8
    assert clean["price_band"] in catalog.VALID_BANDS


def test_missing_category_raises() -> None:
    product = _product()
    del product["category"]
    with pytest.raises(ValueError, match="category"):
        catalog.validate_product(product)


def test_missing_keys_are_all_named() -> None:
    product = _product()
    product["brand_tier"] = ""
    del product["marketing_spend_flag"]
    with pytest.raises(ValueError) as info:
        catalog.validate_product(product)
    assert "brand_tier" in str(info.value) and "marketing_spend_flag" in str(info.value)


def test_launch_date_required_without_month() -> None:
    product = _product()
    del product["launch_date"]
    with pytest.raises(ValueError, match="launch_date"):
        catalog.validate_product(product)
    product["launch_month"] = 8
    clean, _ = catalog.validate_product(product)
    assert clean["launch_month"] == 8
    assert "launch_date" not in clean


def test_missing_sku_id_defaults_without_warning() -> None:
    product = _product()
    del product["sku_id"]
    clean, warnings = catalog.validate_product(product)
    assert clean["sku_id"] == "NEW-0001"
    assert not any("sku_id" in w for w in warnings)  # warnings are shown in the New product form


@pytest.mark.parametrize(
    "call",
    [catalog.get_options, catalog.launch_window, lambda: catalog.validate_product(_product())],
    ids=["get_options", "launch_window", "validate_product"],
)
def test_missing_data_folder_raises(tmp_path, monkeypatch, call) -> None:
    import data as data_mod

    monkeypatch.setattr(data_mod, "ROOT", tmp_path / "empty_repo")
    with pytest.raises(FileNotFoundError, match="Searched"):
        call()


def test_launch_window_is_two_mondays_inside_calendar() -> None:
    first, last = catalog.launch_window()
    for day in (first, last):
        assert type(day) is dt.date
        assert day.weekday() == 0
    assert first < last
    # Last calendar week_start is 2026-12-28, so an 8-week launch can start no later than 2026-11-09.
    assert last == dt.date(2026, 11, 9)
