"""Unit tests for final-mode similarity encoding, colour normalisation, and weights."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import similarity  # noqa: E402
from tests.pack_guard import resolve_pack_or_skip  # noqa: E402


def test_load_sku_names_map_returns_names_so_far_when_history_lacks_columns(tmp_path, monkeypatch):
    import data as data_mod

    (tmp_path / "sku_attributes_history.csv").write_text("x\n1\n2\n", encoding="utf-8")
    monkeypatch.setattr(data_mod, "resolve_data_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(similarity, "_SKU_NAMES_CACHE", {})
    assert similarity._load_sku_names_map() == {}
    assert similarity._load_sku_names_map(pd.DataFrame({"x": [1]})) == {}
    (tmp_path / "sku_attributes_history.csv").unlink()
    assert similarity._load_sku_names_map() == {}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("BLACK", "Black"),
        ("  black ", "Black"),
        ("white", "White"),
        ("navy blue", "Navy Blue"),
        ("Navy", "Navy Blue"),
        ("off white", "Off White"),
        ("Off-White", "Off White"),
        ("Multi-colour", "Multicolour"),
        ("Multi", "Multicolour"),
        ("Light Blue Wash", "Light Wash Blue"),
        ("Baby Pink", "Pastel Pink"),
        ("Charcoal", "Charcoal Grey"),
        ("Mustard", "Mustard Yellow"),
        ("Gray", "Grey"),
        # Silver and Steel Silver stay separate; history-only real colours are unmapped
        ("Silver", "Silver"),
        ("Steel Silver", "Steel Silver"),
        ("Cream", "Cream"),
        ("Orange", "Orange"),
        ("Rust", "Rust"),
        # Unknown / unseen values return title-cased
        ("  neon green ", "Neon Green"),
        ("lilac", "Lilac"),
        ("teal", "Teal"),
        ("terracotta", "Terracotta"),
    ],
)
def test_normalise_colour(raw, expected):
    assert similarity.normalise_colour(raw) == expected


def _make_in_memory_history() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "sku_id": "H-01",
            "sku_name": "Kurta - Black",
            "category": "apparel",
            "sub_category": "kurtas",
            "colour": "BLACK",
            "material": "Cotton",
            "price_inr": 1000,
            "price_band": "mid",
            "brand_tier": "national_brand",
            "launch_date": "2024-01-01",
            "launch_month": 1,
            "marketing_spend_flag": 1,
        },
        {
            "sku_id": "H-02",
            "sku_name": "Kurta - Pastel Pink",
            "category": "apparel",
            "sub_category": "kurtas",
            "colour": "Baby Pink",
            "material": "",
            "price_inr": 2000,
            "price_band": "premium",
            "brand_tier": "premium_brand",
            "launch_date": "2024-06-03",
            "launch_month": 6,
            "marketing_spend_flag": 0,
        },
        {
            "sku_id": "H-03",
            "sku_name": "T-Shirt - Navy Blue",
            "category": "apparel",
            "sub_category": "t_shirts",
            "colour": "Navy",
            "material": "Organic Cotton",
            "price_inr": 400,
            "price_band": "value",
            "brand_tier": "private_label",
            "launch_date": "2024-07-01",
            "launch_month": 7,
            "marketing_spend_flag": 1,
        },
        {
            "sku_id": "H-04",
            "sku_name": "T-Shirt - Off White",
            "category": "apparel",
            "sub_category": "t_shirts",
            "colour": "Off-White",
            "material": "Cotton",
            "price_inr": 600,
            "price_band": "mid",
            "brand_tier": "national_brand",
            "launch_date": "2024-08-05",
            "launch_month": 8,
            "marketing_spend_flag": 0,
        },
        {
            "sku_id": "H-05",
            "sku_name": "Sneakers - Grey",
            "category": "footwear",
            "sub_category": "sneakers",
            "colour": "Gray",
            "material": "Mesh",
            "price_inr": 1500,
            "price_band": "value",
            "brand_tier": "private_label",
            "launch_date": "2024-02-05",
            "launch_month": 2,
            "marketing_spend_flag": 1,
        },
        {
            "sku_id": "H-06",
            "sku_name": "Sneakers - Light Wash Blue",
            "category": "footwear",
            "sub_category": "sneakers",
            "colour": "Light Blue Wash",
            "material": "Canvas",
            "price_inr": 2500,
            "price_band": "mid",
            "brand_tier": "national_brand",
            "launch_date": "2024-09-02",
            "launch_month": 9,
            "marketing_spend_flag": 0,
        },
        {
            "sku_id": "H-07",
            "sku_name": "Jutti - Silver",
            "category": "footwear",
            "sub_category": "ethnic_footwear",
            "colour": "Silver",
            "material": None,
            "price_inr": 1200,
            "price_band": "value",
            "brand_tier": "private_label",
            "launch_date": "2024-03-04",
            "launch_month": 3,
            "marketing_spend_flag": 0,
        },
        {
            "sku_id": "H-08",
            "sku_name": "Bedsheet - Multicolour",
            "category": "home_textiles",
            "sub_category": "bedsheets",
            "colour": "Multi-colour",
            "material": "Cotton",
            "price_inr": 1800,
            "price_band": "mid",
            "brand_tier": "national_brand",
            "launch_date": "2024-04-01",
            "launch_month": 4,
            "marketing_spend_flag": 1,
        },
        {
            "sku_id": "H-09",
            "sku_name": "Cookware - Steel Silver",
            "category": "kitchenware",
            "sub_category": "cookware",
            "colour": "Steel Silver",
            "material": "Stainless Steel",
            "price_inr": 3000,
            "price_band": "mid",
            "brand_tier": "private_label",
            "launch_date": "2024-10-07",
            "launch_month": 10,
            "marketing_spend_flag": 1,
        },
        {
            "sku_id": "H-10",
            "sku_name": "Cookware - Mustard Yellow",
            "category": "kitchenware",
            "sub_category": "cookware",
            "colour": "Mustard",
            "material": "Cast Iron",
            "price_inr": 5000,
            "price_band": "premium",
            "brand_tier": "premium_brand",
            "launch_date": "2024-11-04",
            "launch_month": 11,
            "marketing_spend_flag": 0,
        },
    ])


def test_fit_encoder_and_final_vector_length():
    hist = _make_in_memory_history()
    enc = similarity.fit_encoder(hist)

    assert enc["category"] == ["apparel", "footwear", "home_textiles", "kitchenware"]
    assert enc["sub_category"] == [
        "bedsheets",
        "cookware",
        "ethnic_footwear",
        "kurtas",
        "sneakers",
        "t_shirts",
    ]
    assert enc["price_band"] == ["mid", "premium", "value"]
    assert enc["brand_tier"] == ["national_brand", "premium_brand", "private_label"]
    assert enc["colour"] == [
        "Black",
        "Grey",
        "Light Wash Blue",
        "Multicolour",
        "Mustard Yellow",
        "Navy Blue",
        "Off White",
        "Pastel Pink",
        "Silver",
        "Steel Silver",
    ]
    assert "unknown" in enc["material"]
    assert enc["price_stats"]["kurtas"] == {"mean": 1500.0, "std": 500.0}

    expected_len = (
        len(enc["category"])
        + len(enc["sub_category"])
        + len(enc["price_band"])
        + len(enc["brand_tier"])
        + len(enc["colour"])
        + len(enc["material"])
        + 1  # scaled price_inr
        + 2  # sin/cos launch_month
        + 1  # marketing_spend_flag
    )
    vec = similarity.features(hist.iloc[0], encoder=enc, mode="final")
    assert vec.ndim == 1
    assert vec.dtype == float
    assert len(vec) == expected_len
    # Last 4 elements: scaled price_inr (-1.0 for 1000 vs mean=1500, std=500), sin(pi/6), cos(pi/6), marketing=1
    np.testing.assert_allclose(
        vec[-4:],
        [
            similarity.FINAL_WEIGHTS["price_inr"] * -1.0,
            similarity.FINAL_WEIGHTS["launch_month"] * np.sin(2.0 * np.pi * 1 / 12.0),
            similarity.FINAL_WEIGHTS["launch_month"] * np.cos(2.0 * np.pi * 1 / 12.0),
            similarity.FINAL_WEIGHTS["marketing_spend_flag"] * 1.0,
        ],
        rtol=0.0,
        atol=1e-12,
    )


def test_blank_material_maps_to_unknown_slot():
    hist = _make_in_memory_history()
    enc = similarity.fit_encoder(hist)
    vec = similarity.features(hist.iloc[1], encoder=enc, mode="final")

    mat_start = (
        len(enc["category"])
        + len(enc["sub_category"])
        + len(enc["price_band"])
        + len(enc["brand_tier"])
        + len(enc["colour"])
    )
    unknown_idx = mat_start + enc["material"].index("unknown")
    assert vec[unknown_idx] == similarity.FINAL_WEIGHTS["material"]
    assert similarity.has_unseen_attributes(hist.iloc[1], enc) is False


def test_unseen_colour_material_zero_slice_and_confidence():
    hist = _make_in_memory_history()
    enc = similarity.fit_encoder(hist)
    unseen_sku = pd.Series({
        "sku_id": "N-1",
        "sku_name": "Brand Kurta - Lilac",
        "category": "apparel",
        "sub_category": "kurtas",
        "colour": "Lilac",
        "material": "Velvet",
        "price_inr": 1500,
        "price_band": "mid",
        "brand_tier": "national_brand",
        "launch_date": "2026-07-06",
        "launch_month": 7,
        "marketing_spend_flag": 1,
    })
    vec = similarity.features(unseen_sku, encoder=enc, mode="final")
    colour_start = (
        len(enc["category"])
        + len(enc["sub_category"])
        + len(enc["price_band"])
        + len(enc["brand_tier"])
    )
    mat_start = colour_start + len(enc["colour"])
    mat_end = mat_start + len(enc["material"])

    assert np.all(vec[colour_start:mat_start] == 0.0)
    assert np.all(vec[mat_start:mat_end] == 0.0)
    assert similarity.has_unseen_attributes(unseen_sku, enc) is True

    is_low, _, label, reason = similarity.confidence(
        np.array([0.1, 0.2]), threshold=5.0, mode="final", has_unseen=True
    )
    assert is_low is True
    assert label == "low confidence"
    assert "unseen" in reason


def test_final_neighbour_weights_uses_0_25():
    dists = np.array([0.0, 0.75, 1.75])
    got = similarity.neighbour_weights(dists, mode="final")
    raw = 1.0 / (dists + 0.25)
    expected = raw / raw.sum()
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-12)


def test_find_neighbours_final_breaks_ties_by_sku_id_ascending():
    hist = _make_in_memory_history()
    dup_a = hist.iloc[0].copy()
    dup_a["sku_id"] = "SKU-A"
    dup_z = hist.iloc[0].copy()
    dup_z["sku_id"] = "SKU-Z"
    # Put SKU-Z before SKU-A to prove order is driven by sku_id, not row position
    pool_df = pd.concat([pd.DataFrame([dup_z, dup_a]), hist.iloc[1:]], ignore_index=True)

    enc = similarity.fit_encoder(pool_df)
    pool_f = np.array([similarity.features(r, encoder=enc, mode="final") for _, r in pool_df.iterrows()])
    query_f = similarity.features(dup_a, encoder=enc, mode="final")

    idx, dists = similarity.find_neighbours(
        query_f,
        pool_f,
        k=3,
        mode="final",
        pool_sku_ids=pool_df["sku_id"],
    )
    assert pool_df.iloc[idx[:2]]["sku_id"].tolist() == ["SKU-A", "SKU-Z"]
    assert dists[0] == 0.0 and dists[1] == 0.0

    # Also verify exclude_index keeps sku_id tie-breaking aligned
    idx_ex, _ = similarity.find_neighbours(
        pool_f[2],
        pool_f,
        k=5,
        exclude_index=2,
        mode="final",
        pool_sku_ids=pool_df["sku_id"],
    )
    assert 2 not in idx_ex
    tied_pos = [pos for pos, sid in enumerate(pool_df.iloc[idx_ex]["sku_id"]) if sid in ("SKU-A", "SKU-Z")]
    if len(tied_pos) == 2:
        assert pool_df.iloc[idx_ex[tied_pos]]["sku_id"].tolist() == ["SKU-A", "SKU-Z"]


def test_find_neighbours_final_ties_within_float_noise_use_sku_id():
    # Two rows whose distances differ only in the last float digit, e.g.
    # 1.545933960015825 vs 1.5459339600158253. The noisier (larger) one has the smaller sku_id,
    # so without rounding the sku_id tie-break would never fire.
    d = 1.545933960015825
    d_noise = float(np.nextafter(d, np.inf))
    assert d_noise != d and d_noise - d < 1e-12
    pool_f = np.array([[d], [d_noise], [3.0]])
    pool_ids = ["SKU-B", "SKU-A", "SKU-C"]
    target = np.array([0.0])

    idx, dists = similarity.find_neighbours(target, pool_f, k=3, mode="final", pool_sku_ids=pool_ids)
    assert [pool_ids[i] for i in idx] == ["SKU-A", "SKU-B", "SKU-C"]
    assert dists[0] == dists[1] == round(d, 9)

    # Row order in the pool must not matter
    rev_f, rev_ids = pool_f[::-1], pool_ids[::-1]
    idx_r, _ = similarity.find_neighbours(target, rev_f, k=2, mode="final", pool_sku_ids=rev_ids)
    assert [rev_ids[i] for i in idx_r] == ["SKU-A", "SKU-B"]

    # Baseline mode is unchanged: raw distances, no rounding
    idx_b, dists_b = similarity.find_neighbours(target, pool_f, k=2, mode="baseline")
    assert idx_b.tolist() == [0, 1]
    assert dists_b.tolist() == [d, d_noise]


def test_find_neighbours_final_requires_pool_sku_ids():
    hist = _make_in_memory_history()
    enc = similarity.fit_encoder(hist)
    pool_f = np.array([similarity.features(r, encoder=enc, mode="final") for _, r in hist.iterrows()])
    with pytest.raises(ValueError, match="pool_sku_ids"):
        similarity.find_neighbours(pool_f[0], pool_f, k=3, mode="final")


def test_fit_encoder_zero_std_single_row_and_unseen_subcategory():
    hist = _make_in_memory_history()
    # Add two rows for 'rainwear' with identical price_inr -> std == 0
    r1 = hist.iloc[0].copy()
    r1["sku_id"] = "H-11"
    r1["sub_category"] = "rainwear"
    r1["price_inr"] = 999
    r2 = r1.copy()
    r2["sku_id"] = "H-12"
    hist_ext = pd.concat([hist, pd.DataFrame([r1, r2])], ignore_index=True)

    enc = similarity.fit_encoder(hist_ext)
    # std == 0 (rainwear) and < 2 rows (ethnic_footwear) both fall back to std = 1.0
    assert enc["price_stats"]["rainwear"] == {"mean": 999.0, "std": 1.0}
    assert enc["price_stats"]["ethnic_footwear"] == {"mean": 1200.0, "std": 1.0}

    vec_zero_std = similarity.features(r1, encoder=enc, mode="final")
    assert np.isfinite(vec_zero_std).all()
    assert vec_zero_std[-4] == 0.0

    single_row_query = hist_ext.loc[hist_ext["sub_category"] == "ethnic_footwear"].iloc[0].copy()
    single_row_query["price_inr"] = 1205
    vec_single = similarity.features(single_row_query, encoder=enc, mode="final")
    assert np.isfinite(vec_single).all()
    assert vec_single[-4] == similarity.FINAL_WEIGHTS["price_inr"] * 5.0

    unseen_sub = hist_ext.iloc[0].copy()
    unseen_sub["sub_category"] = "luggage"
    unseen_sub["price_inr"] = 9999
    vec_unseen = similarity.features(unseen_sub, encoder=enc, mode="final")
    assert np.isfinite(vec_unseen).all()
    assert vec_unseen[-4] == 0.0


def test_neighbours_for_matches_batch_on_ten_pack_skus_and_unseen():
    ddir = resolve_pack_or_skip()
    import data as data_mod
    import model as model_mod
    import predict as predict_mod
    raw_h = pd.read_csv(ddir / "sku_attributes_history.csv", dtype={"sku_id": str})
    raw_h["sku_id"] = raw_h["sku_id"].astype(str).str.strip()
    sku_name_map = dict(zip(raw_h["sku_id"], raw_h["sku_name"].astype(str).str.strip()))

    curves, elig_attrs = data_mod.build_training_table(
        attrs_path=ddir / "sku_attributes_history.csv",
        sales_path=ddir / "weekly_sales_history.csv",
        calendar_path=ddir / "holiday_calendar.csv",
        verbose=False,
    )
    pool = model_mod.build_analogue_pool(elig_attrs, curves, full_history_attrs=raw_h)
    bundle = {"pool": pool, "encoder": pool["encoder"], "settings": {"k": 5}}

    new_skus = predict_mod.load_new_skus_table(ddir / "new_skus.csv").head(10)
    target_features, _, _ = model_mod.build_sku_features(new_skus, encoder=bundle["encoder"], mode="final")

    for i, (_, row) in enumerate(new_skus.iterrows()):
        near_idx, batch_dists = similarity.find_neighbours(
            target_features[i],
            pool["features"],
            k=5,
            mode="final",
            pool_sku_ids=pool["sku_ids"],
        )
        batch_ids = [str(pool["sku_ids"][j]) for j in near_idx]
        batch_units = [float(np.sum(pool["sales"][j])) for j in near_idx]

        got = similarity.neighbours_for(row.to_dict(), bundle)
        assert len(got) == 5
        assert [g["sku_id"] for g in got] == batch_ids
        assert [g["sku_name"] for g in got] == [sku_name_map[sid] for sid in batch_ids]
        np.testing.assert_allclose([g["distance"] for g in got], batch_dists, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose([g["units_8wk"] for g in got], batch_units, rtol=0.0, atol=1e-12)
        assert [g["distance"] for g in got] == sorted(g["distance"] for g in got)

    unseen_product = {
        "sku_id": "NEW-UNSEEN-001",
        "category": "apparel",
        "sub_category": "kurtas",
        "colour": "Unicorn Sparkle",
        "material": "Space Foam",
        "price_inr": 1299,
        "price_band": "mid",
        "brand_tier": "national_brand",
        "launch_month": 8,
        "marketing_spend_flag": 1,
    }
    unseen_nbrs = similarity.neighbours_for(unseen_product, bundle)
    assert len(unseen_nbrs) == 5
    assert all(set(r.keys()) == {"sku_id", "sku_name", "distance", "units_8wk"} for r in unseen_nbrs)
    assert [r["distance"] for r in unseen_nbrs] == sorted(r["distance"] for r in unseen_nbrs)
