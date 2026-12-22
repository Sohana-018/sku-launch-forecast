"""Unit tests for uncertainty.py using small in-memory tables."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import uncertainty  # noqa: E402
from tests.pack_guard import resolve_pack_or_skip  # noqa: E402

CLUSTERS = ["CL-1", "CL-2", "CL-3", "CL-4", "CL-5", "CL-6"]


def _make_history_and_sales(identical_sales: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    hist_rows = []
    sales_rows = []
    base_launch = pd.Timestamp("2024-01-01")
    for i in range(6):
        sku_id = f"H-{i:02d}"
        hist_rows.append({
            "sku_id": sku_id,
            "sku_name": f"Kurta {i}",
            "category": "apparel",
            "sub_category": "kurtas",
            "colour": "Black" if i < 4 else "White",
            "material": "Cotton" if i < 5 else "",
            "price_inr": 1000 + 50 * i,
            "price_band": "mid",
            "brand_tier": "national_brand",
            "launch_date": base_launch.strftime("%Y-%m-%d"),
            "launch_month": 1,
            "marketing_spend_flag": 1,
        })
        weekly_total = 60 if identical_sales else (60 + 30 * i)
        per_cluster = weekly_total // len(CLUSTERS)
        for wk in range(1, 9):
            wk_start = (base_launch + pd.Timedelta(days=7 * (wk - 1))).strftime("%Y-%m-%d")
            for cl in CLUSTERS:
                sales_rows.append({
                    "sku_id": sku_id,
                    "week_start": wk_start,
                    "cluster_id": cl,
                    "units_sold": per_cluster,
                })
    return pd.DataFrame(hist_rows), pd.DataFrame(sales_rows)


def _make_new_sku(sku_id: str, colour: str = "Black", material: str = "Cotton") -> dict:
    return {
        "sku_id": sku_id,
        "sku_name": f"New Kurta - {colour}",
        "category": "apparel",
        "sub_category": "kurtas",
        "colour": colour,
        "material": material,
        "price_inr": 1000,
        "price_band": "mid",
        "brand_tier": "national_brand",
        "launch_date": "2026-07-06",
        "launch_month": 7,
        "marketing_spend_flag": 1,
    }


def _make_predictions(sku_specs: dict[str, tuple[float, float, float]]) -> pd.DataFrame:
    rows = []
    for sku_id, (p10, p50, p90) in sku_specs.items():
        for wk in range(1, 9):
            rows.append({
                "sku_id": sku_id,
                "week_number": wk,
                "p10": p10,
                "p50": p50,
                "p90": p90,
            })
    return pd.DataFrame(rows)


def test_unseen_colour_material_and_both():
    hist, sales = _make_history_and_sales()
    new_df = pd.DataFrame([
        _make_new_sku("N-SEEN", colour="Black", material="Cotton"),
        _make_new_sku("N-COL", colour="Lilac", material="Cotton"),
        _make_new_sku("N-MAT", colour="Black", material="Velvet"),
        _make_new_sku("N-BOTH", colour="Lilac", material="Velvet"),
    ])
    preds = _make_predictions({
        "N-SEEN": (10.0, 20.0, 30.0),
        "N-COL": (10.0, 20.0, 30.0),
        "N-MAT": (10.0, 20.0, 30.0),
        "N-BOTH": (10.0, 20.0, 30.0),
    })

    out, is_partial = uncertainty.unsure_score(new_df, hist, sales, predictions_df=preds)
    assert is_partial is False
    assert not out["is_partial"].any()

    out = out.set_index("sku_id")
    assert out.loc["N-SEEN", "unseen"] == 0.0
    assert out.loc["N-COL", "unseen"] == 0.5
    assert bool(out.loc["N-COL", "unseen_colour"]) is True
    assert bool(out.loc["N-COL", "unseen_material"]) is False
    assert out.loc["N-MAT", "unseen"] == 0.5
    assert bool(out.loc["N-MAT", "unseen_colour"]) is False
    assert bool(out.loc["N-MAT", "unseen_material"]) is True
    assert out.loc["N-BOTH", "unseen"] == 1.0
    assert bool(out.loc["N-BOTH", "unseen_colour"]) is True
    assert bool(out.loc["N-BOTH", "unseen_material"]) is True
    assert out.loc["N-BOTH", "unsure_score"] > out.loc["N-COL", "unsure_score"] > out.loc["N-SEEN", "unsure_score"]
    for sid in ("N-SEEN", "N-COL", "N-MAT", "N-BOTH"):
        r = out.loc[sid]
        expected = 100.0 * sum(float(config.UNCERTAINTY_WEIGHTS[k]) * float(r[k]) for k in config.UNCERTAINTY_WEIGHTS)
        assert np.isclose(float(r["unsure_score"]), expected, rtol=0.0, atol=1e-12)


def test_identical_neighbours_gives_zero_disagreement():
    hist, sales = _make_history_and_sales(identical_sales=True)
    new_df = pd.DataFrame([_make_new_sku("N-IDENT")])
    preds = _make_predictions({"N-IDENT": (10.0, 20.0, 30.0)})

    out, is_partial = uncertainty.unsure_score(new_df, hist, sales, predictions_df=preds)
    assert is_partial is False
    assert out.loc[0, "raw_disagreement"] == 0.0
    assert out.loc[0, "disagreement"] == 0.0
    assert np.isfinite(out.loc[0, "unsure_score"])


def test_zero_p50_and_zero_sales_no_nan_or_inf():
    hist, sales = _make_history_and_sales()
    sales_zero = sales.copy()
    sales_zero["units_sold"] = 0
    new_df = pd.DataFrame([
        _make_new_sku("N-ZERO-P50"),
        _make_new_sku("N-NORM"),
    ])
    preds = _make_predictions({
        "N-ZERO-P50": (0.0, 0.0, 5.0),
        "N-NORM": (10.0, 20.0, 20.0),
    })

    out, is_partial = uncertainty.unsure_score(new_df, hist, sales_zero, predictions_df=preds)
    assert is_partial is False
    out = out.set_index("sku_id")
    numeric_cols = ["distance", "disagreement", "range_width", "unseen", "unsure_score"]
    assert np.isfinite(out[numeric_cols].to_numpy()).all()
    assert out.loc["N-ZERO-P50", "disagreement"] == 0.0
    assert out.loc["N-ZERO-P50", "range_width"] == 1.0
    assert out.loc["N-NORM", "range_width"] == 0.0


def test_missing_predictions_returns_partial_without_renormalising():
    hist, sales = _make_history_and_sales(identical_sales=True)
    new_df = pd.DataFrame([_make_new_sku("N-BOTH", colour="Lilac", material="Velvet")])

    out, is_partial = uncertainty.unsure_score(new_df, hist, sales, predictions_df=None)
    assert is_partial is True
    assert bool(out["is_partial"].all()) is True

    row = out.iloc[0]
    assert row["range_width"] == 0.0
    # Unrenormalised weights: range_width contributes 0 without dividing remaining weights by 0.70
    expected_score = 100.0 * (
        config.UNCERTAINTY_WEIGHTS["distance"] * row["distance"]
        + config.UNCERTAINTY_WEIGHTS["disagreement"] * row["disagreement"]
        + config.UNCERTAINTY_WEIGHTS["unseen"] * row["unseen"]
    )
    assert np.isclose(row["unsure_score"], expected_score, rtol=0.0, atol=1e-12)
    assert 0.0 <= row["unsure_score"] <= 70.0


def test_naive_order_fallback_excludes_prehistory_and_never_nan():
    hist, sales = _make_history_and_sales(identical_sales=False)
    # _make_history_and_sales creates 6 'apparel' + 'mid' SKUs with 8-week totals: 480, 720, 960, 1200, 1440, 1680 (mean=1080)
    # Add 2 'apparel' + 'premium' SKUs (< 3 -> falls back to 'apparel' category average)
    # Add 1 pre-history 'apparel' + 'premium' SKU (launch_date < 2023-07-03 -> must be excluded!)
    extra_hist = pd.DataFrame([
        {
            "sku_id": "H-P1",
            "sku_name": "Kurta P1",
            "category": "apparel",
            "sub_category": "kurtas",
            "colour": "Black",
            "material": "Cotton",
            "price_inr": 3000,
            "price_band": "premium",
            "brand_tier": "premium_brand",
            "launch_date": "2024-01-01",
            "launch_month": 1,
            "marketing_spend_flag": 1,
        },
        {
            "sku_id": "H-P2",
            "sku_name": "Kurta P2",
            "category": "apparel",
            "sub_category": "kurtas",
            "colour": "White",
            "material": "Cotton",
            "price_inr": 3200,
            "price_band": "premium",
            "brand_tier": "premium_brand",
            "launch_date": "2024-01-01",
            "launch_month": 1,
            "marketing_spend_flag": 1,
        },
        {
            "sku_id": "H-PRE",
            "sku_name": "Kurta Pre",
            "category": "apparel",
            "sub_category": "kurtas",
            "colour": "White",
            "material": "Cotton",
            "price_inr": 3500,
            "price_band": "premium",
            "brand_tier": "premium_brand",
            "launch_date": "2023-01-02",
            "launch_month": 1,
            "marketing_spend_flag": 1,
        },
    ])
    extra_sales_rows = []
    for sid, launch_str, wk_tot in [
        ("H-P1", "2024-01-01", 300),
        ("H-P2", "2024-01-01", 300),
        ("H-PRE", "2023-01-02", 60000),
    ]:
        base = pd.Timestamp(launch_str)
        for wk in range(1, 9):
            ws = (base + pd.Timedelta(days=7 * (wk - 1))).strftime("%Y-%m-%d")
            for cl in CLUSTERS:
                extra_sales_rows.append({
                    "sku_id": sid,
                    "week_start": ws,
                    "cluster_id": cl,
                    "units_sold": wk_tot // len(CLUSTERS),
                })

    full_hist = pd.concat([hist, extra_hist], ignore_index=True)
    full_sales = pd.concat([sales, pd.DataFrame(extra_sales_rows)], ignore_index=True)

    # Exact (apparel, mid) has 6 SKUs >= 3 -> mean of 480, 720, 960, 1200, 1440, 1680 = 1080
    mid_val = uncertainty.naive_order("apparel", "mid", history_df=full_hist, weekly_sales_df=full_sales)
    assert np.isfinite(mid_val)
    assert np.isclose(mid_val, 1080.0, rtol=0.0, atol=1e-12)

    # (apparel, premium) has only 2 eligible SKUs (H-PRE excluded!) -> falls back to apparel category average:
    # (480 + 720 + 960 + 1200 + 1440 + 1680 + 2400 + 2400) / 8 = 1410.0
    prem_val = uncertainty.naive_order("apparel", "premium", history_df=full_hist, weekly_sales_df=full_sales)
    assert np.isfinite(prem_val)
    assert np.isclose(prem_val, 1410.0, rtol=0.0, atol=1e-12)

    # Unseen category -> still returns a finite number, never NaN
    unseen_val = uncertainty.naive_order("luggage", "mid", history_df=full_hist, weekly_sales_df=full_sales)
    assert np.isfinite(unseen_val)
    assert unseen_val >= 0.0

    # Empty history -> returns 0.0, never NaN
    empty_val = uncertainty.naive_order("apparel", "mid", history_df=full_hist.iloc[0:0], weekly_sales_df=full_sales.iloc[0:0])
    assert np.isfinite(empty_val)
    assert empty_val == 0.0


def test_least_confident_reasons_differ_and_no_nan_or_none(tmp_path, capsys):
    hist, sales = _make_history_and_sales()
    new_df = pd.DataFrame([
        _make_new_sku("N-SEEN", colour="Black", material="Cotton"),
        _make_new_sku("N-COL", colour="Lilac", material="Cotton"),
        _make_new_sku("N-MAT", colour="Black", material="Velvet"),
        _make_new_sku("N-BOTH", colour="Lilac", material="Velvet"),
    ])
    preds = _make_predictions({
        "N-SEEN": (10.0, 20.0, 25.0),
        "N-COL": (10.0, 20.0, 40.0),
        "N-MAT": (10.0, 20.0, 60.0),
        "N-BOTH": (10.0, 20.0, 90.0),
    })

    top_n, all_scores, is_partial = uncertainty.least_confident(
        n=3,
        new_skus_df=new_df,
        history_df=hist,
        weekly_sales_df=sales,
        predictions_df=preds,
        return_all=True,
    )
    out_text = capsys.readouterr().out
    assert "range width included" in out_text
    assert is_partial is False
    assert len(top_n) == 3

    for _, r in all_scores.iterrows():
        r1, r2 = str(r["reason_1"]), str(r["reason_2"])
        assert r1 != r2
        for txt in (r1, r2):
            assert "NaN" not in txt
            assert "nan" not in txt.lower().split()
            assert "None" not in txt

    # Missing predictions prints "range width not included" and still produces valid distinct reasons
    missing_pred = tmp_path / "missing.csv"
    top_partial = uncertainty.least_confident(
        n=2,
        new_skus_df=new_df,
        history_df=hist,
        weekly_sales_df=sales,
        predictions_path=missing_pred,
    )
    out_partial = capsys.readouterr().out
    assert "range width not included" in out_partial
    assert len(top_partial) == 2
    for _, r in top_partial.iterrows():
        assert r["reason_1"] != r["reason_2"]
        assert "NaN" not in r["reason_1"] and "None" not in r["reason_1"]
        assert "NaN" not in r["reason_2"] and "None" not in r["reason_2"]


def test_unseen_gt_zero_always_included_in_reasons():
    # Make distance, disagreement, and range_width all huge so unseen (0.20*0.5 = 0.10)
    # is smaller than all three other weighted components, yet must still appear in the two reasons.
    hist, sales = _make_history_and_sales(identical_sales=False)
    new_df = pd.DataFrame([
        _make_new_sku("N-BASE", colour="Black", material="Cotton"),
        {
            **_make_new_sku("N-UNSEEN-MAT", colour="Black", material="Tencel Lyocell"),
            "price_inr": 5000,
            "price_band": "premium",
            "brand_tier": "premium_brand",
        },
        {
            **_make_new_sku("N-UNSEEN-COL", colour="Teal", material="Cotton"),
            "price_inr": 5000,
            "price_band": "premium",
            "brand_tier": "premium_brand",
        },
        {
            **_make_new_sku("N-UNSEEN-BOTH", colour="Teal", material="Tencel Lyocell"),
            "price_inr": 5000,
            "price_band": "premium",
            "brand_tier": "premium_brand",
        },
    ])
    preds = _make_predictions({
        "N-BASE": (10.0, 20.0, 21.0),
        "N-UNSEEN-MAT": (0.0, 10.0, 100.0),
        "N-UNSEEN-COL": (0.0, 10.0, 100.0),
        "N-UNSEEN-BOTH": (0.0, 10.0, 100.0),
    })

    top_all = uncertainty.least_confident(
        n=10,
        new_skus_df=new_df,
        history_df=hist,
        weekly_sales_df=sales,
        predictions_df=preds,
    ).set_index("sku_id")

    for sid, expected_phrase in [
        ("N-UNSEEN-MAT", "The material Tencel Lyocell has never been sold before"),
        ("N-UNSEEN-COL", "The colour Teal has never been sold before"),
        ("N-UNSEEN-BOTH", "The colour Teal and material Tencel Lyocell have never been sold before"),
    ]:
        row = top_all.loc[sid]
        reasons = {row["reason_1"], row["reason_2"]}
        assert expected_phrase in reasons
        assert row["reason_1"] != row["reason_2"]
        # Other reason must come from the largest remaining component (range_width here: 0 to 800 units)
        assert "The forecast range is wide: 0 to 800 units" in reasons


def test_score_one_matches_batch_ranking_and_least_confident_10():
    ddir = resolve_pack_or_skip()
    import data as data_mod
    import model as model_mod
    import predict as predict_mod
    raw_h = pd.read_csv(ddir / "sku_attributes_history.csv", dtype={"sku_id": str})
    raw_h["sku_id"] = raw_h["sku_id"].astype(str).str.strip()
    sales = pd.read_csv(ddir / "weekly_sales_history.csv", dtype={"sku_id": str})
    new_skus = predict_mod.load_new_skus_table(ddir / "new_skus.csv")
    sub = pd.read_csv(ROOT.parent / "submission" / "R4_predictions.csv", dtype={"sku_id": str})

    curves, elig_attrs = data_mod.build_training_table(
        attrs_path=ddir / "sku_attributes_history.csv",
        sales_path=ddir / "weekly_sales_history.csv",
        calendar_path=ddir / "holiday_calendar.csv",
        verbose=False,
    )
    pool = model_mod.build_analogue_pool(elig_attrs, curves, full_history_attrs=raw_h)
    bundle = {"pool": pool, "encoder": pool["encoder"], "settings": {"k": 5}}

    batch_df, _ = uncertainty.unsure_score(new_skus, raw_h, sales, predictions_df=sub)
    sub_tots = sub.groupby("sku_id")[["p10", "p50", "p90"]].sum()

    raw_col_names = ("price_inr", "price_band", "brand_tier", "sub_category", "marketing_spend_flag", "launch_month", "sku_id")
    scored_rows = []
    for _, r in new_skus.iterrows():
        sid = str(r["sku_id"]).strip()
        t = sub_tots.loc[sid]
        prediction = {
            "weeks": [],
            "total": {"p10": float(t["p10"]), "p50": float(t["p50"]), "p90": float(t["p90"])},
            "is_low_conf": False,
            "has_unseen": False,
            "mean_dist": 0.0,
        }
        res = uncertainty.score_one(r.to_dict(), prediction, bundle)
        assert type(res["score"]) is float and 0.0 <= res["score"] <= 100.0
        assert res["level"] in {"High", "Medium", "Low"}
        assert isinstance(res["reasons"], list) and len(res["reasons"]) == 2
        assert all(isinstance(msg, str) and msg.strip() for msg in res["reasons"])
        assert res["reasons"][0] != res["reasons"][1]
        for col_name in raw_col_names:
            assert all(col_name not in msg for msg in res["reasons"])
        scored_rows.append({"sku_id": sid, **res})

    ranked = pd.DataFrame(scored_rows).sort_values(["score", "sku_id"], ascending=[False, True]).reset_index(drop=True)
    assert list(ranked["sku_id"]) == list(batch_df["sku_id"])
    assert list(ranked["rank"]) == list(range(1, len(new_skus) + 1))

    lc = pd.read_csv(ROOT / "least_confident_10.csv", dtype={"sku_id": str})
    assert list(ranked.head(10)["sku_id"]) == list(lc["sku_id"])


def test_uncertainty_weights_sum_to_one_and_non_negative():
    weights = config.UNCERTAINTY_WEIGHTS
    assert set(weights) == {"distance", "disagreement", "range_width", "unseen"}
    assert all(float(v) >= 0.0 for v in weights.values())
    assert abs(sum(float(v) for v in weights.values()) - 1.0) <= 1e-9


def test_larger_nearest_distance_scores_strictly_higher():
    hist, sales = _make_history_and_sales(identical_sales=True)
    near_sku = _make_new_sku("N-NEAR", colour="Black", material="Cotton")
    near_sku["launch_month"] = 1
    near_sku["price_inr"] = 1000  # exact match to H-00 -> nearest_dist = 0
    far_sku = _make_new_sku("N-FAR", colour="Black", material="Cotton")
    far_sku["launch_month"] = 1
    far_sku["price_inr"] = 1400  # further from H-00..H-05 -> larger nearest_dist

    new_df = pd.DataFrame([near_sku, far_sku])
    preds = _make_predictions({
        "N-NEAR": (10.0, 20.0, 30.0),
        "N-FAR": (10.0, 20.0, 30.0),
    })

    out, _ = uncertainty.unsure_score(new_df, hist, sales, predictions_df=preds)
    out = out.set_index("sku_id")
    assert out.loc["N-FAR", "nearest_dist"] > out.loc["N-NEAR", "nearest_dist"]
    assert out.loc["N-FAR", "distance"] > out.loc["N-NEAR", "distance"]
    assert out.loc["N-FAR", "disagreement"] == out.loc["N-NEAR", "disagreement"]
    assert out.loc["N-FAR", "range_width"] == out.loc["N-NEAR", "range_width"]
    assert out.loc["N-FAR", "unseen"] == out.loc["N-NEAR", "unseen"]
    assert out.loc["N-FAR", "unsure_score"] > out.loc["N-NEAR", "unsure_score"]


def test_validate_uncertainty_synthetic_rho_and_lift():
    import validate_uncertainty as vu

    # 10 synthetic SKUs where error increases monotonically from 0.1 to 1.0 (mean = 0.55).
    # Top decile (decile_n = 1) for a perfectly monotone signal picks S-09 (error = 1.0) -> lift = 1.0 / 0.55.
    df = pd.DataFrame([
        {
            "sku_id": f"S-{i:02d}",
            "distance": float(i) / 9.0,
            "disagreement": 0.5 * (float(i) / 9.0),
            "range_width": 1.0 - float(i) / 9.0,  # negatively correlated (rho = -1.0)
            "unseen": 0.0,  # constant -> rho = 0.0
            "realised_error": 0.1 * (i + 1),
        }
        for i in range(10)
    ])
    weights = {"distance": 0.5, "disagreement": 0.5, "range_width": 0.0, "unseen": 0.0}
    res = vu.evaluate_signal_ranking(df, weights)

    assert np.isclose(res["distance"]["rho"], 1.0, atol=1e-6)
    assert np.isclose(res["disagreement"]["rho"], 1.0, atol=1e-6)
    assert np.isclose(res["range_width"]["rho"], -1.0, atol=1e-6)
    assert np.isclose(res["unseen"]["rho"], 0.0, atol=1e-6)
    assert res["unseen"]["constant_signal"] is True
    assert np.isclose(res["composite"]["rho"], 1.0, atol=1e-6)
    assert np.isclose(res["composite"]["top_decile_lift"], 1.0 / 0.55, atol=1e-6)

    derived = vu.derive_weights_from_mean_rho({"distance": 0.2, "disagreement": 0.4, "range_width": -0.1, "unseen": 0.0})
    assert derived == {"distance": 0.33, "disagreement": 0.67, "range_width": 0.0, "unseen": 0.0}
    assert abs(sum(derived.values()) - 1.0) <= 1e-9

    floored = vu.derive_weights_from_mean_rho(
        {"distance": 0.0627, "disagreement": 0.1191, "range_width": 0.0965, "unseen": 0.0},
        unseen_floor=0.10,
    )
    assert floored == {"distance": 0.20, "disagreement": 0.39, "range_width": 0.31, "unseen": 0.10}
    assert abs(sum(floored.values()) - 1.0) <= 1e-9
