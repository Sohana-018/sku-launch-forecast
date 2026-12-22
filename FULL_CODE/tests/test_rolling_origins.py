"""Tests for rolling-origin cohort holdouts and paired SKU bootstrap."""

from __future__ import annotations

import pandas as pd

import bootstrap
import config
import data as data_mod
import run as run_mod
from tests.pack_guard import resolve_pack_or_skip


def test_config_train_cutoffs() -> None:
    assert config.TRAIN_CUTOFFS == (
        "2025-07-07",
        "2025-10-06",
        "2026-01-05",
        "2026-04-06",
    )
    assert config.TRAIN_CUTOFF == config.TRAIN_CUTOFFS[0]


def test_paired_bootstrap_skus_paired_and_deterministic() -> None:
    skus = ["S1", "S2", "S3", "S4", "S5", "S6"]
    a = pd.Series([0.70, 0.72, 0.65, 0.75, 0.68, 0.71], index=skus)
    # Shuffle index order on b to prove paired alignment works on sku_id.
    b = pd.Series([0.55, 0.50, 0.60, 0.58, 0.62, 0.52], index=list(reversed(skus)))
    b_aligned = pd.Series([0.52, 0.62, 0.58, 0.60, 0.50, 0.55], index=skus)

    res1 = bootstrap.paired_bootstrap_skus(a, b, n_boot=500, seed=0, higher_is_better=True)
    res2 = bootstrap.paired_bootstrap_skus(a, b_aligned, n_boot=500, seed=0, higher_is_better=True)
    assert res1 == res2
    assert res1["n_skus"] == len(skus)
    assert res1["ci_low"] <= res1["mean_diff"] <= res1["ci_high"]
    assert res1["point_diff"] > 0.0
    assert res1["share_a_beats_b"] == 1.0

    res_lower = bootstrap.paired_bootstrap_skus(
        b_aligned, a, n_boot=500, seed=0, higher_is_better=False
    )
    assert res_lower["point_diff"] < 0.0
    assert res_lower["share_a_beats_b"] == 1.0


def test_rolling_origins_disjoint_cohorts_and_non_decreasing_train(tmp_path) -> None:
    data_dir = resolve_pack_or_skip()
    paths = run_mod.resolve_data_paths(data_dir)
    raw_history_attrs = run_mod.load_raw_history_attrs(paths["sku_attributes_history"])
    eligible_curves, eligible_attrs = data_mod.build_training_table(
        attrs_path=paths["sku_attributes_history"],
        sales_path=paths["weekly_sales_history"],
        calendar_path=paths["holiday_calendar"],
        verbose=False,
    )

    reports = run_mod.run_rolling_origins(
        paths,
        raw_history_attrs,
        eligible_attrs,
        eligible_curves,
        cutoffs=config.TRAIN_CUTOFFS,
        output_dir=tmp_path,
    )

    assert list(reports.keys()) == list(config.TRAIN_CUTOFFS)
    assert len(reports) == 4

    for cutoff, report in reports.items():
        assert report["train_cutoff"] == cutoff

    n_trains = [reports[c]["n_train_skus"] for c in config.TRAIN_CUTOFFS]
    assert all(n_trains[i] <= n_trains[i + 1] for i in range(len(n_trains) - 1)), (
        f"Expected non-decreasing n_train_skus, got {n_trains}"
    )

    csv_path = tmp_path / "dev_holdout_by_origin.csv"
    json_path = tmp_path / "dev_holdout_by_origin.json"
    assert csv_path.is_file()
    assert json_path.is_file()

    by_origin = pd.read_csv(csv_path)
    assert by_origin["sku_id"].nunique() == len(by_origin), (
        "Test cohorts must not overlap across origins"
    )

    # Every test SKU's launch_date must be >= its origin's train_cutoff (disjoint from < cutoff train window).
    launches = pd.to_datetime(by_origin["launch_date"])
    cutoffs_ts = pd.to_datetime(by_origin["train_cutoff"])
    assert bool((launches >= cutoffs_ts).all())

    assert callable(run_mod.save_dev_holdout_report)
    import json

    saved_json = json.loads(json_path.read_text(encoding="utf-8"))
    o1_base = saved_json[config.TRAIN_CUTOFFS[0]]["baseline_holdout"]
    assert abs(o1_base["primary_score"] - 0.6257) < 1e-4
