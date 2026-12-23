"""Focused integration tests for the RT-04 end-to-end orchestration pipeline in run.py."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import calibrate  # noqa: E402
import compare_models  # noqa: E402
import config  # noqa: E402
import data as data_mod  # noqa: E402
import model as model_mod  # noqa: E402
import predict as predict_mod  # noqa: E402
import run as run_mod  # noqa: E402


def _write_synthetic_competition_dataset(
    target_dir: Path,
    n_eligible: int = 48,
    n_prehistory: int = 12,
    n_new_skus: int = 12,
    include_dev_truth: bool = False,
    dev_truth_units: int = 123,
) -> Path:
    """Create a realistic synthetic competition dataset directory with raw cluster sales."""
    target_dir.mkdir(parents=True, exist_ok=True)

    categories = ["apparel", "footwear", "home_textiles", "kitchenware"]
    sub_categories = [
        "bedsheets", "cookware", "curtains", "dinnerware",
        "ethnic_footwear", "jeans", "kurtas", "rainwear",
        "sarees", "sneakers", "t_shirts", "winterwear",
    ]
    price_bands = ["value", "mid", "premium"]
    brand_tiers = ["private_label", "national_brand", "premium_brand"]
    colours = [
        "Black", "White", "Navy Blue", "Off White", "Multicolour",
        "Light Wash Blue", "Pastel Pink", "Charcoal Grey", "Mustard Yellow", "Grey",
        "Red", "Blue", "Green", "Yellow", "Pink",
        "Maroon", "Olive", "Beige", "Brown", "Purple",
        "Peach", "Coral", "Mint", "Gold", "Silver",
        "Steel Silver", "Cream", "Orange", "Rust", "Khaki",
        "Wine", "Lavender", "Turquoise", "Magenta",
    ]
    # Place Material_49 exclusively on pre-2023-07-03 SKUs so only full-history preserves 110 dims
    eligible_materials = [""] + [f"Material_{i:02d}" for i in range(1, 49)]
    exclusive_prehistory_material = "Material_49"

    history_rows = []
    eligible_launch_dates = pd.date_range("2024-01-01", periods=6, freq="28D")
    pre_launch_date = pd.Timestamp("2022-09-05")

    for i in range(n_eligible):
        hist_colour = "baby pink" if i == 6 else ("BLACK" if i == 0 else colours[i % len(colours)])
        history_rows.append({
            "sku_id": f"HIST-{i + 1:04d}",
            "sku_name": f"Eligible Product {i + 1} - {colours[i % len(colours)]}",
            "category": categories[i % len(categories)],
            "sub_category": sub_categories[i % len(sub_categories)],
            "colour": hist_colour,
            "material": eligible_materials[i % len(eligible_materials)],
            "price_inr": 600 + 30 * (i % 25),
            "price_band": price_bands[i % len(price_bands)],
            "brand_tier": brand_tiers[i % len(brand_tiers)],
            "launch_date": eligible_launch_dates[i % len(eligible_launch_dates)].strftime("%Y-%m-%d"),
            "launch_month": (i % 12) + 1,
            "marketing_spend_flag": i % 2,
            "discontinued_date": "",
        })

    for j in range(n_prehistory):
        idx = n_eligible + j
        history_rows.append({
            "sku_id": f"PRE-{j + 1:04d}",
            "sku_name": f"Prehistory Product {j + 1} - {colours[idx % len(colours)]}",
            "category": categories[idx % len(categories)],
            "sub_category": sub_categories[idx % len(sub_categories)],
            "colour": colours[idx % len(colours)],
            "material": exclusive_prehistory_material if j == 0 else eligible_materials[idx % len(eligible_materials)],
            "price_inr": 750 + 20 * (j % 10),
            "price_band": price_bands[idx % len(price_bands)],
            "brand_tier": brand_tiers[idx % len(brand_tiers)],
            "launch_date": pre_launch_date.strftime("%Y-%m-%d"),
            "launch_month": 9,
            "marketing_spend_flag": j % 2,
            "discontinued_date": "2024-01-01",
        })

    history_df = pd.DataFrame(history_rows)
    history_df.to_csv(target_dir / "sku_attributes_history.csv", index=False)

    # Weekly sales aggregated across 6 clusters; pre-2023 SKUs start only at 2023-07-03 (> week 1)
    clusters = ["CL-476M", "CL-FQ80", "CL-NYYM", "CL-R0N6", "CL-RZH4", "CL-SJTJ"]
    sales_rows = []
    all_week_starts: set[pd.Timestamp] = set()

    for idx, row in enumerate(history_rows[:n_eligible]):
        launch_ts = pd.Timestamp(row["launch_date"])
        sku_base = 36.0 + 10.0 * (idx % 5) + 4.0 * row["marketing_spend_flag"]
        for wk in range(1, config.HORIZON + 1):
            ws = launch_ts + pd.Timedelta(days=7 * (wk - 1))
            all_week_starts.add(ws)
            national = int(round(sku_base + 2.5 * wk))
            per_cluster = national // len(clusters)
            remainder = national % len(clusters)
            for c_idx, cid in enumerate(clusters):
                sales_rows.append({
                    "sku_id": row["sku_id"],
                    "week_start": ws.strftime("%Y-%m-%d"),
                    "cluster_id": cid,
                    "units_sold": per_cluster + (1 if c_idx < remainder else 0),
                })

    first_visible_week = pd.Timestamp("2023-07-03")
    for row in history_rows[n_eligible:]:
        for wk_offset in range(4):
            ws = first_visible_week + pd.Timedelta(days=7 * wk_offset)
            all_week_starts.add(ws)
            for cid in clusters:
                sales_rows.append({
                    "sku_id": row["sku_id"],
                    "week_start": ws.strftime("%Y-%m-%d"),
                    "cluster_id": cid,
                    "units_sold": 10,
                })

    pd.DataFrame(sales_rows).to_csv(target_dir / "weekly_sales_history.csv", index=False)

    # Calendar covering history weeks + future evaluation horizon
    extra_weeks = pd.date_range("2026-06-29", periods=16, freq="7D")
    for ws in extra_weeks:
        all_week_starts.add(ws)
    sorted_ws = sorted(all_week_starts)
    cal_rows = [
        {
            "week_start": ws.strftime("%Y-%m-%d"),
            "week_end": (ws + pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
            "holidays_in_week": "",
            "holiday_scopes": "",
            "has_national_holiday": 0,
            "navratri_durga_puja_flag": 0,
            "diwali_week_flag": 0,
            "festive_sale_flag": 0,
            "eoss_sale_flag": 0,
            "wedding_season_flag": 0,
            "imd_season": "monsoon",
        }
        for ws in sorted_ws
    ]
    pd.DataFrame(cal_rows).to_csv(target_dir / "holiday_calendar.csv", index=False)

    new_rows = []
    for k in range(n_new_skus):
        col = "Lilac" if k == 0 else ("Off-White" if k == 1 else ("Gray" if k == 2 else colours[k % len(colours)]))
        mat = "Velvet" if k == 0 else (eligible_materials[1 + (k % (len(eligible_materials) - 1))])
        new_rows.append({
            "sku_id": f"NEW-{k + 1:04d}",
            "sku_name": f"New Launch {k + 1} - {col}",
            "category": categories[k % len(categories)],
            "sub_category": sub_categories[k % len(sub_categories)],
            "colour": col,
            "material": mat,
            "price_inr": 650 + 25 * (k % 15),
            "price_band": price_bands[k % len(price_bands)],
            "brand_tier": brand_tiers[k % len(brand_tiers)],
            "launch_date": "2026-07-06",
            "launch_month": 7 + (k % 3),
            "marketing_spend_flag": k % 2,
        })
    pd.DataFrame(new_rows).to_csv(target_dir / "new_skus.csv", index=False)

    if include_dev_truth:
        truth_rows = []
        for row in history_rows[:n_eligible]:
            launch_ts = pd.Timestamp(row["launch_date"])
            for wk in range(1, config.HORIZON + 1):
                ws = launch_ts + pd.Timedelta(days=7 * (wk - 1))
                for cid in clusters:
                    truth_rows.append({
                        "sku_id": row["sku_id"],
                        "week_number": wk,
                        "week_start": ws.strftime("%Y-%m-%d"),
                        "cluster_id": cid,
                        "actual_units": dev_truth_units,
                    })
        pd.DataFrame(truth_rows).to_csv(target_dir / "dev_truth.csv", index=False)

    return target_dir


def test_resolve_data_dir_priority_and_missing_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    fake_root = tmp_path / "repo"
    data_dir = fake_root / "data"
    pack_data_dir = fake_root / "pack" / "data"
    env_dir = tmp_path / "env_data"

    # Partial data/ without full pack does not shadow complete pack/data/
    data_dir.mkdir(parents=True)
    (data_dir / "sample_sales.csv").write_text("x\n1\n", encoding="utf-8")
    _write_synthetic_competition_dataset(pack_data_dir, n_eligible=16, n_prehistory=2, n_new_skus=4)

    monkeypatch.setattr(run_mod, "ROOT", fake_root)
    monkeypatch.setattr(data_mod, "ROOT", fake_root)  # run.resolve_data_dir delegates to data
    monkeypatch.delenv("R4_DATA", raising=False)
    assert run_mod.resolve_data_dir() == pack_data_dir

    # R4_DATA takes priority over data/ and pack/data/
    _write_synthetic_competition_dataset(env_dir, n_eligible=16, n_prehistory=2, n_new_skus=4)
    monkeypatch.setenv("R4_DATA", str(env_dir))
    assert run_mod.resolve_data_dir() == env_dir

    # Explicit data_dir overrides R4_DATA and checks missing files
    explicit_dir = tmp_path / "explicit"
    _write_synthetic_competition_dataset(explicit_dir, n_eligible=16, n_prehistory=2, n_new_skus=4)
    assert run_mod.resolve_data_dir(explicit_dir) == explicit_dir

    (explicit_dir / "new_skus.csv").unlink()
    with pytest.raises(FileNotFoundError, match="new_skus.csv"):
        run_mod.resolve_data_dir(explicit_dir)

    with pytest.raises(FileNotFoundError, match="does not exist"):
        run_mod.resolve_data_dir(tmp_path / "nonexistent_dir")

    monkeypatch.delenv("R4_DATA", raising=False)
    for name in run_mod.REQUIRED_DATA_FILES:
        (pack_data_dir / name).unlink()
    with pytest.raises(FileNotFoundError, match="Searched"):
        run_mod.resolve_data_dir()


def test_run_pipeline_uses_full_history_encoder_and_eligible_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(run_mod.validate_sub_mod, "EVALUATE_SCRIPT", tmp_path / "absent_pack" / "evaluate.py")
    dataset_dir = _write_synthetic_competition_dataset(
        tmp_path / "comp_data",
        n_eligible=49,
        n_prehistory=11,
        n_new_skus=10,
    )
    model_out = tmp_path / "artifacts" / "model_bundle.joblib"
    cal_out = tmp_path / "artifacts" / "calibration.json"
    sub_out = tmp_path / "submission" / "R4_predictions.csv"

    summary = run_mod.run_pipeline(
        data_dir=dataset_dir,
        model_path=model_out,
        calibration_path=cal_out,
        submission_path=sub_out,
        n_splits=config.CV_FOLDS,
        expected_skus=10,
        verify_inputs=False,
    )

    assert summary["mode"] == "final"
    assert summary["counts"]["full_history_skus"] == 60
    assert summary["counts"]["eligible_history_skus"] == 49
    assert summary["counts"]["encoder_feature_dim"] == 110
    assert summary["counts"]["oof_rows"] == 49 * config.HORIZON
    assert summary["counts"]["new_skus"] == 10
    assert summary["counts"]["submission_rows"] == 10 * config.HORIZON
    assert summary["validation"]["official_check"] == "skipped_missing_pack_evaluate"
    assert summary["uncertainty"]["is_partial"] is False
    assert summary["uncertainty"]["n_scored_skus"] == 10
    assert summary["uncertainty"]["n_unseen"] >= 1

    # Reload model artifact directly via predict.py without manual modification
    reloaded_bundle = predict_mod.load_model_bundle(model_out)
    assert "Material_49" in reloaded_bundle["encoder"]["material"]
    assert all(not sid.startswith("PRE-") for sid in reloaded_bundle["pool"]["sku_ids"])
    assert len(reloaded_bundle["pool"]["sku_ids"]) == 49

    # Reload calibration report JSON directly via predict.py and verify full schema + metadata
    reloaded_q = predict_mod.load_calibration_offset(cal_out)
    cal_payload = json.loads(cal_out.read_text(encoding="utf-8"))
    assert cal_payload["method"] == "cqr_normalized_median"
    assert reloaded_q == pytest.approx(cal_payload["q"], abs=1e-12)
    for key in (
        "run_id",
        "settings",
        "offset",
        "q",
        "diagnostics",
        "before",
        "after",
        "fit_provenance",
        "cross_fitted_oof_after",
    ):
        assert key in cal_payload

    expected_settings = {
        "mode": "final",
        "k": config.K_NEIGHBOURS,
        "percentile": float(config.CONF_PERCENTILE),
        "use_confidence_fallback": False,
        "target_coverage": float(config.TARGET_COVERAGE),
        "cv_strategy": config.CV_STRATEGY,
        "use_holidays": config.USE_HOLIDAY_FEATURES,
    }
    assert isinstance(summary["run_id"], str) and len(summary["run_id"]) > 0
    assert reloaded_bundle["run_id"] == cal_payload["run_id"] == summary["run_id"]
    assert reloaded_bundle["settings"] == cal_payload["settings"] == summary["settings"] == expected_settings

    sub_df = pd.read_csv(sub_out, dtype={"sku_id": str})
    validated = compare_models.validate_submission(sub_df)
    assert len(validated) == 10 * config.HORIZON


def test_run_cli_150_skus_and_official_evaluate_hook(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    dataset_dir = _write_synthetic_competition_dataset(
        tmp_path / "data_150",
        n_eligible=48,
        n_prehistory=12,
        n_new_skus=150,
    )
    model_out = tmp_path / "artifacts" / "model_bundle.joblib"
    cal_out = tmp_path / "artifacts" / "calibration.json"
    sub_out = tmp_path / "submission" / "R4_predictions.csv"

    marker_file = tmp_path / "eval_checked.txt"
    mock_eval = tmp_path / "evaluate.py"
    mock_eval.write_text(
        f"""import sys
from pathlib import Path
Path({str(marker_file)!r}).write_text(" ".join(sys.argv[1:]), encoding="utf-8")
sys.exit(0)
""",
        encoding="utf-8",
    )

    rc = run_mod.main([
        "--data-dir", str(dataset_dir),
        "--model-out", str(model_out),
        "--calibration-out", str(cal_out),
        "--output", str(sub_out),
        "--evaluate-script", str(mock_eval),
        "--require-official-check",
        "--no-verify-inputs",
    ])
    assert rc == 0
    captured = capsys.readouterr().out
    cal_payload = json.loads(cal_out.read_text(encoding="utf-8"))
    assert f"in_sample_cov={cal_payload['after']['coverage']:.3f}" in captured
    assert "after_cov" not in captured
    assert "Official check : PASSED" in captured
    assert marker_file.exists()
    eval_args = marker_file.read_text(encoding="utf-8")
    assert "--check-only" in eval_args
    assert str(sub_out) in eval_args

    written = pd.read_csv(sub_out, dtype={"sku_id": str})
    assert list(written.columns) == ["sku_id", "week_number", "p10", "p50", "p90"]
    assert len(written) == 1200
    assert written["sku_id"].nunique() == 150
    assert len(compare_models.validate_submission(written)) == 1200

    # Official evaluator failure causes clean non-zero CLI exit with clear FAILED message
    failing_eval = tmp_path / "failing_evaluate.py"
    failing_eval.write_text("import sys\nprint('bad submission', file=sys.stderr)\nsys.exit(2)\n", encoding="utf-8")
    fail_rc = run_mod.main([
        "--data-dir", str(dataset_dir),
        "--model-out", str(model_out),
        "--calibration-out", str(cal_out),
        "--output", str(sub_out),
        "--evaluate-script", str(failing_eval),
        "--require-official-check",
        "--no-verify-inputs",
    ])
    assert fail_rc == 1
    fail_err = capsys.readouterr().err
    assert "Official check FAILED (exit code 2)" in fail_err
    assert "bad submission" in fail_err


def test_no_dev_truth_leakage_and_oof_calibration_equivalence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(run_mod.validate_sub_mod, "EVALUATE_SCRIPT", tmp_path / "absent_pack" / "evaluate.py")
    clean_dir = _write_synthetic_competition_dataset(
        tmp_path / "clean_data",
        n_eligible=40,
        n_prehistory=10,
        n_new_skus=8,
        include_dev_truth=False,
    )
    corrupted_truth_dir = _write_synthetic_competition_dataset(
        tmp_path / "truth_present_data",
        n_eligible=40,
        n_prehistory=10,
        n_new_skus=8,
        include_dev_truth=True,
        dev_truth_units=999999,
    )

    clean_summary = run_mod.run_pipeline(
        data_dir=clean_dir,
        model_path=tmp_path / "a1" / "model.joblib",
        calibration_path=tmp_path / "a1" / "cal.json",
        submission_path=tmp_path / "s1" / "R4_predictions.csv",
        n_splits=5,
        expected_skus=8,
        verify_inputs=False,
    )
    truth_summary = run_mod.run_pipeline(
        data_dir=corrupted_truth_dir,
        model_path=tmp_path / "a2" / "model.joblib",
        calibration_path=tmp_path / "a2" / "cal.json",
        submission_path=tmp_path / "s2" / "R4_predictions.csv",
        n_splits=5,
        expected_skus=8,
        verify_inputs=False,
    )

    assert truth_summary["calibration_report"]["q"] == pytest.approx(
        clean_summary["calibration_report"]["q"], abs=1e-12
    )
    sub_clean = pd.read_csv(tmp_path / "s1" / "R4_predictions.csv", dtype={"sku_id": str})
    sub_truth = pd.read_csv(tmp_path / "s2" / "R4_predictions.csv", dtype={"sku_id": str})
    pd.testing.assert_frame_equal(sub_clean, sub_truth)

    # Confirm saved calibration q equals OOF conformal q directly on eligible training SKUs
    curves, attrs = data_mod.build_training_table(
        attrs_path=clean_dir / "sku_attributes_history.csv",
        sales_path=clean_dir / "weekly_sales_history.csv",
        calendar_path=clean_dir / "holiday_calendar.csv",
        verbose=False,
    )
    direct_oof = model_mod.oof_predictions(attrs, curves, n_splits=5, mode="final")
    direct_q = calibrate.fit_offset(direct_oof)
    assert clean_summary["calibration_report"]["q"] == pytest.approx(direct_q, abs=1e-12)


def test_run_errors_on_missing_inputs_and_baseline_mode(tmp_path: Path):
    dataset_dir = _write_synthetic_competition_dataset(
        tmp_path / "bad_data",
        n_eligible=16,
        n_prehistory=4,
        n_new_skus=4,
    )

    with pytest.raises(ValueError, match="final"):
        run_mod.run_pipeline(data_dir=dataset_dir, mode="baseline", expected_skus=4)

    with pytest.raises(FileNotFoundError, match="Official evaluator"):
        run_mod.run_pipeline(
            data_dir=dataset_dir,
            model_path=tmp_path / "m.joblib",
            calibration_path=tmp_path / "c.json",
            submission_path=tmp_path / "sub.csv",
            n_splits=4,
            expected_skus=4,
            evaluate_script=tmp_path / "missing_evaluate.py",
            require_official_check=True,
            verify_inputs=False,
        )

    # Missing file returns exit code 1 cleanly without fabricating data
    (dataset_dir / "weekly_sales_history.csv").unlink()
    rc = run_mod.main([
        "--data-dir", str(dataset_dir),
        "--model-out", str(tmp_path / "m2.joblib"),
        "--calibration-out", str(tmp_path / "c2.json"),
        "--output", str(tmp_path / "sub2.csv"),
        "--expected-skus", "4",
    ])
    assert rc == 1


def test_explicit_final_mode_in_run_ignores_conflicting_global_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(run_mod.validate_sub_mod, "EVALUATE_SCRIPT", tmp_path / "absent_pack" / "evaluate.py")
    dataset_dir = _write_synthetic_competition_dataset(
        tmp_path / "mode_data",
        n_eligible=48,
        n_prehistory=8,
        n_new_skus=6,
    )
    ref_summary = run_mod.run_pipeline(
        data_dir=dataset_dir,
        model_path=tmp_path / "ref" / "model.joblib",
        calibration_path=tmp_path / "ref" / "cal.json",
        submission_path=tmp_path / "ref" / "sub.csv",
        mode="final",
        expected_skus=6,
        verify_inputs=False,
    )
    ref_sub = pd.read_csv(tmp_path / "ref" / "sub.csv", dtype={"sku_id": str})

    # Simulate conflicting global MODE="baseline" across config/model/predict/run
    monkeypatch.setattr(config, "MODE", "baseline")
    monkeypatch.setattr(model_mod, "MODE", "baseline")
    monkeypatch.setattr(predict_mod, "MODE", "baseline")
    monkeypatch.setattr(run_mod, "MODE", "baseline")

    summary = run_mod.run_pipeline(
        data_dir=dataset_dir,
        model_path=tmp_path / "override" / "model.joblib",
        calibration_path=tmp_path / "override" / "cal.json",
        submission_path=tmp_path / "override" / "sub.csv",
        mode="final",
        expected_skus=6,
        verify_inputs=False,
    )
    assert summary["mode"] == "final"
    assert summary["calibration_report"]["q"] == pytest.approx(
        ref_summary["calibration_report"]["q"], abs=1e-12
    )
    override_sub = pd.read_csv(tmp_path / "override" / "sub.csv", dtype={"sku_id": str})
    pd.testing.assert_frame_equal(override_sub, ref_sub)

    loaded_bundle = predict_mod.load_model_bundle(
        tmp_path / "override" / "model.joblib", mode="final"
    )
    with pytest.raises(ValueError, match="final"):
        run_mod.save_model_bundle(loaded_bundle, tmp_path / "bad_save.joblib", mode="baseline")

    cli_sub = tmp_path / "cli" / "sub.csv"
    rc_explicit = run_mod.main([
        "--data-dir", str(dataset_dir),
        "--model-out", str(tmp_path / "cli" / "model.joblib"),
        "--calibration-out", str(tmp_path / "cli" / "cal.json"),
        "--output", str(cli_sub),
        "--expected-skus", "6",
        "--mode", "final",
        "--no-verify-inputs",
    ])
    assert rc_explicit == 0
    pd.testing.assert_frame_equal(pd.read_csv(cli_sub, dtype={"sku_id": str}), ref_sub)

    rc_default = run_mod.main([
        "--data-dir", str(dataset_dir),
        "--model-out", str(tmp_path / "fail" / "model.joblib"),
        "--calibration-out", str(tmp_path / "fail" / "cal.json"),
        "--output", str(tmp_path / "fail" / "sub.csv"),
        "--expected-skus", "6",
    ])
    assert rc_default == 1


def test_cli_console_reports_in_sample_cov_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    stub_summary = {
        "run_id": "stub-run-001",
        "data_dir": str(tmp_path),
        "artifacts": {
            "model_bundle": str(tmp_path / "model_bundle.joblib"),
            "calibration": str(tmp_path / "calibration.json"),
            "buy_ratios": str(tmp_path / "buy_ratios.joblib"),
            "submission": str(tmp_path / "R4_predictions.csv"),
        },
        "buy_ratios": {
            "n_skus": 1050,
            "n_denominator_guarded": 0,
            "critical_level": "5/7",
            "k": 750,
            "global_quantile": 1.2382,
            "n_low_conf": 0,
            "low_conf_quantile": None,
        },
        "dev_holdout": None,
        "counts": {
            "full_history_skus": 1200,
            "eligible_history_skus": 1050,
            "new_skus": 150,
            "encoder_feature_dim": 110,
        },
        "calibration_report": {
            "method": "cqr_normalized_median",
            "q": 0.125,
            "before": {"coverage": 0.720},
            "after": {"coverage": 0.801, "wape": 0.3500},
        },
        "validation": {
            "rows": 1200,
            "skus": 150,
            "official_check": "skipped_missing_pack_evaluate",
            "evaluate_script": str(tmp_path / "evaluate.py"),
        },
        "uncertainty": None,
    }
    monkeypatch.setattr(run_mod, "run_pipeline", lambda **_: stub_summary)

    rc = run_mod.main(["--skip-uncertainty", "--skip-dev-holdout"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "before_cov=0.720" in out
    assert "in_sample_cov=0.801" in out
    assert "after_cov" not in out


def test_run_pipeline_generates_unique_run_id_and_rejects_cross_run_pairing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(run_mod.validate_sub_mod, "EVALUATE_SCRIPT", tmp_path / "absent_pack" / "evaluate.py")
    dataset_dir = _write_synthetic_competition_dataset(
        tmp_path / "pair_data",
        n_eligible=40,
        n_prehistory=8,
        n_new_skus=6,
    )

    r1_model = tmp_path / "r1" / "model_bundle.joblib"
    r1_cal = tmp_path / "r1" / "calibration.json"
    r1_sub = tmp_path / "r1" / "R4_predictions.csv"
    s1 = run_mod.run_pipeline(
        data_dir=dataset_dir,
        model_path=r1_model,
        calibration_path=r1_cal,
        submission_path=r1_sub,
        n_splits=5,
        k=3,
        percentile=70.0,
        target_coverage=0.80,
        expected_skus=6,
        verify_inputs=False,
    )

    r2_model = tmp_path / "r2" / "model_bundle.joblib"
    r2_cal = tmp_path / "r2" / "calibration.json"
    r2_sub = tmp_path / "r2" / "R4_predictions.csv"
    s2 = run_mod.run_pipeline(
        data_dir=dataset_dir,
        model_path=r2_model,
        calibration_path=r2_cal,
        submission_path=r2_sub,
        n_splits=5,
        k=3,
        percentile=70.0,
        target_coverage=0.80,
        expected_skus=6,
        verify_inputs=False,
    )

    assert s1["run_id"] != s2["run_id"]

    # Matched pair from run 1 works cleanly when matching k=3 is supplied
    matched_df, _ = predict_mod.predict_from_artifacts(
        new_skus_path=dataset_dir / "new_skus.csv",
        model_path=r1_model,
        calibration_path=r1_cal,
        output_path=tmp_path / "matched_sub.csv",
        k=3,
        expected_skus=6,
    )
    pd.testing.assert_frame_equal(
        matched_df,
        pd.read_csv(r1_sub, dtype={"sku_id": str}),
    )

    # Cross-pairing run 1 model with run 2 calibration fails clearly
    with pytest.raises(ValueError, match="run_id mismatch"):
        predict_mod.predict_from_artifacts(
            new_skus_path=dataset_dir / "new_skus.csv",
            model_path=r1_model,
            calibration_path=r2_cal,
            output_path=tmp_path / "cross1.csv",
            k=3,
            expected_skus=6,
        )
    with pytest.raises(ValueError, match="run_id mismatch"):
        predict_mod.predict_from_artifacts(
            new_skus_path=dataset_dir / "new_skus.csv",
            model_path=r2_model,
            calibration_path=r1_cal,
            output_path=tmp_path / "cross2.csv",
            k=3,
            expected_skus=6,
        )

    # Tampered setting with same run_id fails clearly
    cal1_payload = json.loads(r1_cal.read_text(encoding="utf-8"))
    cal1_payload["settings"]["percentile"] = 75.0
    tampered_cal = tmp_path / "tampered_cal.json"
    tampered_cal.write_text(json.dumps(cal1_payload, allow_nan=False), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible settings.*percentile"):
        predict_mod.predict_from_artifacts(
            new_skus_path=dataset_dir / "new_skus.csv",
            model_path=r1_model,
            calibration_path=tampered_cal,
            output_path=tmp_path / "tampered_sub.csv",
            k=3,
            expected_skus=6,
        )


def test_official_evaluator_enforcement_all_four_outcomes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    pack_root = tmp_path / "pack_bundle"
    pack_data = _write_synthetic_competition_dataset(
        pack_root / "data",
        n_eligible=48,
        n_prehistory=8,
        n_new_skus=6,
    )
    # Point default validate_submission path to an absent location so only our test scripts resolve
    monkeypatch.setattr(run_mod.validate_sub_mod, "EVALUATE_SCRIPT", tmp_path / "absent_pack" / "evaluate.py")

    # 1. Evaluator present (discovered automatically beside data_dir) and succeeds
    marker_file = tmp_path / "auto_eval_args.txt"
    sibling_eval = pack_root / "evaluate.py"
    sibling_eval.write_text(
        f"""import sys
from pathlib import Path
Path({str(marker_file)!r}).write_text(" ".join(sys.argv[1:]), encoding="utf-8")
print("Format OK: 48 rows, 6 SKUs.")
sys.exit(0)
""",
        encoding="utf-8",
    )

    sub_pass = tmp_path / "pass" / "R4_predictions.csv"
    rc_pass = run_mod.main([
        "--data-dir", str(pack_data),
        "--model-out", str(tmp_path / "pass" / "model.joblib"),
        "--calibration-out", str(tmp_path / "pass" / "cal.json"),
        "--output", str(sub_pass),
        "--expected-skus", "6",
        "--require-official-check",
        "--no-verify-inputs",
    ])
    assert rc_pass == 0
    out_pass = capsys.readouterr().out
    assert "Official check : PASSED" in out_pass
    assert "Format OK: 48 rows, 6 SKUs." in out_pass
    assert marker_file.read_text(encoding="utf-8") == f"--submission {sub_pass} --check-only"

    # 2. Evaluator present but returning non-zero (stdout failure like real evaluate.py)
    bad_eval = tmp_path / "fail_eval.py"
    bad_eval.write_text(
        "import sys\nprint('SUBMISSION FORMAT ERROR: missing SKU rows')\nsys.exit(2)\n",
        encoding="utf-8",
    )
    with pytest.raises(run_mod.OfficialCheckError, match="exit code 2") as exc_info:
        run_mod.validate_saved_submission(
            sub_pass, expected_skus=6, evaluate_script=bad_eval, require_official_check=False
        )
    assert exc_info.value.returncode == 2
    assert "SUBMISSION FORMAT ERROR" in str(exc_info.value)

    rc_fail = run_mod.main([
        "--data-dir", str(pack_data),
        "--model-out", str(tmp_path / "fail_eval" / "model.joblib"),
        "--calibration-out", str(tmp_path / "fail_eval" / "cal.json"),
        "--output", str(tmp_path / "fail_eval" / "R4_predictions.csv"),
        "--expected-skus", "6",
        "--evaluate-script", str(bad_eval),
        "--no-verify-inputs",
    ])
    assert rc_fail == 1
    captured_fail = capsys.readouterr()
    assert "Official check FAILED (exit code 2)" in captured_fail.err
    assert "SUBMISSION FORMAT ERROR" in captured_fail.err

    # Remove sibling evaluator for missing-evaluator cases
    sibling_eval.unlink()
    missing_eval = tmp_path / "missing_eval.py"

    # 3. Evaluator missing WITH --require-official-check -> fails clearly
    rc_req_missing = run_mod.main([
        "--data-dir", str(pack_data),
        "--model-out", str(tmp_path / "req_miss" / "model.joblib"),
        "--calibration-out", str(tmp_path / "req_miss" / "cal.json"),
        "--output", str(tmp_path / "req_miss" / "R4_predictions.csv"),
        "--expected-skus", "6",
        "--evaluate-script", str(missing_eval),
        "--require-official-check",
        "--no-verify-inputs",
    ])
    assert rc_req_missing == 1
    req_err = capsys.readouterr().err
    assert "Official check FAILED" in req_err
    assert "not found" in req_err

    # 4. Evaluator missing WITHOUT --require-official-check -> succeeds clearly reporting SKIPPED, predictions identical
    sub_skip = tmp_path / "skip" / "R4_predictions.csv"
    rc_skip = run_mod.main([
        "--data-dir", str(pack_data),
        "--model-out", str(tmp_path / "skip" / "model.joblib"),
        "--calibration-out", str(tmp_path / "skip" / "cal.json"),
        "--output", str(sub_skip),
        "--expected-skus", "6",
        "--evaluate-script", str(missing_eval),
        "--no-verify-inputs",
    ])
    assert rc_skip == 0
    out_skip = capsys.readouterr().out
    assert "Official check : SKIPPED" in out_skip
    pd.testing.assert_frame_equal(
        pd.read_csv(sub_skip, dtype={"sku_id": str}),
        pd.read_csv(sub_pass, dtype={"sku_id": str}),
    )


def test_pipeline_writes_validated_buy_ratio_artifact_paired_with_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(run_mod.validate_sub_mod, "EVALUATE_SCRIPT", tmp_path / "absent_pack" / "evaluate.py")
    dataset_dir = _write_synthetic_competition_dataset(
        tmp_path / "br_data",
        n_eligible=40,
        n_prehistory=8,
        n_new_skus=6,
    )
    model_out = tmp_path / "art" / "model_bundle.joblib"
    cal_out = tmp_path / "art" / "calibration.json"
    summary = run_mod.run_pipeline(
        data_dir=dataset_dir,
        model_path=model_out,
        calibration_path=cal_out,
        submission_path=tmp_path / "sub" / "R4_predictions.csv",
        n_splits=5,
        expected_skus=6,
        verify_inputs=False,
    )

    # Default location: beside the model bundle, never the repo artifacts/ folder
    br_path = tmp_path / "art" / "buy_ratios.joblib"
    assert summary["artifacts"]["buy_ratios"] == str(br_path)
    assert br_path.is_file()

    art = predict_mod.load_buy_ratios(br_path)
    bundle = predict_mod.load_model_bundle(model_out)
    cal = predict_mod.load_calibration_artifact(cal_out)
    run_id, settings = predict_mod.validate_artifact_set(bundle, cal, art)
    assert run_id == art["run_id"] == summary["run_id"]
    assert art["settings"] == settings == summary["settings"]

    # Playbook 2.5: every eligible SKU kept, ratio = actual / max(predicted, 1)
    assert art["artifact_type"] == "buy_ratios"
    assert art["forecast_column"] == "p50"
    assert art["n_skus"] == 40 and len(set(art["sku_ids"])) == 40
    np.testing.assert_allclose(
        art["ratio"], art["actual_total"] / np.maximum(art["predicted_total"], 1.0), rtol=0, atol=1e-12
    )
    ref = art["reference"]
    assert (ref["tau_num"], ref["tau_den"]) == (5, 7)
    assert ref["k"] == 29  # ceil(40 * 5 / 7)
    assert ref["global_quantile"] == pytest.approx(float(np.sort(art["ratio"])[28]), abs=0)
    assert art["low_conf_rule"] is None
    assert summary["buy_ratios"]["k"] == 29
    assert summary["buy_ratios"]["global_quantile"] == ref["global_quantile"]

    # Same per-SKU table as recomputing from the OOF predictions directly
    curves, attrs = data_mod.build_training_table(
        attrs_path=dataset_dir / "sku_attributes_history.csv",
        sales_path=dataset_dir / "weekly_sales_history.csv",
        calendar_path=dataset_dir / "holiday_calendar.csv",
        verbose=False,
    )
    direct = calibrate.buy_ratio_table(model_mod.oof_predictions(attrs, curves, n_splits=5, mode="final"))
    assert direct["sku_id"].tolist() == list(art["sku_ids"])
    np.testing.assert_allclose(direct["ratio"].to_numpy(), art["ratio"], rtol=0, atol=1e-12)

    # Three-file pairing rejects a buy-ratio artifact from another run or with other settings
    other_run = copy.deepcopy(art)
    other_run["run_id"] = "another-run"
    with pytest.raises(ValueError, match="run_id mismatch"):
        predict_mod.validate_artifact_set(bundle, cal, other_run)
    other_settings = copy.deepcopy(art)
    other_settings["settings"]["percentile"] = 10.0
    with pytest.raises(ValueError, match="Incompatible settings.*percentile"):
        predict_mod.validate_artifact_set(bundle, cal, other_settings)

    # Tampered content is rejected on load
    def _bad(mutate):
        bad = copy.deepcopy(art)
        mutate(bad)
        return bad

    bad_cases = [
        (lambda a: a.update(artifact_type="model"), "artifact_type"),
        (lambda a: a.update(schema_version=2), "schema_version"),
        (lambda a: a.update(horizon=7), "horizon"),
        (lambda a: a.update(forecast_column="p90"), "forecast_column"),
        (lambda a: a.update(ratio=a["ratio"][:-1]), "length"),
        (lambda a: a["sku_ids"].__setitem__(1, a["sku_ids"][0]), "duplicate"),
        (lambda a: a["actual_total"].__setitem__(0, -1.0), "negative"),
        (lambda a: a["predicted_total"].__setitem__(0, np.nan), "non-finite"),
        (lambda a: a["ratio"].__setitem__(0, a["ratio"][0] + 0.5), "ratio array"),
        (lambda a: a["reference"].update(global_quantile=99.0), "global_quantile"),
        (lambda a: a["reference"].update(k=1), "reference"),
        (lambda a: a.pop("run_id"), "run_id"),
    ]
    for i, (mutate, msg) in enumerate(bad_cases):
        bad_path = tmp_path / f"bad_{i}.joblib"
        joblib.dump(_bad(mutate), bad_path)
        with pytest.raises(ValueError, match=msg):
            predict_mod.load_buy_ratios(bad_path)

    with pytest.raises(FileNotFoundError, match="buy-ratio artifact not found"):
        predict_mod.load_buy_ratios(tmp_path / "missing.joblib")


def _write_dev_truth_subset(dataset_dir: Path, sku_ids: list[str], out_path: Path, units: int = 60) -> Path:
    clusters = ["CL-476M", "CL-FQ80", "CL-NYYM", "CL-R0N6", "CL-RZH4", "CL-SJTJ"]
    rows = []
    for sku in sku_ids:
        for wk in range(1, config.HORIZON + 1):
            for cid in clusters:
                rows.append({
                    "sku_id": sku,
                    "week_number": wk,
                    "week_start": "2025-07-07",
                    "cluster_id": cid,
                    "actual_units": units // len(clusters),
                })
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def test_dev_holdout_cli_reports_honest_before_after(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    dataset_dir = _write_synthetic_competition_dataset(
        tmp_path / "dev_data",
        n_eligible=48,
        n_prehistory=8,
        n_new_skus=6,
    )
    dev_ids = [f"HIST-{i:04d}" for i in range(1, 9)]
    truth = _write_dev_truth_subset(dataset_dir, dev_ids, tmp_path / "dev_truth_subset.csv")
    dev_out = tmp_path / "art" / "dev_holdout.json"

    rc = run_mod.main([
        "--data-dir", str(dataset_dir),
        "--model-out", str(tmp_path / "art" / "model_bundle.joblib"),
        "--calibration-out", str(tmp_path / "art" / "calibration.json"),
        "--output", str(tmp_path / "sub" / "R4_predictions.csv"),
        "--expected-skus", "6",
        "--evaluate-script", str(tmp_path / "no_evaluate.py"),
        "--skip-uncertainty",
        "--dev-holdout-out", str(dev_out),
        "--dev-truth", str(truth),
        "--no-verify-inputs",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Buy ratios     :" in out
    assert "Dev holdout    :" in out

    report = json.loads(dev_out.read_text(encoding="utf-8"))
    assert report["scope"] == "dev_holdout_trained_before_cutoff"
    assert report["n_dev_skus"] == 8
    assert report["n_train_skus"] == 40  # eligible SKUs minus the dev SKUs
    assert report["holdout_before"]["n_rows"] == report["holdout_after"]["n_rows"] == 8 * config.HORIZON
    for key in ("coverage", "wape", "mean_width", "scaled_interval_score", "primary_score"):
        assert key in report["holdout_before"] and key in report["holdout_after"]
    # Calibration never moves the median, so WAPE is unchanged before vs after
    assert report["holdout_after"]["wape"] == pytest.approx(report["holdout_before"]["wape"], abs=1e-12)
    br = report["buy_ratio"]
    assert br["train_rank_k"] == 29  # ceil(40 * 5 / 7)
    for rule in ("ratio_rule", "p50_rule"):
        assert 0.0 <= br[rule]["share_actual_le_buy"] <= 1.0
        assert br[rule]["cost_inr"] == pytest.approx(
            config.CU * br[rule]["stockout_units"] + config.CO * br[rule]["overstock_units"]
        )

    # Invalid dev truth inputs fail before any model is trained
    raw = run_mod.load_raw_history_attrs(dataset_dir / "sku_attributes_history.csv")
    paths = run_mod.resolve_data_paths(dataset_dir)
    empty = pd.DataFrame()
    unknown = _write_dev_truth_subset(dataset_dir, ["NOT-A-SKU"], tmp_path / "unknown.csv")
    with pytest.raises(ValueError, match="missing from sku_attributes_history"):
        run_mod.run_dev_holdout(paths, raw, empty, empty, dev_truth_path=unknown)
    short = pd.read_csv(truth)
    short[short["week_number"] != 8].to_csv(tmp_path / "short.csv", index=False)
    with pytest.raises(ValueError, match="weeks 1..8"):
        run_mod.run_dev_holdout(paths, raw, empty, empty, dev_truth_path=tmp_path / "short.csv")
    with pytest.raises(FileNotFoundError, match="dev_truth.csv not found"):
        run_mod.run_dev_holdout(paths, raw, empty, empty)


def test_dev_holdout_dev_preds_out_is_additive_only(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    dataset_dir = _write_synthetic_competition_dataset(
        tmp_path / "dev_data",
        n_eligible=48,
        n_prehistory=8,
        n_new_skus=6,
    )
    dev_ids = [f"HIST-{i:04d}" for i in range(1, 9)]
    truth = _write_dev_truth_subset(dataset_dir, dev_ids, tmp_path / "dev_truth_subset.csv")
    dev_out_with_preds = tmp_path / "with_preds" / "dev_holdout.json"
    dev_preds_out = tmp_path / "with_preds" / "R4_dev_predictions.csv"

    # Baseline run without --dev-preds-out
    dev_out_plain = tmp_path / "plain" / "dev_holdout.json"
    rc_plain = run_mod.main([
        "--data-dir", str(dataset_dir),
        "--model-out", str(tmp_path / "plain" / "model_bundle.joblib"),
        "--calibration-out", str(tmp_path / "plain" / "calibration.json"),
        "--output", str(tmp_path / "plain" / "R4_predictions.csv"),
        "--expected-skus", "6",
        "--evaluate-script", str(tmp_path / "no_evaluate.py"),
        "--skip-uncertainty",
        "--dev-holdout-out", str(dev_out_plain),
        "--dev-truth", str(truth),
        "--no-verify-inputs",
    ])
    assert rc_plain == 0

    # Additive --dev-preds-out alongside --dev-holdout-out
    rc_both = run_mod.main([
        "--data-dir", str(dataset_dir),
        "--model-out", str(tmp_path / "with_preds" / "model_bundle.joblib"),
        "--calibration-out", str(tmp_path / "with_preds" / "calibration.json"),
        "--output", str(tmp_path / "with_preds" / "R4_predictions.csv"),
        "--expected-skus", "6",
        "--evaluate-script", str(tmp_path / "no_evaluate.py"),
        "--skip-uncertainty",
        "--dev-holdout-out", str(dev_out_with_preds),
        "--dev-preds-out", str(dev_preds_out),
        "--dev-truth", str(truth),
        "--no-verify-inputs",
    ])
    out_both = capsys.readouterr().out
    assert rc_both == 0
    assert "Dev preds      :" in out_both

    # JSON output matches identical metrics (excluding run_id)
    r_plain = json.loads(dev_out_plain.read_text(encoding="utf-8"))
    r_both = json.loads(dev_out_with_preds.read_text(encoding="utf-8"))
    r_plain.pop("run_id")
    r_both.pop("run_id")
    assert r_both == r_plain

    preds_df = pd.read_csv(dev_preds_out, dtype={"sku_id": str})
    assert list(preds_df.columns) == ["sku_id", "week_number", "p10", "p50", "p90", "is_low_conf"]
    assert len(preds_df) == 8 * config.HORIZON
    assert set(preds_df["sku_id"]) == set(dev_ids)
    assert (preds_df["p10"] <= preds_df["p50"]).all() and (preds_df["p50"] <= preds_df["p90"]).all()

    # --dev-preds-out also works cleanly without --dev-holdout-out
    solo_preds = tmp_path / "solo" / "R4_dev_predictions.csv"
    rc_solo = run_mod.main([
        "--data-dir", str(dataset_dir),
        "--model-out", str(tmp_path / "solo" / "model_bundle.joblib"),
        "--calibration-out", str(tmp_path / "solo" / "calibration.json"),
        "--output", str(tmp_path / "solo" / "R4_predictions.csv"),
        "--expected-skus", "6",
        "--evaluate-script", str(tmp_path / "no_evaluate.py"),
        "--skip-uncertainty",
        "--dev-preds-out", str(solo_preds),
        "--dev-truth", str(truth),
        "--no-verify-inputs",
    ])
    assert rc_solo == 0
    pd.testing.assert_frame_equal(preds_df, pd.read_csv(solo_preds, dtype={"sku_id": str}))


def test_confidence_fallback_flag_parses_and_defaults_off(monkeypatch: pytest.MonkeyPatch):
    captured: list[bool] = []

    def _capture(**kwargs):
        captured.append(kwargs["use_confidence_fallback"])
        raise ValueError("stop after parsing")

    monkeypatch.setattr(run_mod, "run_pipeline", _capture)
    assert run_mod.main([]) == 1
    assert run_mod.main(["--confidence-fallback"]) == 1
    assert captured == [False, True]


def _stub_summary(tmp_path: Path, artifacts: dict | None = None) -> dict:
    arts = {
        "model_bundle": str(tmp_path / "art" / "model_bundle.joblib"),
        "calibration": str(tmp_path / "art" / "calibration.json"),
        "buy_ratios": str(tmp_path / "art" / "buy_ratios.joblib"),
        "submission": str(tmp_path / "R4_predictions.csv"),
    }
    arts.update(artifacts or {})
    return {
        "run_id": "stub-run",
        "data_dir": str(tmp_path),
        "artifacts": arts,
        "buy_ratios": {
            "n_skus": 1050, "n_denominator_guarded": 0, "critical_level": "5/7",
            "k": 750, "global_quantile": 1.2382, "n_low_conf": 0, "low_conf_quantile": None,
        },
        "dev_holdout": None,
        "counts": {"full_history_skus": 1200, "eligible_history_skus": 1050, "new_skus": 150, "encoder_feature_dim": 110},
        "calibration_report": {
            "method": "cqr_normalized_median", "q": 0.0377,
            "before": {"coverage": 0.771}, "after": {"coverage": 0.800, "wape": 0.4205},
        },
        "validation": {"rows": 1200, "skus": 150, "official_check": "skipped_missing_pack_evaluate",
                       "evaluate_script": str(tmp_path / "evaluate.py")},
        "uncertainty": None,
    }


def test_one_command_runs_dev_holdout_and_metrics_by_default_and_skip_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import write_metrics_final

    calls: list[dict] = []
    metrics_calls: list[list[str]] = []
    monkeypatch.setattr(run_mod, "run_pipeline", lambda **kw: calls.append(kw) or _stub_summary(tmp_path))
    monkeypatch.setattr(write_metrics_final, "main", lambda argv: metrics_calls.append(argv) or 0)
    art = tmp_path / "art"
    base = ["--model-out", str(art / "model_bundle.joblib"), "--calibration-out", str(art / "calibration.json")]
    data_with_truth = tmp_path / "data_with_truth"
    data_with_truth.mkdir()
    (data_with_truth / "dev_truth.csv").write_text("sku_id\n", encoding="utf-8")
    monkeypatch.setattr(run_mod, "resolve_data_dir", lambda _=None: data_with_truth)

    # Default: dev holdout + dev predictions beside the bundle, then metrics_final.json
    assert run_mod.main(base) == 0
    assert calls[-1]["dev_holdout_path"] == str(art / "dev_holdout.json")
    assert calls[-1]["dev_preds_path"] == str(art / "R4_dev_predictions.csv")
    assert len(metrics_calls) == 1
    argv = metrics_calls[0]
    assert argv[argv.index("--artifacts-dir") + 1] == str(art)
    assert argv[argv.index("--submission") + 1] == str(tmp_path / "R4_predictions.csv")

    # --skip-dev-holdout: no dev holdout, no dev predictions, no metrics_final
    assert run_mod.main(base + ["--skip-dev-holdout"]) == 0
    assert calls[-1]["dev_holdout_path"] is None
    assert calls[-1]["dev_preds_path"] is None
    assert len(metrics_calls) == 1

    # Explicit paths are still honoured
    assert run_mod.main(base + ["--dev-holdout-out", str(art / "x.json")]) == 0
    assert calls[-1]["dev_holdout_path"] == str(art / "x.json")
    assert len(metrics_calls) == 2

    # A custom --dev-truth runs the dev holdout but skips metrics_final (it reads <data-dir>/dev_truth.csv)
    assert run_mod.main(base + ["--dev-truth", str(tmp_path / "other_truth.csv")]) == 0
    assert calls[-1]["dev_truth_path"] == str(tmp_path / "other_truth.csv")
    assert len(metrics_calls) == 2

    # No dev_truth.csv and nothing requested explicitly: skipped with a note, no metrics
    (data_with_truth / "dev_truth.csv").unlink()
    assert run_mod.main(base) == 0
    assert calls[-1]["dev_holdout_path"] is None and calls[-1]["dev_preds_path"] is None
    assert len(metrics_calls) == 2

    # The new flags parse and default to off
    with pytest.raises(SystemExit):
        run_mod.main(["--from-artifacts", "--unknown-flag"])


def test_from_artifacts_missing_bundle_fails_clearly_without_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    dataset_dir = _write_synthetic_competition_dataset(
        tmp_path / "data", n_eligible=16, n_prehistory=2, n_new_skus=4
    )

    def _no_training(**_):
        raise AssertionError("--from-artifacts must not train")

    monkeypatch.setattr(run_mod, "run_pipeline", _no_training)
    rc = run_mod.main([
        "--from-artifacts",
        "--data-dir", str(dataset_dir),
        "--model-out", str(tmp_path / "missing" / "model_bundle.joblib"),
        "--calibration-out", str(tmp_path / "missing" / "calibration.json"),
        "--output", str(tmp_path / "R4_predictions.csv"),
        "--expected-skus", "4",
        "--no-verify-inputs",
    ])
    err = capsys.readouterr().err
    assert rc == 1
    assert "--from-artifacts failed" in err
    assert "model artifact not found" in err
    assert not (tmp_path / "R4_predictions.csv").exists()

