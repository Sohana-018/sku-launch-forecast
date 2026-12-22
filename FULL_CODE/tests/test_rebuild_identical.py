"""Tests pinning organiser input hashes and verifying submission rebuild reproducibility."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as config_mod  # noqa: E402
import data as data_mod  # noqa: E402
import predict as predict_mod  # noqa: E402
import run as run_mod  # noqa: E402
from tests.pack_guard import resolve_pack_or_skip  # noqa: E402

MANIFEST_PATH = ROOT / "artifacts" / "input_manifest.json"
COMMITTED_SUBMISSION = REPO_ROOT / "submission" / "R4_predictions.csv"


def _sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _first_differing_cell(expected_df: pd.DataFrame, actual_df: pd.DataFrame) -> str:
    """Return a concise description of the first differing cell or shape mismatch."""
    if list(expected_df.columns) != list(actual_df.columns):
        return f"columns differ: expected {list(expected_df.columns)}, got {list(actual_df.columns)}"
    if len(expected_df) != len(actual_df):
        return f"row counts differ: expected {len(expected_df)}, got {len(actual_df)}"

    for row_idx in range(len(expected_df)):
        for col in expected_df.columns:
            exp_val = expected_df.iloc[row_idx][col]
            act_val = actual_df.iloc[row_idx][col]
            if pd.isna(exp_val) and pd.isna(act_val):
                continue
            if exp_val != act_val:
                return f"row={row_idx}, col={col!r}: expected={exp_val!r}, actual={act_val!r}"
    return "all parsed cell values match; raw file bytes/formatting differ"


def test_rebuild_from_committed_artifacts_matches_submission_sha256(tmp_path: Path):
    pack_dir = resolve_pack_or_skip()

    data_mod.verify_inputs(pack_dir, MANIFEST_PATH)

    rebuilt_csv = tmp_path / "R4_predictions.csv"
    # Use run.predict_from_saved_artifacts rather than predict.predict_from_artifacts because
    # this is the shipped --from-artifacts route and the only one that takes buy ratios.
    loaded = run_mod.predict_from_saved_artifacts(
        data_dir=pack_dir,
        model_path=predict_mod.DEFAULT_MODEL_PATH,
        calibration_path=predict_mod.DEFAULT_CALIBRATION_PATH,
        buy_ratios_path=predict_mod.DEFAULT_BUY_RATIOS_PATH,
        submission_path=rebuilt_csv,
        mode=config_mod.MODE,
        expected_skus=predict_mod.EXPECTED_EVAL_SKUS,
    )
    out_path = Path(loaded["artifacts"]["submission"])

    expected_sha = _sha256_bytes(COMMITTED_SUBMISSION)
    actual_sha = _sha256_bytes(out_path)
    if actual_sha != expected_sha:
        expected_df = pd.read_csv(COMMITTED_SUBMISSION, dtype={"sku_id": str})
        actual_df = pd.read_csv(out_path, dtype={"sku_id": str})
        first_diff = _first_differing_cell(expected_df, actual_df)
        try:
            pd.testing.assert_frame_equal(actual_df, expected_df)
        except AssertionError as exc:
            raise AssertionError(
                f"Rebuilt submission differs from committed submission ({actual_sha} != {expected_sha}); "
                f"first differing cell: {first_diff}\n{exc}"
            ) from exc
        pytest.fail(
            f"Serialization drift: rebuilt submission SHA-256 ({actual_sha}) differs from "
            f"committed submission ({expected_sha}); parsed frames are equal."
        )


def test_tampering_one_byte_in_copied_input_raises_with_filename(tmp_path: Path):
    pack_dir = resolve_pack_or_skip()
    copied_dir = tmp_path / "copied_pack"
    copied_dir.mkdir(parents=True)
    subset = ("new_skus.csv", "holiday_calendar.csv")
    for fname in subset:
        shutil.copy2(pack_dir / fname, copied_dir / fname)

    full_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    subset_manifest_path = tmp_path / "subset_manifest.json"
    subset_manifest_path.write_text(
        json.dumps({fname: full_manifest[fname] for fname in subset}),
        encoding="utf-8",
    )

    # Sanity check: unmodified two-file copy passes verification
    data_mod.verify_inputs(copied_dir, subset_manifest_path, require_all=True)

    tampered_name = "new_skus.csv"
    tampered_path = copied_dir / tampered_name
    raw = bytearray(tampered_path.read_bytes())
    raw[-1] = ord(" ") if raw[-1] != ord(" ") else ord("!")
    tampered_path.write_bytes(bytes(raw))

    with pytest.raises(ValueError) as exc_info:
        data_mod.verify_inputs(copied_dir, subset_manifest_path, require_all=True)

    msg = str(exc_info.value)
    assert tampered_name in msg
    assert "not the data this project was built on" in msg.lower()


def test_run_pipeline_verifies_inputs_and_prints_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    # Verify input_manifest() schema on synthetic directory (including store_clusters.csv)
    synth_dir = tmp_path / "synth_manifest_data"
    synth_dir.mkdir()
    for fname in data_mod.MANIFEST_FILES:
        (synth_dir / fname).write_text("a,b\n1,2\n", encoding="utf-8")

    manifest = data_mod.input_manifest(synth_dir)
    assert set(manifest.keys()) == set(data_mod.MANIFEST_FILES)
    for fname in data_mod.MANIFEST_FILES:
        assert set(manifest[fname].keys()) == {"sha256", "byte_size", "rows", "columns"}
        assert manifest[fname]["rows"] == 1
        assert manifest[fname]["columns"] == ["a", "b"]

    manifest_file = tmp_path / "input_manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    data_mod.verify_inputs(synth_dir, manifest_file, require_all=True)

    # Scoped verify_inputs (require_all=False) skips absent pinned files and absent manifest with a note;
    # with require_all=True, missing optional files do not raise, while a missing required file does.
    required_only_dir = tmp_path / "required_only_dir"
    required_only_dir.mkdir()
    for fname in data_mod.REQUIRED_DATA_FILES:
        shutil.copy2(synth_dir / fname, required_only_dir / fname)
    assert all(not (required_only_dir / opt).exists() for opt in data_mod.OPTIONAL_MANIFEST_FILES)
    data_mod.verify_inputs(required_only_dir, manifest_file, require_all=True)

    partial_dir = tmp_path / "partial_dir"
    partial_dir.mkdir()
    shutil.copy2(synth_dir / "new_skus.csv", partial_dir / "new_skus.csv")
    data_mod.verify_inputs(partial_dir, manifest_file, require_all=False)
    with pytest.raises(ValueError, match="missing"):
        data_mod.verify_inputs(partial_dir, manifest_file, require_all=True)

    missing_manifest = tmp_path / "nonexistent_manifest.json"
    data_mod.verify_inputs(partial_dir, missing_manifest, require_all=False)
    assert "skipping input verification" in capsys.readouterr().out.lower()
    with pytest.raises(ValueError, match="manifest not found"):
        data_mod.verify_inputs(partial_dir, missing_manifest, require_all=True)

    # Confirm run_pipeline calls verify_inputs() right after resolve_data_paths() and prints confirmation
    monkeypatch.setattr(run_mod, "load_raw_history_attrs", lambda _p: (_ for _ in ()).throw(RuntimeError("stop after verify")))
    with pytest.raises(RuntimeError, match="stop after verify"):
        run_mod.run_pipeline(
            data_dir=synth_dir,
            manifest_path=manifest_file,
            verify_inputs=True,
        )
    assert "Inputs verified against artifacts/input_manifest.json" in capsys.readouterr().out

    # Passing tampered data to run_pipeline raises ValueError before loading history when verify_inputs=True
    (synth_dir / "dev_truth.csv").write_text("a,b\n9,9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dev_truth.csv"):
        run_mod.run_pipeline(
            data_dir=synth_dir,
            manifest_path=manifest_file,
            verify_inputs=True,
        )

    # predict_from_saved_artifacts enforces verify_inputs(require_all=True) by default
    with pytest.raises(ValueError, match="dev_truth.csv"):
        run_mod.predict_from_saved_artifacts(
            data_dir=synth_dir,
            manifest_path=manifest_file,
            verify_inputs=True,
        )
    # Bypassing verification via --no-verify-inputs / verify_inputs=False proceeds past verify_inputs
    monkeypatch.setattr(run_mod.predict_mod, "load_model_bundle", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("reached load")))
    with pytest.raises(RuntimeError, match="reached load"):
        run_mod.predict_from_saved_artifacts(
            data_dir=synth_dir,
            manifest_path=manifest_file,
            verify_inputs=False,
        )
