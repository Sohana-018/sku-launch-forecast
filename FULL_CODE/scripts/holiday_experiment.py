"""Compare holiday-features OFF vs ON across all four rolling origins using run_rolling_origins()."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import config  # noqa: E402
import data as data_mod  # noqa: E402
import run as run_mod  # noqa: E402

DEFAULT_OUT_PATH = CODE_ROOT / "artifacts" / "holiday_experiment.json"


def run_experiment(
    data_dir: str | Path | None = None,
    output_path: str | Path = DEFAULT_OUT_PATH,
) -> dict:
    """Run four-origin rolling holdouts with use_holidays=False and use_holidays=True."""
    paths = run_mod.resolve_data_paths(data_dir)
    raw_history_attrs = run_mod.load_raw_history_attrs(paths["sku_attributes_history"])
    eligible_curves, eligible_attrs = data_mod.build_training_table(
        attrs_path=paths["sku_attributes_history"],
        sales_path=paths["weekly_sales_history"],
        calendar_path=paths["holiday_calendar"],
        verbose=False,
    )

    orig_flag = config.USE_HOLIDAY_FEATURES
    table_rows: list[dict] = []
    arms: dict[str, dict] = {}

    try:
        with tempfile.TemporaryDirectory() as tmp_root:
            for arm_name, use_hol in (("off", False), ("on", True)):
                config.USE_HOLIDAY_FEATURES = use_hol
                arm_dir = Path(tmp_root) / arm_name
                run_mod.run_rolling_origins(
                    paths,
                    raw_history_attrs,
                    eligible_attrs,
                    eligible_curves,
                    cutoffs=config.TRAIN_CUTOFFS,
                    output_dir=arm_dir,
                    use_holidays=use_hol,
                )
                origin_json = json.loads(
                    (arm_dir / "dev_holdout_by_origin.json").read_text(encoding="utf-8")
                )
                per_origin: dict[str, dict] = {}
                wapes, covs, prims, siss, top_wapes = [], [], [], [], []
                for cutoff, entry in origin_json.items():
                    ha = entry["holdout_after"]
                    row = {
                        "arm": arm_name,
                        "use_holidays": bool(use_hol),
                        "origin": entry["origin"],
                        "cutoff": cutoff,
                        "n_train": int(entry["n_train_skus"]),
                        "n_dev": int(entry["n_dev_skus"]),
                        "q": round(float(entry["q"]), 6),
                        "wape": round(float(ha["wape"]), 4),
                        "coverage": round(float(ha["coverage"]), 4),
                        "primary_score": round(float(ha["primary_score"]), 4),
                        "scaled_interval_score": round(float(ha["scaled_interval_score"]), 4),
                        "top_quartile_wape": round(float(entry["top_quartile_wape"]), 4),
                    }
                    per_origin[cutoff] = row
                    table_rows.append(row)
                    wapes.append(float(ha["wape"]))
                    covs.append(float(ha["coverage"]))
                    prims.append(float(ha["primary_score"]))
                    siss.append(float(ha["scaled_interval_score"]))
                    top_wapes.append(float(entry["top_quartile_wape"]))

                n = len(prims)
                arms[arm_name] = {
                    "use_holidays": bool(use_hol),
                    "mean_wape": round(sum(wapes) / n, 4),
                    "mean_coverage": round(sum(covs) / n, 4),
                    "mean_primary_score": round(sum(prims) / n, 4),
                    "mean_scaled_interval_score": round(sum(siss) / n, 4),
                    "mean_top_quartile_wape": round(sum(top_wapes) / n, 4),
                    "per_origin": per_origin,
                }
                print(
                    f"[{arm_name}] mean_primary={arms[arm_name]['mean_primary_score']:.4f}, "
                    f"mean_wape={arms[arm_name]['mean_wape']:.4f}, "
                    f"mean_cov={arms[arm_name]['mean_coverage']:.4f}",
                    flush=True,
                )
    finally:
        config.USE_HOLIDAY_FEATURES = orig_flag

    payload = {
        "source": "FULL_CODE/scripts/holiday_experiment.py via run.run_rolling_origins()",
        "use_holiday_features_default": bool(orig_flag),
        "arms": arms,
        "table": table_rows,
    }
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("\n=== HOLIDAY FEATURES FOUR-ORIGIN TABLE ===")
    print(pd.DataFrame(table_rows).to_string(index=False))
    return payload


if __name__ == "__main__":
    run_experiment()
