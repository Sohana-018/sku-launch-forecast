"""Evaluate target transform x volume-weighting variants across all four rolling origins."""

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

VARIANTS = (
    ("raw_unweighted", "raw", False),
    ("log1p_unweighted", "log1p", False),
    ("raw_volume_weighted", "raw", True),
    ("log1p_volume_weighted", "log1p", True),
)
DEFAULT_OUT_PATH = CODE_ROOT / "artifacts" / "transform_variants.json"


def evaluate_variants(
    data_dir: str | Path | None = None,
    output_path: str | Path = DEFAULT_OUT_PATH,
) -> dict:
    """Run run_rolling_origins() with config overrides for all four variants."""
    paths = run_mod.resolve_data_paths(data_dir)
    raw_history_attrs = run_mod.load_raw_history_attrs(paths["sku_attributes_history"])
    eligible_curves, eligible_attrs = data_mod.build_training_table(
        attrs_path=paths["sku_attributes_history"],
        sales_path=paths["weekly_sales_history"],
        calendar_path=paths["holiday_calendar"],
        verbose=False,
    )

    orig_transform = config.TARGET_TRANSFORM
    orig_weighted = config.VOLUME_WEIGHTED

    variant_rows: list[dict] = []
    summaries: dict[str, dict] = {}

    try:
        with tempfile.TemporaryDirectory() as tmp_root:
            for name, transform, weighted in VARIANTS:
                config.TARGET_TRANSFORM = transform
                config.VOLUME_WEIGHTED = weighted
                v_dir = Path(tmp_root) / name
                run_mod.run_rolling_origins(
                    paths,
                    raw_history_attrs,
                    eligible_attrs,
                    eligible_curves,
                    cutoffs=config.TRAIN_CUTOFFS,
                    output_dir=v_dir,
                    target_transform=transform,
                    volume_weighted=weighted,
                )
                origin_json = json.loads(
                    (v_dir / "dev_holdout_by_origin.json").read_text(encoding="utf-8")
                )
                per_origin: dict[str, dict] = {}
                prims: list[float] = []
                top_wapes: list[float] = []
                wapes: list[float] = []
                for cutoff, entry in origin_json.items():
                    ha = entry["holdout_after"]
                    row = {
                        "variant": name,
                        "target_transform": transform,
                        "volume_weighted": bool(weighted),
                        "origin": entry["origin"],
                        "cutoff": cutoff,
                        "n_train": int(entry["n_train_skus"]),
                        "n_dev": int(entry["n_dev_skus"]),
                        "q": round(float(entry["q"]), 6),
                        "wape": round(float(ha["wape"]), 4),
                        "coverage": round(float(ha["coverage"]), 4),
                        "scaled_interval_score": round(float(ha["scaled_interval_score"]), 4),
                        "primary_score": round(float(ha["primary_score"]), 4),
                        "top_quartile_wape": round(float(entry["top_quartile_wape"]), 4),
                    }
                    variant_rows.append(row)
                    per_origin[cutoff] = row
                    prims.append(float(ha["primary_score"]))
                    top_wapes.append(float(entry["top_quartile_wape"]))
                    wapes.append(float(ha["wape"]))

                summaries[name] = {
                    "target_transform": transform,
                    "volume_weighted": bool(weighted),
                    "mean_primary_score": round(sum(prims) / len(prims), 4),
                    "mean_wape": round(sum(wapes) / len(wapes), 4),
                    "mean_top_quartile_wape": round(sum(top_wapes) / len(top_wapes), 4),
                    "per_origin": per_origin,
                }
                print(
                    f"[{name}] mean_primary={summaries[name]['mean_primary_score']:.4f}, "
                    f"mean_wape={summaries[name]['mean_wape']:.4f}, "
                    f"mean_top_q_wape={summaries[name]['mean_top_quartile_wape']:.4f}",
                    flush=True,
                )
    finally:
        config.TARGET_TRANSFORM = orig_transform
        config.VOLUME_WEIGHTED = orig_weighted

    base_summary = summaries["raw_unweighted"]
    best_name = max(summaries, key=lambda k: summaries[k]["mean_primary_score"])
    best_summary = summaries[best_name]
    adopt = (
        best_name != "raw_unweighted"
        and best_summary["mean_primary_score"] > base_summary["mean_primary_score"]
        and best_summary["mean_top_quartile_wape"] < base_summary["mean_top_quartile_wape"]
    )
    chosen_name = best_name if adopt else "raw_unweighted"

    payload = {
        "source": "FULL_CODE/scripts/eval_transform_variants.py via run.run_rolling_origins()",
        "selection_rule": "Pick best mean primary_score across 4 origins only if mean top_quartile_wape also beats raw_unweighted.",
        "chosen_default": chosen_name,
        "adopted_change": bool(adopt),
        "summaries": summaries,
        "table": variant_rows,
    }
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    df = pd.DataFrame(variant_rows)
    print("\n=== FOUR-ORIGIN VARIANT TABLE ===")
    print(df.to_string(index=False))
    print(f"\nChosen default: {chosen_name} (adopted={adopt})")
    return payload


if __name__ == "__main__":
    evaluate_variants()
