"""Sweep quantile GBDT max_depth and tree counts across all four rolling origins."""

from __future__ import annotations

import argparse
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

DEFAULT_OUT_PATH = CODE_ROOT / "artifacts" / "depth_sweep.json"


def run_depth_sweep(
    data_dir: str | Path | None = None,
    output_path: str | Path = DEFAULT_OUT_PATH,
    depths: tuple[int, ...] | list[int] = config.DEPTH_SWEEP,
) -> dict:
    """Run run_rolling_origins() for each (max_depth, n_estimators) pair without mutating config."""
    paths = run_mod.resolve_data_paths(data_dir)
    raw_history_attrs = run_mod.load_raw_history_attrs(paths["sku_attributes_history"])
    eligible_curves, eligible_attrs = data_mod.build_training_table(
        attrs_path=paths["sku_attributes_history"],
        sales_path=paths["weekly_sales_history"],
        calendar_path=paths["holiday_calendar"],
        verbose=False,
    )

    table_rows: list[dict] = []
    summaries: dict[str, dict] = {}

    with tempfile.TemporaryDirectory() as tmp_root:
        for depth in depths:
            depth_int = int(depth)
            n_est = int(config.TREE_COUNT_BY_DEPTH[depth_int])
            key = f"depth_{depth_int}"
            d_dir = Path(tmp_root) / key
            run_mod.run_rolling_origins(
                paths,
                raw_history_attrs,
                eligible_attrs,
                eligible_curves,
                cutoffs=config.TRAIN_CUTOFFS,
                output_dir=d_dir,
                max_depth=depth_int,
                n_estimators=n_est,
            )
            origin_json = json.loads(
                (d_dir / "dev_holdout_by_origin.json").read_text(encoding="utf-8")
            )
            per_origin: dict[str, dict] = {}
            wapes, covs, prims, siss, top_wapes = [], [], [], [], []
            for cutoff, entry in origin_json.items():
                ha = entry["holdout_after"]
                row = {
                    "max_depth": depth_int,
                    "n_estimators": n_est,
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
            summaries[key] = {
                "max_depth": depth_int,
                "n_estimators": n_est,
                "mean_wape": round(sum(wapes) / n, 4),
                "mean_coverage": round(sum(covs) / n, 4),
                "mean_primary_score": round(sum(prims) / n, 4),
                "mean_scaled_interval_score": round(sum(siss) / n, 4),
                "mean_top_quartile_wape": round(sum(top_wapes) / n, 4),
                "per_origin": per_origin,
            }
            print(
                f"[depth={depth_int}, trees={n_est}] "
                f"mean_primary={summaries[key]['mean_primary_score']:.4f}, "
                f"mean_wape={summaries[key]['mean_wape']:.4f}, "
                f"mean_top_q_wape={summaries[key]['mean_top_quartile_wape']:.4f}",
                flush=True,
            )

    base_key = f"depth_{int(config.GBDT_PARAMS['max_depth'])}"
    base_summary = summaries.get(base_key)
    best_key = max(summaries, key=lambda k: summaries[k]["mean_primary_score"])
    best_summary = summaries[best_key]
    adopt = (
        base_summary is not None
        and best_key != base_key
        and best_summary["mean_primary_score"] > base_summary["mean_primary_score"]
        and best_summary["mean_top_quartile_wape"] <= base_summary["mean_top_quartile_wape"]
    )
    chosen_key = best_key if adopt else (base_key if base_summary is not None else best_key)

    payload = {
        "source": "FULL_CODE/scripts/depth_sweep.py via run.run_rolling_origins()",
        "selection_rule": "Adopt only if mean primary_score improves over default depth and mean top_quartile_wape does not get worse.",
        "depths_run": [int(d) for d in depths],
        "chosen_default": chosen_key,
        "adopted_change": bool(adopt),
        "summaries": summaries,
        "table": table_rows,
    }
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("\n=== DEPTH SWEEP FOUR-ORIGIN TABLE ===")
    print(pd.DataFrame(table_rows).to_string(index=False))
    print(f"\nChosen default: {chosen_key} (adopted={adopt})")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run depth sweep across rolling origins.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output", default=str(DEFAULT_OUT_PATH))
    parser.add_argument(
        "--depths",
        nargs="+",
        type=int,
        default=list(config.DEPTH_SWEEP),
        help="Depth values to evaluate (default: config.DEPTH_SWEEP).",
    )
    args = parser.parse_args(argv)
    run_depth_sweep(data_dir=args.data_dir, output_path=args.output, depths=args.depths)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
