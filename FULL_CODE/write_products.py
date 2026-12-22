"""Write FULL_CODE/artifacts/products.csv from new_skus.csv (same source app.py uses).

Columns (exact):
  sku_id, sku_name, category, sub_category, launch_date, unit_price, colour, material, price_band, marketing_spend_flag

Usage (from FULL_CODE/):
  python write_products.py
  python write_products.py --data-dir <pack data dir> --output artifacts/products.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import data as data_mod  # noqa: E402

DEFAULT_OUTPUT_PATH = CODE_DIR / "artifacts" / "products.csv"
COLUMNS = (
    "sku_id",
    "sku_name",
    "category",
    "sub_category",
    "launch_date",
    "unit_price",
    "colour",
    "material",
    "price_band",
    "marketing_spend_flag",
)


def build_products_table(new_skus_path: Path) -> pd.DataFrame:
    """Build the products table from new_skus.csv using the same loader app.py uses."""
    cleaned = data_mod.load_new_skus(new_skus_path)
    raw = pd.read_csv(new_skus_path, dtype={"sku_id": str})
    raw["sku_id"] = raw["sku_id"].astype(str).str.strip()

    if "price_inr" not in cleaned.columns and "price_inr" not in raw.columns:
        raise KeyError("new_skus.csv does not contain required column 'price_inr'")

    extra_cols = [
        c
        for c in (
            "sku_id",
            "sku_name",
            "launch_date",
            "price_inr",
            "colour",
            "material",
            "price_band",
            "marketing_spend_flag",
        )
        if c in raw.columns
    ]
    base_cols = ["sku_id", "category", "sub_category"] + (["price_inr"] if "price_inr" in cleaned.columns else [])
    merged = cleaned[base_cols].copy()
    merged["sku_id"] = merged["sku_id"].astype(str).str.strip()
    if len(extra_cols) > 1:
        merged = merged.merge(
            raw[extra_cols].drop_duplicates("sku_id"),
            on="sku_id",
            how="left",
            suffixes=("", "_raw"),
        )

    if "price_inr" not in merged.columns and "price_inr_raw" in merged.columns:
        merged["price_inr"] = merged["price_inr_raw"]
    merged["unit_price"] = pd.to_numeric(merged["price_inr"], errors="raise")
    if merged["unit_price"].isna().any() or (merged["unit_price"] <= 0).any():
        raise ValueError("new_skus.csv 'price_inr' must contain only positive finite numbers")

    for col in ("sku_name", "launch_date", "colour", "material", "price_band"):
        if col not in merged.columns:
            merged[col] = ""
    if "marketing_spend_flag" not in merged.columns:
        merged["marketing_spend_flag"] = 0

    out = merged[list(COLUMNS)].copy()
    out["sku_id"] = out["sku_id"].astype(str).str.strip()
    out["sku_name"] = out["sku_name"].fillna("").astype(str).str.strip()
    out["category"] = out["category"].fillna("").astype(str).str.strip()
    out["sub_category"] = out["sub_category"].fillna("").astype(str).str.strip()
    out["launch_date"] = out["launch_date"].map(
        lambda v: str(pd.Timestamp(v).date()) if pd.notna(v) and str(v).strip() != "" else ""
    )
    out["unit_price"] = out["unit_price"].astype(float)
    out["colour"] = out["colour"].fillna("").astype(str).str.strip()
    out["material"] = out["material"].fillna("").astype(str).str.strip()
    out["price_band"] = out["price_band"].fillna("").astype(str).str.strip()
    out["marketing_spend_flag"] = pd.to_numeric(out["marketing_spend_flag"], errors="raise").astype(int)
    out = out.drop_duplicates("sku_id", keep="first").reset_index(drop=True)
    return out


def write_products_csv(data_dir: str | Path | None = None, output_path: str | Path = DEFAULT_OUTPUT_PATH) -> Path:
    """Resolve data_dir, build products table, and write CSV with LF line endings."""
    resolved = data_mod.resolve_data_dir(data_dir)
    df = build_products_table(resolved / "new_skus.csv")
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, lineterminator="\n")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write artifacts/products.csv from new_skus.csv.")
    parser.add_argument("--data-dir", default=None, help="Optional path to competition data folder.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Output CSV path.")
    args = parser.parse_args(argv)

    try:
        out_path = write_products_csv(data_dir=args.data_dir, output_path=args.output)
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        print(f"ERROR: could not write products.csv: {exc}", file=sys.stderr)
        return 1
    print(f"products       : wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
