"""Build the SKU launch training tables, train/test split, and load new SKUs from CSVs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import DAYS_PER_WEEK, HORIZON, MIN_LAUNCH_DATE, MODE, MONTHS_PER_YEAR, SEED, TRAIN_CUTOFF

ROOT = Path(__file__).resolve().parents[1]
REPO_DATA_DIR = ROOT / "data"
REQUIRED_DATA_FILES = (
    "sku_attributes_history.csv",
    "weekly_sales_history.csv",
    "holiday_calendar.csv",
    "new_skus.csv",
)
OPTIONAL_MANIFEST_FILES = ("dev_truth.csv", "store_clusters.csv")
MANIFEST_FILES = (*REQUIRED_DATA_FILES, *OPTIONAL_MANIFEST_FILES)


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Locate the competition data directory: explicit data_dir, then R4_DATA, then ROOT/data,
    then ROOT/pack/data. Same order and errors as run.resolve_data_dir(). Raises
    FileNotFoundError naming what was missing when no complete folder is found."""
    if data_dir is not None:
        explicit = Path(data_dir)
        if not explicit.is_dir():
            raise FileNotFoundError(f"Specified data directory does not exist: {explicit}")
        missing = [name for name in REQUIRED_DATA_FILES if not (explicit / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Data directory {explicit} is missing required file(s): {missing}"
            )
        return explicit

    candidates: list[Path] = []
    env_dir = os.environ.get("R4_DATA")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([ROOT / "data", ROOT / "pack" / "data"])

    diagnostics: list[str] = []
    for candidate in candidates:
        missing = [name for name in REQUIRED_DATA_FILES if not (candidate / name).is_file()]
        if not missing:
            return candidate
        diagnostics.append(f"{candidate} (missing: {missing})")

    raise FileNotFoundError(
        "Could not locate complete competition dataset. Searched: " + "; ".join(diagnostics)
    )


def _hash_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest from raw file bytes."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def input_manifest(data_dir: Path) -> dict:
    """Return {file_name: {sha256, byte_size, rows, columns}} for the pack CSVs."""
    base = Path(data_dir)
    manifest: dict[str, dict] = {}
    for file_name in MANIFEST_FILES:
        file_path = base / file_name
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Cannot build input manifest: missing '{file_name}' in {base}."
            )
        frame = pd.read_csv(file_path, dtype=str, keep_default_na=False)
        manifest[file_name] = {
            "sha256": _hash_file_sha256(file_path),
            "byte_size": int(file_path.stat().st_size),
            "rows": int(len(frame)),
            "columns": [str(col) for col in frame.columns],
        }
    return manifest


def verify_inputs(data_dir: Path, manifest_path: Path, require_all: bool = False) -> None:
    """Verify present data_dir CSVs against manifest_path (required files must exist if require_all=True)."""
    base = Path(data_dir)
    m_path = Path(manifest_path)
    if not m_path.is_file():
        if require_all:
            raise ValueError(
                f"The input data is not the data this project was built on: input manifest not found at {m_path}."
            )
        print(f"Input manifest not found at {m_path}; skipping input verification.")
        return
    try:
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(
            f"Could not read input manifest at {m_path} ({type(exc).__name__}: {exc}); "
            "cannot verify that the input data matches the data this project was built on."
        ) from exc

    for file_name, expected in manifest.items():
        expected_hash = str(expected.get("sha256", "<unknown>"))
        file_path = base / file_name
        if not file_path.is_file():
            if require_all and file_name in REQUIRED_DATA_FILES:
                raise ValueError(
                    f"The input data is not the data this project was built on: missing '{file_name}' in {base} "
                    f"(expected sha256={expected_hash}, actual sha256=<missing>)."
                )
            continue
        actual_hash = _hash_file_sha256(file_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"The input data is not the data this project was built on: '{file_name}' hash mismatch "
                f"(expected sha256={expected_hash}, actual sha256={actual_hash})."
            )
        if "rows" in expected:
            frame = pd.read_csv(file_path, dtype=str, keep_default_na=False)
            actual_rows = int(len(frame))
            expected_rows = int(expected["rows"])
            if actual_rows != expected_rows:
                raise ValueError(
                    f"The input data is not the data this project was built on: '{file_name}' row count mismatch "
                    f"(expected rows={expected_rows}, actual rows={actual_rows}; "
                    f"expected sha256={expected_hash}, actual sha256={actual_hash})."
                )


def _default_data_dir() -> Path:
    """DATA_DIR at import: the resolved folder, else the old R4_DATA-or-data/ default so that
    importing data never fails on a machine without the pack."""
    try:
        return resolve_data_dir()
    except FileNotFoundError:
        return Path(os.environ.get("R4_DATA", REPO_DATA_DIR))


DATA_DIR = _default_data_dir()
TRAIN_OUTPUT_PATH = REPO_DATA_DIR / "train_clean.csv"

ATTR_COLS = [
    "sku_id",
    "category",
    "sub_category",
    "colour",
    "material",
    "price_inr",
    "price_band",
    "brand_tier",
    "launch_month",
    "marketing_spend_flag",
]
CURVE_COLS = ["sku_id", "week_number", "national_units"]
CALENDAR_COLS = [
    "has_national_holiday",
    "navratri_durga_puja_flag",
    "diwali_week_flag",
    "festive_sale_flag",
    "eoss_sale_flag",
    "wedding_season_flag",
    "imd_season",
]
TRAIN_COLS = [*CURVE_COLS, *ATTR_COLS[1:], *CALENDAR_COLS]
MIN_LAUNCH_TS = pd.Timestamp(MIN_LAUNCH_DATE)
SPLIT_DATE = pd.Timestamp(TRAIN_CUTOFF)


def _clean_attributes(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Strip/title-case colour and replace blank material with 'unknown'."""
    cleaned = df.copy()
    colours_before = int(cleaned["colour"].nunique())
    cleaned["colour"] = cleaned["colour"].str.strip().str.title()
    colours_after = int(cleaned["colour"].nunique())
    cleaned["material"] = cleaned["material"].fillna("").str.strip().replace("", "unknown")
    return cleaned, colours_before, colours_after


def load_holiday_calendar(
    calendar_path: str | Path = DATA_DIR / "holiday_calendar.csv",
) -> pd.DataFrame:
    """Load holiday_calendar.csv with parsed week_start dates."""
    cal = pd.read_csv(calendar_path)
    cal["week_start"] = pd.to_datetime(cal["week_start"])
    return cal[["week_start", *CALENDAR_COLS]].drop_duplicates(subset=["week_start"])


def _attach_calendar(
    skus_with_launch: pd.DataFrame,
    calendar: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Build weeks 1-8 per SKU, left-join calendar on week_start, and count unmatched rows."""
    base = skus_with_launch[["sku_id", "launch_date"]].copy()
    base["launch_date"] = pd.to_datetime(base["launch_date"])
    weeks_df = pd.DataFrame({"week_number": range(1, HORIZON + 1)})
    grid = base.merge(weeks_df, how="cross")
    grid["week_start"] = grid["launch_date"] + pd.to_timedelta(
        DAYS_PER_WEEK * (grid["week_number"] - 1), unit="D"
    )
    cal_tagged = calendar.assign(_cal_found=True)
    joined = grid.merge(cal_tagged, on="week_start", how="left")
    missing = int(joined["_cal_found"].isna().sum())
    return joined[["sku_id", "week_number", *CALENDAR_COLS]], missing


def _prepare_history(
    attrs_path: str | Path = DATA_DIR / "sku_attributes_history.csv",
    sales_path: str | Path = DATA_DIR / "weekly_sales_history.csv",
    calendar_path: str | Path = DATA_DIR / "holiday_calendar.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Load, filter, aggregate, attach holiday calendar, and clean past SKU history."""
    attrs = pd.read_csv(attrs_path)
    weekly = pd.read_csv(sales_path)
    calendar = load_holiday_calendar(calendar_path)

    attrs["launch_date"] = pd.to_datetime(attrs["launch_date"])
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])

    # Keep only past SKUs launched on or after MIN_LAUNCH_DATE.
    attrs = attrs[attrs["launch_date"] >= MIN_LAUNCH_TS].copy()

    # Join weekly sales to launch_date and compute launch week_number (1-indexed).
    merged = weekly.merge(attrs[["sku_id", "launch_date"]], on="sku_id", how="inner")
    merged["week_number"] = (merged["week_start"] - merged["launch_date"]).dt.days // DAYS_PER_WEEK + 1

    # Keep weeks 1 to HORIZON only, and sum units_sold across all clusters.
    merged = merged[merged["week_number"].between(1, HORIZON)]
    curves = (
        merged.groupby(["sku_id", "week_number"], as_index=False)["units_sold"]
        .sum()
        .rename(columns={"units_sold": "national_units"})
    )

    # Keep only SKUs that have all HORIZON weeks present.
    week_counts = curves.groupby("sku_id")["week_number"].nunique()
    valid_skus = week_counts[week_counts == HORIZON].index
    curves = (
        curves[curves["sku_id"].isin(valid_skus)]
        .sort_values(["sku_id", "week_number"])
        .reset_index(drop=True)[CURVE_COLS]
    )
    attrs = (
        attrs[attrs["sku_id"].isin(valid_skus)]
        .sort_values("sku_id")
        .reset_index(drop=True)
    )

    # Attach holiday calendar on week_start = launch_date + 7*(week_number - 1).
    hist_cal, hist_missing = _attach_calendar(attrs[["sku_id", "launch_date"]], calendar)
    curves = curves.merge(hist_cal, on=["sku_id", "week_number"], how="left")
    curves = curves[[*CURVE_COLS, *CALENDAR_COLS]].copy()

    # Clean attributes: strip and title-case colour, replace blank material with "unknown".
    launch_dates = attrs[["sku_id", "launch_date"]].copy()
    attrs, colours_before, colours_after = _clean_attributes(attrs)
    attrs = attrs[ATTR_COLS].copy()

    stats = {
        "colours_before": colours_before,
        "colours_after": colours_after,
        "hist_missing": hist_missing,
    }
    return curves, attrs, launch_dates, stats


def build_training_table(
    attrs_path: str | Path = DATA_DIR / "sku_attributes_history.csv",
    sales_path: str | Path = DATA_DIR / "weekly_sales_history.csv",
    calendar_path: str | Path = DATA_DIR / "holiday_calendar.csv",
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return cleaned (curves, attrs) for all eligible past SKUs."""
    curves, attrs, _, stats = _prepare_history(attrs_path, sales_path, calendar_path)

    if verbose:
        print(f"{attrs['sku_id'].nunique():,} SKUs")
        print(f"{len(curves):,} rows")
        print(f"{int(curves['national_units'].sum()):,} total units")
        print(f"colour values {stats['colours_before']} before cleaning, {stats['colours_after']} after")
        print(f"history SKU-weeks with no calendar row: {stats['hist_missing']:,}")

    return curves, attrs


def build_train_test_split(
    attrs_path: str | Path = DATA_DIR / "sku_attributes_history.csv",
    sales_path: str | Path = DATA_DIR / "weekly_sales_history.csv",
    calendar_path: str | Path = DATA_DIR / "holiday_calendar.csv",
    dev_truth_path: str | Path = DATA_DIR / "dev_truth.csv",
    output_path: str | Path = TRAIN_OUTPUT_PATH,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split past SKUs into pre-2025-07-07 training and dev_truth test frames, and save training CSV."""
    curves, attrs, launch_dates, _ = _prepare_history(attrs_path, sales_path, calendar_path)
    full_frame = curves.merge(attrs, on="sku_id", how="inner")[TRAIN_COLS]

    dev_truth = pd.read_csv(dev_truth_path)
    test_ids = set(dev_truth["sku_id"])
    train_ids = set(
        launch_dates.loc[
            (launch_dates["launch_date"] < SPLIT_DATE)
            & (~launch_dates["sku_id"].isin(test_ids)),
            "sku_id",
        ]
    )

    train_df = (
        full_frame[full_frame["sku_id"].isin(train_ids)]
        .sort_values(["sku_id", "week_number"])
        .reset_index(drop=True)
    )
    test_df = (
        full_frame[full_frame["sku_id"].isin(test_ids)]
        .sort_values(["sku_id", "week_number"])
        .reset_index(drop=True)
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_path, index=False)

    if verbose:
        print(f"{train_df['sku_id'].nunique():,} training SKUs with {len(train_df):,} rows")
        print(f"{test_df['sku_id'].nunique():,} test SKUs with {len(test_df):,} rows")

    return train_df, test_df


def load_new_skus(
    new_skus_path: str | Path = DATA_DIR / "new_skus.csv",
) -> pd.DataFrame:
    """Load new_skus.csv, apply history cleaning, and return ATTR_COLS without discontinued_date."""
    new_skus = pd.read_csv(new_skus_path)
    if "discontinued_date" in new_skus.columns:
        new_skus = new_skus.drop(columns=["discontinued_date"])
    new_skus, _, _ = _clean_attributes(new_skus)
    return new_skus[ATTR_COLS].copy()


def build_new_sku_weeks(
    new_skus_path: str | Path = DATA_DIR / "new_skus.csv",
    calendar_path: str | Path = DATA_DIR / "holiday_calendar.csv",
    verbose: bool = True,
) -> pd.DataFrame:
    """Build weeks 1-8 for new_skus and left-join holiday_calendar on week_start."""
    raw_new = pd.read_csv(new_skus_path)
    calendar = load_holiday_calendar(calendar_path)
    new_weeks, new_missing = _attach_calendar(raw_new[["sku_id", "launch_date"]], calendar)
    if verbose:
        print(f"new SKU-weeks with no calendar row: {new_missing:,}")
    return new_weeks


def summarize_new_skus(new_skus: pd.DataFrame, attrs: pd.DataFrame) -> None:
    """Print new SKU count, unseen attribute values, and blank material counts vs history."""
    unseen_subcats = sorted(set(new_skus["sub_category"].dropna()) - set(attrs["sub_category"].dropna()))
    unseen_tiers = sorted(set(new_skus["brand_tier"].dropna()) - set(attrs["brand_tier"].dropna()))
    unseen_colours = sorted(set(new_skus["colour"].dropna()) - set(attrs["colour"].dropna()))
    new_blanks = int((new_skus["material"] == "unknown").sum())
    hist_blanks = int((attrs["material"] == "unknown").sum())

    print(f"{len(new_skus):,} new SKUs")
    print(f"sub-categories not in history ({len(unseen_subcats)}): {unseen_subcats}")
    print(f"brand tiers not in history ({len(unseen_tiers)}): {unseen_tiers}")
    print(f"colours not in history ({len(unseen_colours)}): {unseen_colours}")
    print(f"blank materials: {new_blanks:,} in new_skus vs {hist_blanks:,} in history")


def cluster_assignments(
    attrs_df: pd.DataFrame,
    n_clusters: int = 8,
    seed: int = SEED,
) -> pd.Series:
    """Cluster SKUs deterministically on final-mode attribute vectors using scikit-learn."""
    if isinstance(n_clusters, bool) or int(n_clusters) < 2:
        raise ValueError(f"n_clusters must be at least 2 (got {n_clusters!r}); cannot form single cluster.")

    work = attrs_df.copy()
    work["sku_id"] = work["sku_id"].astype(str).str.strip()
    dedup = work.drop_duplicates("sku_id", keep="first").sort_values("sku_id").reset_index(drop=True)
    if len(dedup) < 2:
        raise ValueError("Cannot cluster fewer than 2 unique SKUs.")

    mkt_col = "marketing_spend_flag" if "marketing_spend_flag" in dedup.columns else "marketing"
    cat_cols = ["category", "sub_category", "price_band", "brand_tier"]
    cat_frame = dedup[cat_cols].fillna("").astype(str).apply(lambda col: col.str.strip())

    encoder = OneHotEncoder(sparse_output=False)
    cat_mat = encoder.fit_transform(cat_frame)

    months = pd.to_numeric(dedup["launch_month"], errors="raise").to_numpy(dtype=float)
    angles = 2.0 * np.pi * months / float(MONTHS_PER_YEAR)
    mkt_vals = pd.to_numeric(dedup[mkt_col], errors="raise").to_numpy(dtype=float)
    num_mat = np.column_stack([np.sin(angles), np.cos(angles), mkt_vals])

    X_raw = np.hstack([cat_mat, num_mat])
    n_distinct = len(np.unique(np.round(X_raw, 12), axis=0))
    if n_distinct < 2:
        raise ValueError(
            "All SKUs share identical attribute vectors (single cluster); cannot form cluster folds."
        )

    X_scaled = StandardScaler().fit_transform(X_raw)
    k_eff = min(int(n_clusters), n_distinct, len(dedup))
    km = KMeans(n_clusters=k_eff, random_state=int(seed), n_init=10)
    labels = km.fit_predict(X_scaled)
    if len(np.unique(labels)) < 2:
        raise ValueError("Clustering produced only a single cluster; cannot form cluster folds.")

    cluster_map = dict(zip(dedup["sku_id"], [int(lbl) for lbl in labels]))
    ordered_ids = work.drop_duplicates("sku_id", keep="first")["sku_id"].tolist()
    return pd.Series(
        [cluster_map[sid] for sid in ordered_ids],
        index=pd.Index(ordered_ids, name="sku_id"),
        name="cluster",
        dtype=int,
    )


if __name__ == "__main__":
    _, hist_attrs = build_training_table()
    build_train_test_split()
    new_attrs = load_new_skus()
    summarize_new_skus(new_attrs, hist_attrs)
    build_new_sku_weeks()
