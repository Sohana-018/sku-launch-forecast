# R4 Data & Scoring Contracts

All facts below are verified from `pack/README.md`, `pack/evaluate.py`, and pandas profiling of `pack/data/*.csv`. Anything not yet agreed or outside the pack is marked **UNVERIFIED**.

---

## 1. Files and Schemas (`pack/data/`)

| File | Columns & Types | Can Be Missing (Verified Blank Counts) |
|---|---|---|
| `sku_attributes_history.csv` | `sku_id` (string), `sku_name` (string), `category` (string), `sub_category` (string), `colour` (string), `material` (string), `price_inr` (int), `price_band` (string), `brand_tier` (string), `launch_date` (date), `launch_month` (int), `marketing_spend_flag` (int), `discontinued_date` (date) | `material` (18 blanks), `discontinued_date` (310 blanks); all other columns: 0 blanks |
| `new_skus.csv` | Same 12 columns & types as `sku_attributes_history.csv`, without `discontinued_date` | None (0 blanks across all columns) |
| `weekly_sales_history.csv` | `sku_id` (string), `week_start` (date), `cluster_id` (string), `units_sold` (int) | None (0 blanks; explicit `0` rows included) |
| `store_clusters.csv` | `cluster_id` (string), `cluster_name` (string), `n_stores` (int), `city_tiers` (string), `climate_zone` (string), `region` (string), `avg_store_sqft` (int), `example_cities` (string) | None (0 blanks) |
| `holiday_calendar.csv` | `week_start` (date), `week_end` (date), `holidays_in_week` (string), `holiday_scopes` (string), `has_national_holiday` (0/1), `navratri_durga_puja_flag` (0/1), `diwali_week_flag` (0/1), `festive_sale_flag` (0/1), `eoss_sale_flag` (0/1), `wedding_season_flag` (0/1), `imd_season` (string) | `holidays_in_week` (139 blanks), `holiday_scopes` (139 blanks); all other columns: 0 blanks |
| `dev_truth.csv` | `sku_id` (string), `week_number` (int, 1–8), `week_start` (date), `cluster_id` (string), `actual_units` (int; numeric float in `evaluate.py`) | None (0 blanks) |

---

## 2. Data Facts

- **History SKUs**: **1,200** unique SKUs in `sku_attributes_history.csv` (`launch_date` `2022-05-09` → `2026-05-11`).
- **Weekly sales history**: **283,572** rows across **157** distinct `week_start` Mondays (`2023-07-03` → `2026-06-29`), all 1,200 SKUs.
- **Categories & sub-categories**: **4** categories (`apparel`, `footwear`, `home_textiles`, `kitchenware`); **12** sub-categories (`bedsheets`, `cookware`, `curtains`, `dinnerware`, `ethnic_footwear`, `jeans`, `kurtas`, `rainwear`, `sarees`, `sneakers`, `t_shirts`, `winterwear`).
- **Price bands & brand tiers**: **3** `price_band` values (`mid`, `premium`, `value`); **3** `brand_tier` values (`national_brand`, `premium_brand`, `private_label`); **2** `marketing_spend_flag` values (`0`, `1`).
- **Clusters**: **6** store clusters (`CL-476M`, `CL-FQ80`, `CL-NYYM`, `CL-R0N6`, `CL-RZH4`, `CL-SJTJ`).
- **New SKUs**: **150** SKUs in `new_skus.csv` (`launch_date` `2026-07-06` → `2026-09-28`; `launch_month` in `{7, 8, 9}`).
- **Dev truth**: **5,136** rows for **107** past SKUs (`week_start` `2025-07-07` → `2025-11-17`, `week_number` `1..8`, 6 clusters). Note: `dev_truth.csv` SKUs also appear in `weekly_sales_history.csv`; train only on SKUs launched before `2025-07-07` for honest dev validation.
- **Calendar**: **183** weekly rows (`2023-07-03` → `2026-12-28`).

---

## 3. Cleaning Rules

### Colour Map (`raw -> canonical`)
History has **48** distinct raw `colour` values; `new_skus.csv` has **34** (all matching `sku_name.split(" - ")[-1]`).

**Confirmed mechanical variants (case, hyphen, word order):**
- `'BLACK'` (6), `'black'` (3) → `'Black'`
- `'white'` (6) → `'White'`
- `'navy blue'` (2) → `'Navy Blue'`
- `'off white'` (3), `'Off-White'` (1) → `'Off White'`
- `'Multi-colour'` (1) → `'Multicolour'`
- `'Light Blue Wash'` (4) → `'Light Wash Blue'`

**Confirmed abbreviated / spelling variants (adopted mapping):**
- `'Baby Pink'` (1, `sku_name` ends `- Pastel Pink`) → `'Pastel Pink'`
- `'Charcoal'` (3, `sku_name` ends `- Charcoal Grey`) → `'Charcoal Grey'`
- `'Mustard'` (1, `sku_name` ends `- Mustard Yellow`) → `'Mustard Yellow'`
- `'Navy'` (1, `sku_name` ends `- Navy Blue`) → `'Navy Blue'`
- `'Multi'` (2, `sku_name` ends `- Multicolour`) → `'Multicolour'`
- `'Gray'` (5, `sku_name` ends `- Grey`) → `'Grey'`

**Kept separate / unmapped history-only colours:**
- `'Silver'` (5, all `ethnic_footwear`, `sku_name` ends `- Silver`) and `'Steel Silver'` (45, `cookware`/`dinnerware`, `sku_name` ends `- Steel Silver`) stay separate.
- History-only colours (`'Silver'` (5), `'Cream'` (9), `'Orange'` (4), `'Rust'` (4)) are real colours and are not mapped.

### Material Cleaning
- Keep blank `material` (**18** rows in `sku_attributes_history.csv`, **0** in `new_skus.csv`) as its own category `"unknown"` — do **not** drop those SKUs.

### Unseen Values in `new_skus.csv` (Never Appear in History)
- **Unseen colours** (4, 1 SKU each): `'Lilac'`, `'Neon Green'`, `'Teal'`, `'Terracotta'`
- **Unseen materials** (5, 1 SKU each, exact and case-insensitive): `'Bamboo Blend'`, `'Recycled Nylon'`, `'Recycled PET Knit'`, `'Tencel Lyocell'`, `'Velvet'`

---

## 4. Derived Fields

- **Week number**: `week_number = ((week_start - launch_date).days // 7) + 1` (week 1 = launch week). Verified exact (`% 7 == 0`) on all 5,136 `dev_truth.csv` rows and all 258,396 rows of the 1,050 history SKUs with `launch_date >= 2023-07-03` (every one of which starts at `week_number = 1`).
- **Cluster-to-national sum**: Sum `units_sold` (or `actual_units`) across all 6 `cluster_id` rows per `(sku_id, week_start)` / `(sku_id, week_number)`. Verified: all 47,262 `(sku_id, week_start)` pairs in `weekly_sales_history.csv` contain all 6 clusters, and summed `dev_truth.csv` national units match summed `weekly_sales_history.csv` on all 856 `(sku_id, week_number)` pairs.
- **Pre-history launches**: **150** SKUs in `sku_attributes_history.csv` have `launch_date < 2023-07-03`. Their first visible week (`2023-07-03`) is `week_number` **2..61** (all `> 1`), so their first visible row must **not** be treated as week 1.

---

## 5. Scoring Constants and Formulas (`pack/evaluate.py`)

**Published constants (`pack/evaluate.py` lines 34–41):**
- `W_WAPE = 0.60`, `W_COVERAGE = 0.25`, `W_INTERVAL = 0.15`
- `TARGET_COVERAGE = 0.80`
- `ALPHA = 0.20` (so `2.0 / ALPHA = 10.0`)
- `K_INTERVAL = 4.0`
- `HORIZON = 8`
- `TOL = 1e-6`

**Formulas on national weekly `y = actual_units` (`pack/evaluate.py` lines 152–177):**
- `wape = sum(|y - p50|) / sum(y)`; `c_wape = 1.0 - min(wape, 1.0)`
- `cover = mean((y >= p10) & (y <= p90))`; `c_cov = max(0.0, 1.0 - abs(cover - 0.80) / 0.80)`
- `IS = (p90 - p10) + (2.0 / 0.20) * max(p10 - y, 0.0) + (2.0 / 0.20) * max(y - p90, 0.0)`
- `scaled_interval_score = mean(IS) / mean(y)`; `c_int = 1.0 - min(scaled_interval_score / 4.0, 1.0)`
- `primary_score = 0.60 * c_wape + 0.25 * c_cov + 0.15 * c_int`

Truth is aggregated to national by `groupby(["sku_id", "week_number"])["actual_units"].sum()` and left-joined with the submission; missing truth SKU-weeks are filled with `p10 = p50 = p90 = 0.0`, and extra submission rows are ignored.

---

## 6. Submission Format Rules

- **File**: `submission/R4_predictions.csv` (national level = sum of all 6 clusters).
- **Columns**: `sku_id, week_number, p10, p50, p90` (whitespace stripped from headers; extra columns ignored).
- **Rows**: **1,200** rows for the test submission (150 new SKUs × `week_number` `1..8`, whole numbers). Empty file or missing `sku_id` fails.
- **Uniqueness**: Each `(sku_id, week_number)` pair must appear at most once.
- **Values**: `p10`, `p50`, `p90` must be finite numbers `>= 0` (decimals allowed).
- **Ordering**: `p10 <= p50 <= p90` in every row (checked with `TOL = 1e-6`).
- **Validation command** (from repo root; or drop `pack/` if run inside `pack/`):
  ```bash
  python pack/evaluate.py --submission submission/R4_predictions.csv --check-only
  ```

---

## 7. Decisions (agreed by all four, Mon 14 Dec)

1. **Colours**: Adopt the Section 3 mapping for the six confirmed pairs (`Baby Pink` → `Pastel Pink`, `Charcoal` → `Charcoal Grey`, `Mustard` → `Mustard Yellow`, `Navy` → `Navy Blue`, `Multi` → `Multicolour`, `Gray` → `Grey`). `Silver` and `Steel Silver` stay separate. History-only colours (`Silver`, `Cream`, `Orange`, `Rust`) are real colours and are not mapped.
2. **`features(sku, encoder, mode)`**:
   - **Inputs**: `sku` is a `pandas.Series` with the 12 attribute columns (`sku_id`, `sku_name`, `category`, `sub_category`, `colour`, `material`, `price_inr`, `price_band`, `brand_tier`, `launch_date`, `launch_month`, `marketing_spend_flag`); `encoder` holds the fitted settings (ordered category lists from training history and price scaling statistics); `mode` is `"baseline"` or `"final"`.
   - **Output**: 1D `numpy` `float` vector (`dtype=float`).
   - **Vector layout — `"baseline"` mode** (7 floats, reproducing the original `features()` verbatim; `encoder` unused):
     1. `2.0 * (category == "top")` (1)
     2. `2.0 * (category == "dress")` (1)
     3. `2.0 * (category == "jeans")` (1)
     4. `1.5 * PRICE_NUM[price_band]` where `PRICE_NUM = {"low": 0, "mid": 1, "high": 2}` (1)
     5. `1.0 * BRAND_NUM[brand_tier]` where `BRAND_NUM = {"value": 0, "mid": 1, "premium": 2}` (1)
     6. `1.0 * (1 + 0.25 * cos(2 * pi * (launch_month - 10) / 12))` (1)
     7. `1.0 * marketing` (1)
   - **Vector layout — `"final"` mode** (`110` floats when fit on the 1,200 history SKUs; weights in `FINAL_WEIGHTS` in `similarity.py`):
     1. One-hot `category` (4)
     2. One-hot `sub_category` (12)
     3. One-hot `price_band` (3, enables direct `price_band` match)
     4. One-hot `brand_tier` (3)
     5. One-hot `colour` (34 canonical colours from history after `normalise_colour`; all zeros if unseen)
     6. One-hot `material` (50 from history: 49 non-blank + `"unknown"`; all zeros if unseen)
     7. Within-`sub_category` z-score scaled `price_inr` (`(price_inr - mean) / std` per `sub_category` from `encoder`) (1)
     8. Cyclical `launch_month` (2): `[sin(2*pi*launch_month/12), cos(2*pi*launch_month/12)]`
     9. `marketing_spend_flag` (1, `0.0` or `1.0`)
   - **Final-mode neighbour weights**: `1 / (distance + 0.25)`, normalised to sum to 1.
   - In final mode, `find_neighbours`, `confidence_threshold` and `analogue_blends` require `pool_sku_ids` (one `sku_id` per pool row); ties on distance are broken by `sku_id` ascending. Baseline mode does not need it.
3. **Launch month in `"final"` mode**: Encoded as `sin(2*pi*month/12)` and `cos(2*pi*month/12)`.
4. **Price in `"final"` mode**: `price_inr` scaled within `sub_category`, plus a `price_band` match (one-hot block).
5. **Unseen colour or material**: Produces no match on that attribute (all-zero one-hot slice for that attribute) and lowers the SKU's confidence score. Blank `material` becomes `"unknown"` (which has its own slot in `encoder`'s material list).
6. **Gates**: Each person posts `"merged, seven numbers print"` in the team chat.

---

## 8. `decision.py` and `explain.py`

- **`decision.py`** (`CRITICAL_RATIO = CU / (CU + CO)`):
  - `buy_from_band(low, high, ratio=CRITICAL_RATIO) -> np.ndarray`: takes 1D arrays `low` (P10) and `high` (P90) and returns rounded integer weekly buy quantities (`round(low + ratio * (high - low))`).
  - `total_buy(low, high, ratio=CRITICAL_RATIO) -> int`: takes plain numpy arrays `low` and `high` of any length and returns the summed integer total buy across the horizon.
- **`explain.py`** (`PLAIN_NAMES`, `plain_names(series)`):
  - `drivers(p50_model, X_new, columns, top_n=TOP_N_DRIVERS) -> pd.Series`: computes mean SHAP values for `p50_model` over `X_new` via `shap.TreeExplainer`, sorted by absolute value descending and truncated to `top_n`.
- **`uncertainty.py`**:
  - `naive_order(category, price_band) = average 8-week total units (national, 6 clusters summed) of past SKUs in the same category and price_band, history only, SKUs with fully visible first 8 weeks only; fewer than 3 SKUs falls back to the category average.`

---

## 9. v2 contracts: judge feedback build (agreed by all four, Fri 18 Dec, 6:45 PM)

Every function below exists from Phase 0 as a stub with this exact signature and return shape.
A signature changes only at a stand-up with all four, and the change is written here the same hour.

**Protected numbers (Phase 0):** primary score 0.6747 on the 107 dev SKUs; all tests passing;
`submission/R4_predictions.csv` SHA-256 = `69e8cd66b2d9a4b91745a491329134c5681359e2831e17cd5d469d1e499fdc44`.

### 9.1 The product record

One new product is a `dict` with the same keys as a row of `new_skus.csv`:

| Key | Type | Notes |
|---|---|---|
| `sku_id` | str | Optional; `predict_one` uses `"NEW-0001"` if missing |
| `sku_name` | str | Optional, display only |
| `category`, `sub_category` | str | Lower-case values as in the pack, e.g. `"apparel"`, `"t_shirts"` |
| `colour`, `material` | str | Any string; unseen values are allowed and produce a warning |
| `price_inr` | int | Rupees |
| `price_band` | str | `"value"`, `"mid"` or `"premium"`; the form fills it with `catalog.price_band_for()` |
| `brand_tier` | str | `"private_label"`, `"national_brand"` or `"premium_brand"` |
| `launch_date` | str | A Monday, `"YYYY-MM-DD"`, inside `catalog.launch_window()` |
| `launch_month` | int | 1–12, derived from `launch_date` |
| `marketing_spend_flag` | int | 0 or 1 |

### 9.2 Functions

| Function | File, owner | Returns |
|---|---|---|
| `get_options()` | `catalog.py`, A | `{category: {sub_category: {"colours": [...], "materials": [...], "price": {"min", "typical_low", "typical_high", "max"}}}}` |
| `price_band_for(sub_category, price_inr)` | `catalog.py`, A | `"value"`, `"mid"` or `"premium"` |
| `launch_window()` | `catalog.py`, A | `(first_monday, last_monday)` as `datetime.date`; all 8 weeks fit in the calendar |
| `validate_product(product)` | `catalog.py`, A | `(clean_product: dict, warnings: list[str])`; raises `ValueError` only for missing required keys |
| `week_flags(week_start)` | `holiday_effects.py`, A | `{"flags": {flag_name: 0 or 1}, "holidays": [plain names]}` |
| `lift_table()` | `holiday_effects.py`, A | DataFrame: `flag`, `label`, `lift`, `min_lift`, `max_lift`, `n_subcategories`, `n_flagged_weeks` (1.36 = +36%) |
| `lift_by_subcategory(flag)` | `holiday_effects.py`, A | DataFrame: `sub_category`, `lift` |
| `render_holiday_tab()` | `ui_holidays.py`, A | Draws the Holiday impact tab; returns `None` |
| `neighbours_for(product_row, bundle)` | `similarity.py`, B | list of 5 dicts: `sku_id`, `sku_name`, `distance`, `units_8wk` |
| `score_one(product_row, prediction, bundle)` | `uncertainty.py`, B | `{"score": 0–100 float, "level": "High"/"Medium"/"Low", "reasons": [2 str]}` |
| `render_new_product_tab()` | `ui_new_product.py`, B | Draws the New product tab; returns `None` |
| `predict_one(product, use_holidays=None)` | `predict.py`, C | The result dict in 9.3; `use_holidays=None` means "use `config.USE_HOLIDAY_FEATURES`" |
| `driver_units(bundle, feature_rows)` | `explain.py`, D | DataFrame: `feature`, `label`, `units` (summed over the 8 weeks, sorted by absolute units) |
| `explain_text(result)` | `explain.py`, D | `{"headline", "range", "reasons": [2–3 str], "confidence", "buy", "holiday"}`; `holiday` may be `""` |
| `card()`, `metric_row()`, `statement_block()` | `ui_theme.py`, D | Streamlit helpers; return `None` |

### 9.3 What `predict_one` returns

```python
{
    "product":    dict,                      # the cleaned product record
    "weeks":      [                          # exactly 8, week 1 first
        {"week": 1, "week_start": "2026-10-12", "p10": float, "p50": float, "p90": float,
         "holidays": ["Diwali week"], "holiday_units": float},   # holiday_units may be 0.0
    ],
    "total":      {"p10": float, "p50": float, "p90": float},    # 8-week sums
    "buy":        {"qty": int, "ratio": float, "low_conf": bool},
    "neighbours": [ ...5 dicts from neighbours_for... ],
    "confidence": { ...dict from score_one... },
    "drivers":    [{"feature": str, "label": str, "units": float}, ...],  # top 5
    "warnings":   [str, ...],
    "holiday_source": "model" or "average lift",                   # how holiday_units was computed
}
```

Rules: `0 <= p10 <= p50 <= p90` every week; no NaN or inf; `buy.qty` is a whole number.

### 9.4 Switch

`config.USE_HOLIDAY_FEATURES = False` until the Gate 2 decision. Only C changes how it is used
(through `run.py` arguments); only A edits `config.py`.

### 9.5 Clarifications (no signature changes)

- `score_one(product_row, prediction, bundle)`: `prediction` is a dict with `weeks`, `total`, `is_low_conf`, `has_unseen` and `mean_dist` for that one product, taken from `predict_with_details()`.
- `driver_units(bundle, feature_rows)`: `feature_rows` is the model's 8-row feature table for one product, with columns equal to `bundle["feature_columns"]`.

### 9.6 Gate 2 decision (Sat 19 Dec)

The holiday-features model was not built in time, so the experiment was not run. The model and submission stay frozen (USE_HOLIDAY_FEATURES = False). predict_one reports holiday_units = P50 x (lift - 1) from holiday_effects average lifts (sub-category lift when available, else overall; largest lift when several holidays share a week), as an explanation only. It is not added to P10/P50/P90.
