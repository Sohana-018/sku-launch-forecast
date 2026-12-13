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

**Unsure / abbreviated / spelling pairs — TO AGREE ON MONDAY:**
- `'Silver'` (5, all `ethnic_footwear`, `sku_name` ends `- Silver`) vs `'Steel Silver'` (45, `cookware`/`dinnerware`, `sku_name` ends `- Steel Silver`) — **TO AGREE ON MONDAY** (evidence suggests keeping separate)
- `'Baby Pink'` (1, `sku_name` ends `- Pastel Pink`) → `'Pastel Pink'` — **TO AGREE ON MONDAY**
- `'Charcoal'` (3, `sku_name` ends `- Charcoal Grey`) → `'Charcoal Grey'` — **TO AGREE ON MONDAY**
- `'Mustard'` (1, `sku_name` ends `- Mustard Yellow`) → `'Mustard Yellow'` — **TO AGREE ON MONDAY**
- `'Navy'` (1, `sku_name` ends `- Navy Blue`) → `'Navy Blue'` — **TO AGREE ON MONDAY**
- `'Multi'` (2, `sku_name` ends `- Multicolour`) → `'Multicolour'` — **TO AGREE ON MONDAY**
- `'Gray'` (5, `sku_name` ends `- Grey`) → `'Grey'` — **TO AGREE ON MONDAY**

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

## 7. Open Questions for Monday 10:00

- **Proposed signature (**UNVERIFIED** — team API not yet agreed):**
  `features(sku, encoder, mode)`
  - Need to agree on exact input types (`sku`: dict / `pd.Series` vs `DataFrame` row; `encoder`: fitted preprocessor/encoder state; `mode`: e.g. `"similarity"` / `"tabular"` / `"train"` / `"infer"` — **UNVERIFIED**) and return type/shape (e.g. 1D `np.ndarray` vs feature `dict` — **UNVERIFIED**).
- **Verified attributes available in `sku_attributes_history.csv` / `new_skus.csv` for `features(...)`:**
  - `category`, `sub_category`, `colour` (canonicalised), `material` (with `"unknown"` for blanks), `price_inr`, `price_band`, `brand_tier`, `launch_month`, `marketing_spend_flag`, `launch_date` (to join `holiday_calendar.csv` features for weeks 1–8), `sku_name` (optional text/brand/fit extraction — **UNVERIFIED** whether used).
  - Do **not** include `discontinued_date` (absent from `new_skus.csv`) or `sku_id` (random ID with no meaning).
- **Colour decisions needed on Monday:** confirm each **TO AGREE ON MONDAY** mapping in Section 3 (especially `Silver` vs `Steel Silver`).
- **Unseen value handling (**UNVERIFIED**):** agree how similarity/encoding maps the 4 unseen colours (`Lilac`, `Neon Green`, `Teal`, `Terracotta`) and 5 unseen materials (`Bamboo Blend`, `Recycled Nylon`, `Recycled PET Knit`, `Tencel Lyocell`, `Velvet`) — e.g. fallback/OOV bucket, text/material embeddings, or hierarchical fallback to `sub_category` + `price_band`.
