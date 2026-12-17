# Demo SKUs: Normal vs. Unusual Comparison

Computed on `pack/data/` (`150` new SKUs vs `1,050` eligible full-launch history SKUs) with `submission/R4_predictions.csv` (`range width included`).

---

## 1. Normal SKU — `SKU-LPX0Y5FT` (Rank 150 / 150, `unsure_score = 4.31`)

### Attributes
- **`sku_id`**: `SKU-LPX0Y5FT`
- **`sku_name`**: `Saffron Stride Men's Embellished Leather Ethnic Sandals - Tan`
- **`category`**: `footwear`
- **`sub_category`**: `ethnic_footwear`
- **`colour`**: `Tan`
- **`material`**: `Leather`
- **`price_inr`**: `Rs. 449` (`price_band`: `value`)
- **`brand_tier`**: `private_label`
- **`launch_date`**: `2026-08-24` (`launch_month`: `8`)
- **`marketing_spend_flag`**: `0`

### 5 Nearest Neighbours (5/5 in `ethnic_footwear`)
| Neighbour SKU | Sub-Category | Distance | Colour | Price (`price_inr`) | 8-Week Actual Total |
|---|---|---:|---|---:|---:|
| `SKU-O8Q6K4CA` | `ethnic_footwear` | `0.213` | `Tan` | `Rs. 699` | `1,455` |
| `SKU-3SOBDOM7` | `ethnic_footwear` | `1.022` | `Tan` | `Rs. 699` | `1,691` |
| `SKU-CGVV8YM9` | `ethnic_footwear` | `1.378` | `Tan` | `Rs. 549` | `2,198` |
| `SKU-W9MUI4GO` | `ethnic_footwear` | `1.414` | `Off White` | `Rs. 449` | `2,133` |
| `SKU-LC25I49H` | `ethnic_footwear` | `1.541` | `Brown` | `Rs. 599` | `1,741` |

### Uncertainty Score & Reasons
- **Total `unsure_score`**: `4.31` / `100` (rank `150` of `150`)
- **Four components** (`0..1`):
  - `distance`: `0.0181` (weight `0.25`)
  - `disagreement`: `0.0390` (weight `0.25`)
  - `range_width`: `0.0961` (weight `0.30`)
  - `unseen`: `0.0000` (weight `0.20`)
- **Two plain-English reasons**:
  1. `Its closest past product is nearer than 98.2% of past launches (distance 0.21)`
  2. `The 5 similar products sold between 1,455 and 2,198 units in 8 weeks, a tight spread`

### 8-Week Forecast Totals (`submission/R4_predictions.csv`)
- **`p10` total**: `1,145.17` units
- **`p50` total**: `1,928.25` units
- **`p90` total**: `3,428.23` units
- **Range comparison**: 8-week range is `2,283.06` units (`1.1840` relative to `p50`); `82` of `150` new SKUs (`54.7%`) have a larger raw range (so in raw units **the range is typical**), while `145` of `150` (`96.7%`) have a larger range relative to `p50`.

---

## 2. Unusual SKU — `SKU-SJ42WI8J` (Rank 8 / 150, `unsure_score = 57.52`)

### Attributes
- **`sku_id`**: `SKU-SJ42WI8J`
- **`sku_name`**: `Trelino Tencel Lyocell Floral Print King Bedsheet with 2 Pillow Covers - Multicolour`
- **`category`**: `home_textiles`
- **`sub_category`**: `bedsheets`
- **`colour`**: `Multicolour`
- **`material`**: `Tencel Lyocell` *(never sold in history)*
- **`price_inr`**: `Rs. 4,799` (`price_band`: `premium`)
- **`brand_tier`**: `national_brand`
- **`launch_date`**: `2026-08-17` (`launch_month`: `8`)
- **`marketing_spend_flag`**: `1`

### 5 Nearest Neighbours (5/5 in `bedsheets`)
| Neighbour SKU | Sub-Category | Distance | Colour | Price (`price_inr`) | 8-Week Actual Total |
|---|---|---:|---|---:|---:|
| `SKU-297RAMPD` | `bedsheets` | `1.687` | `White` | `Rs. 4,999` | `703` |
| `SKU-BWPG6O7F` | `bedsheets` | `1.720` | `white` | `Rs. 3,899` | `437` |
| `SKU-6XU4OVH9` | `bedsheets` | `1.748` | `White` | `Rs. 4,199` | `850` |
| `SKU-KTRJ2U0N` | `bedsheets` | `1.788` | `Multicolour` | `Rs. 3,599` | `1,783` |
| `SKU-B7ZJJNKU` | `bedsheets` | `1.826` | `Sky Blue` | `Rs. 4,699` | `1,347` |

### Uncertainty Score & Reasons
- **Total `unsure_score`**: `57.52` / `100` (rank `8` of `150`)
- **Four components** (`0..1`):
  - `distance`: `0.8819` (weight `0.25`)
  - `disagreement`: `0.7333` (weight `0.25`)
  - `range_width`: `0.2380` (weight `0.30`)
  - `unseen`: `0.5000` (weight `0.20`)
- **Two plain-English reasons**:
  1. `Its closest past product is further away than 88% of past launches`
  2. `The material Tencel Lyocell has never been sold before`

### 8-Week Forecast Totals (`submission/R4_predictions.csv`)
- **`p10` total**: `481.51` units
- **`p50` total**: `951.55` units
- **`p90` total**: `1,844.77` units
