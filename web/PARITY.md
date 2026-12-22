# Web vs Streamlit Parity Checklist

Tick a row (`[x]`) **only** with both apps (`streamlit run FULL_CODE/app.py` and `web/`) open side by side and the displayed numbers equal.

> **Artifact gap to address in a separate Python change:**
> There is currently no committed `summary.csv` containing the `SummaryRow` columns
> (`sku_id`, `sku_name`, `category`, `sub_category`, `launch_date`, `p10_total`, `p50_total`, `p90_total`, `buy_qty`, `unsure_score`).
> `app.py` joins these live from `new_skus.csv` (pack data, gitignored), `submission/R4_predictions.csv`,
> `FULL_CODE/buy.csv`, and `FULL_CODE/least_confident_10.csv` / `uncertainty.unsure_score()`.
> Per project rules, the browser must not derive missing fields from the pack; add a `summary.csv` writer in the Python pipeline in its own change before wiring category totals and product names in `web/`.

## Headline & Overview (`/overview`)

| Checked | Item | Expected (from committed artifacts) | `app.py` function to match |
| :---: | :--- | :--- | :--- |
| [ ] | Product count | 150 | `_headline_metrics` |
| [ ] | Headline expected 8-week units | 336,155 (`336155.49`) | `_headline_metrics` |
| [ ] | Headline recommended buy units | 414,799 | `_headline_metrics` |
| [ ] | Products needing a closer look | 33 | `_headline_metrics` |

## 10 Least-Confident Products (`/overview`)

| Checked | SKU | Expected units (`least_confident_10.csv`) | Recommended buy (`buy.csv`) | `app.py` function to match |
| :---: | :--- | :---: | :---: | :--- |
| [ ] | `SKU-636N4OMX` | 317 | 391 | `_render_overview_tab` |
| [ ] | `SKU-1WHGLZHB` | 440 | 543 | `_render_overview_tab` |
| [ ] | `SKU-2Y8X9UPH` | 2,550 | 3,146 | `_render_overview_tab` |
| [ ] | `SKU-3S91YGFT` | 2,216 | 2,737 | `_render_overview_tab` |
| [ ] | `SKU-KMKPW9BF` | 1,005 | 1,241 | `_render_overview_tab` |
| [ ] | `SKU-3EQNDGTF` | 2,089 | 2,580 | `_render_overview_tab` |
| [ ] | `SKU-TINJY2BD` | 446 | 550 | `_render_overview_tab` |
| [ ] | `SKU-SJ42WI8J` | 952 | 1,175 | `_render_overview_tab` |
| [ ] | `SKU-BS6NJFMY` | 724 | 895 | `_render_overview_tab` |
| [ ] | `SKU-MHIBAZ81` | 1,740 | 2,148 | `_render_overview_tab` |

## Category Totals (`/overview`)

*(The pack has 4 categories; the 12 sub-categories are also listed below for reference. Both require a committed `summary.csv` from the pipeline before `web/` renders them.)*

| Checked | Category | Expected units | Recommended buy | `app.py` function to match |
| :---: | :--- | :---: | :---: | :--- |
| [ ] | `apparel` | 235,799 | 290,957 | `_render_overview_tab` |
| [ ] | `home_textiles` | 39,034 | 48,171 | `_render_overview_tab` |
| [ ] | `footwear` | 34,847 | 43,000 | `_render_overview_tab` |
| [ ] | `kitchenware` | 26,476 | 32,671 | `_render_overview_tab` |

### Sub-category Totals (reference, 12 sub-categories in pack)

| Checked | Sub-category | Expected units | Recommended buy | `app.py` function to match |
| :---: | :--- | :---: | :---: | :--- |
| [ ] | `t_shirts` | 68,166 | 84,114 | `_render_overview_tab` |
| [ ] | `kurtas` | 66,305 | 81,813 | `_render_overview_tab` |
| [ ] | `jeans` | 38,663 | 47,703 | `_render_overview_tab` |
| [ ] | `bedsheets` | 29,272 | 36,125 | `_render_overview_tab` |
| [ ] | `rainwear` | 25,928 | 31,996 | `_render_overview_tab` |
| [ ] | `sarees` | 20,701 | 25,547 | `_render_overview_tab` |
| [ ] | `sneakers` | 20,188 | 24,915 | `_render_overview_tab` |
| [ ] | `winterwear` | 16,035 | 19,784 | `_render_overview_tab` |
| [ ] | `ethnic_footwear` | 14,659 | 18,085 | `_render_overview_tab` |
| [ ] | `cookware` | 14,236 | 17,567 | `_render_overview_tab` |
| [ ] | `dinnerware` | 12,240 | 15,104 | `_render_overview_tab` |
| [ ] | `curtains` | 9,762 | 12,046 | `_render_overview_tab` |

## Product Weekly Figures — `SKU-0LNJNANY` (`/product/SKU-0LNJNANY`)

| Checked | Week | Low (`p10`) | Expected (`p50`) | High (`p90`) | `app.py` function to match |
| :---: | :---: | :---: | :---: | :---: | :--- |
| [x] | Week 1 | 76.83 | 181.11 | 392.57 | `_weekly_chart` / `_render_product_breakdown` |
| [x] | Week 2 | 115.93 | 254.66 | 593.06 | `_weekly_chart` / `_render_product_breakdown` |
| [x] | Week 3 | 109.65 | 268.28 | 585.21 | `_weekly_chart` / `_render_product_breakdown` |
| [x] | Week 4 | 89.54 | 206.11 | 416.17 | `_weekly_chart` / `_render_product_breakdown` |
| [x] | Week 5 | 73.94 | 158.98 | 358.47 | `_weekly_chart` / `_render_product_breakdown` |
| [x] | Week 6 | 55.72 | 130.24 | 252.55 | `_weekly_chart` / `_render_product_breakdown` |
| [x] | Week 7 | 54.72 | 123.81 | 247.25 | `_weekly_chart` / `_render_product_breakdown` |
| [x] | Week 8 | 42.78 | 96.17 | 209.95 | `_weekly_chart` / `_render_product_breakdown` |

## Product Breakdown Parts — `SKU-0LNJNANY` (`/product/SKU-0LNJNANY`)

| Checked | Part | Units | `app.py` function to match |
| :---: | :--- | :---: | :--- |
| [x] | `analogue_blend_units` | 740.61 | `_render_product_breakdown` |
| [x] | `base_units` | 1,067.64 | `_render_product_breakdown` |
| [x] | `driver_1` (`analogue_blend`) | -312.50 | `_render_product_breakdown` |
| [x] | `driver_2` (`price_inr_scaled`) | -83.80 | `_render_product_breakdown` |
| [x] | `driver_3` (`brand_tier_private_label`) | +35.88 | `_render_product_breakdown` |
| [x] | `driver_4` (`sub_category_t_shirts`) | -24.18 | `_render_product_breakdown` |
| [x] | `driver_5` (`marketing_spend_flag`) | +24.11 | `_render_product_breakdown` |
| [x] | `other_drivers_units` | -28.38 | `_render_product_breakdown` |
| [x] | Total (`p50_total`) | 1,419.38 | `_render_product_breakdown` |
| [x] | Recommended buy (`buy_qty`) | 1,751 (`1,750` rounded in sentence) | `_render_buy_plan_tab` |
| [x] | Unsure score (`summary.csv` `SKU-0LNJNANY`) | 28.4 | `_render_product_breakdown` (`ProductDetail`) |

## Accuracy (`/accuracy`)

| Checked | Metric | Expected (`metrics_final.json`) | `app.py` function to match |
| :---: | :--- | :---: | :--- |
| [ ] | Holdout WAPE (`holdout_after.wape`) | 0.4104 | `_render_accuracy` |
| [ ] | Holdout coverage (`holdout_after.coverage`) | 0.7886 (`78.86%`) | `_render_accuracy` |
| [ ] | Holdout primary score (`holdout_after.primary_score`) | 0.6747 | `_render_accuracy` |

## New Product (`/new`)

| Checked | Item | Expected | `app.py` / module function to match |
| :---: | :--- | :--- | :--- |
| [ ] | Route renders placeholder title and reference row count | 150 rows loaded | `render_new_product_tab` (`ui_new_product.py`) |
