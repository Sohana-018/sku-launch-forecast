# Web vs Streamlit Parity Checklist

Every `[x]` row below was verified side by side against the running Streamlit reference (`FULL_CODE/app.py`) and the React web app (`web/`) using the committed artifacts (`FULL_CODE/artifacts/summary.csv`, `FULL_CODE/artifacts/products.csv`, `FULL_CODE/buy.csv`, `FULL_CODE/least_confident_10.csv`, `FULL_CODE/explanations.csv`, `FULL_CODE/artifacts/metrics_final.json`, `FULL_CODE/artifacts/holiday_weeks.csv`, and `submission/R4_predictions.csv`).

## Exact commands to run both apps

- **Streamlit reference** (from repo root, with `pack/data/` resolved automatically):
  `.\.venv\Scripts\streamlit.exe run FULL_CODE/app.py --server.headless true --server.port 8501`
- **React web app** (from repo root):
  `cd web && npm run build && npx vite preview --port 4173 --strictPort`
- **Optional live single-SKU API** (required only for live Create-mode inference on `/new`, not started during this static parity pass):
  `.\.venv\Scripts\python.exe FULL_CODE/api.py`

## Headline & Overview (`/overview`)

| Checked | Item | Expected | Note (`app.py` vs React `web/`) |
| :---: | :--- | :--- | :--- |
| [x] | Product count | 150 | `150` in `app.py` `_headline_metrics` (`Products forecast: 150 of 150 in total`) and `/overview` (`HeroBand` `150 SKUs` / `FilterBar` `Showing 150 of 150`). |
| [x] | Headline expected 8-week units | 336,155 (`336155.49`) | `336,155` in `app.py` `_headline_metrics` (`Expected 8-week units`) and `/overview` (`we expect to sell`: `336,155`). |
| [x] | Headline recommended buy units | 414,799 | `414,799` in `app.py` `_headline_metrics` (`Recommended buy`) and `/overview` (`order this many`: `414,799`). |
| [x] | Products needing a closer look | 33 | `33` in `app.py` `_headline_metrics` (`Products needing a closer look`) and `/overview` (`need a closer look`: `33`). |

## 10 Least-Confident Products (`/overview`)

| Checked | SKU | Expected (`least_confident_10.csv`) | Buy (`buy.csv`) | Note (`app.py` vs React `web/`) |
| :---: | :--- | :---: | :---: | :--- |
| [x] | `SKU-1WHGLZHB` | 440 | 543 | `app.py` `_render_overview_tab` (`lc_view`) and React `ReviewQueue`: score `75.9`, expected `440`, buy `543`, `reason_1`/`reason_2` match `least_confident_10.csv`. |
| [x] | `SKU-636N4OMX` | 317 | 391 | `app.py` `_render_overview_tab` (`lc_view`) and React `ReviewQueue`: score `75.2`, expected `317`, buy `391`, `reason_1`/`reason_2` match `least_confident_10.csv`. |
| [x] | `SKU-2Y8X9UPH` | 2,550 | 3,146 | `app.py` `_render_overview_tab` (`lc_view`) and React `ReviewQueue`: score `72.2`, expected `2,550`, buy `3,146`, `reason_1`/`reason_2` match `least_confident_10.csv`. |
| [x] | `SKU-3S91YGFT` | 2,216 | 2,737 | `app.py` `_render_overview_tab` (`lc_view`) and React `ReviewQueue`: score `70.8`, expected `2,216`, buy `2,737`, `reason_1`/`reason_2` match `least_confident_10.csv`. |
| [x] | `SKU-KMKPW9BF` | 1,005 | 1,241 | `app.py` `_render_overview_tab` (`lc_view`) and React `ReviewQueue`: score `68.2`, expected `1,005`, buy `1,241`, `reason_1`/`reason_2` match `least_confident_10.csv`. |
| [x] | `SKU-TINJY2BD` | 446 | 550 | `app.py` `_render_overview_tab` (`lc_view`) and React `ReviewQueue`: score `68.1`, expected `446`, buy `550`, `reason_1`/`reason_2` match `least_confident_10.csv`. |
| [x] | `SKU-3EQNDGTF` | 2,089 | 2,580 | `app.py` `_render_overview_tab` (`lc_view`) and React `ReviewQueue`: score `66.6`, expected `2,089`, buy `2,580`, `reason_1`/`reason_2` match `least_confident_10.csv`. |
| [x] | `SKU-BS6NJFMY` | 724 | 895 | `app.py` `_render_overview_tab` (`lc_view`) and React `ReviewQueue`: score `65.7`, expected `724`, buy `895`, `reason_1`/`reason_2` match `least_confident_10.csv`. |
| [x] | `SKU-8YOMBJFK` | 660 | 815 | `app.py` `_render_overview_tab` (`lc_view`) and React `ReviewQueue`: score `64.3`, expected `660`, buy `815`, `reason_1`/`reason_2` match `least_confident_10.csv`. |
| [x] | `SKU-UMD4TEY0` | 737 | 910 | `app.py` `_render_overview_tab` (`lc_view`) and React `ReviewQueue`: score `62.4`, expected `737`, buy `910`, `reason_1`/`reason_2` match `least_confident_10.csv`. |

## Category Totals (`/overview`)

| Checked | Category | Expected units | Recommended buy | Note (`app.py` vs React `web/`) |
| :---: | :--- | :---: | :---: | :--- |
| [x] | `apparel` | 235,799 | 290,957 | `app.py` `_render_overview_tab` (`cat_df`, `235,798.80` / `290,957`, `82` SKUs) matches `/overview?category=apparel` (`235,799` / `290,957`). |
| [x] | `home_textiles` | 39,034 | 48,171 | `app.py` `_render_overview_tab` (`cat_df` `home textiles`, `39,033.57` / `48,171`, `22` SKUs) matches `/overview?category=home_textiles` (`39,034` / `48,171`). |
| [x] | `footwear` | 34,847 | 43,000 | `app.py` `_render_overview_tab` (`cat_df`, `34,847.07` / `43,000`, `24` SKUs) matches `/overview?category=footwear` (`34,847` / `43,000`). |
| [x] | `kitchenware` | 26,476 | 32,671 | `app.py` `_render_overview_tab` (`cat_df`, `26,476.04` / `32,671`, `22` SKUs) matches `/overview?category=kitchenware` (`26,476` / `32,671`). |

### Sub-category Totals (reference, 12 sub-categories in pack)

Neither `app.py` (`_render_overview_tab` groups by `category` only) nor React `/overview` renders a sub-category totals view or sub-category filter, so these 12 reference rows remain unticked and cannot be compared side by side in the UI.

| Checked | Sub-category | Expected units | Recommended buy | Note |
| :---: | :--- | :---: | :---: | :--- |
| [ ] | `t_shirts` | 68,166 | 84,114 | Cannot compare in UI: neither `app.py` `_render_overview_tab` nor React `/overview` renders sub-category totals. |
| [ ] | `kurtas` | 66,305 | 81,813 | Cannot compare in UI: neither `app.py` `_render_overview_tab` nor React `/overview` renders sub-category totals. |
| [ ] | `jeans` | 38,663 | 47,703 | Cannot compare in UI: neither `app.py` `_render_overview_tab` nor React `/overview` renders sub-category totals. |
| [ ] | `bedsheets` | 29,272 | 36,125 | Cannot compare in UI: neither `app.py` `_render_overview_tab` nor React `/overview` renders sub-category totals. |
| [ ] | `rainwear` | 25,928 | 31,996 | Cannot compare in UI: neither `app.py` `_render_overview_tab` nor React `/overview` renders sub-category totals. |
| [ ] | `sarees` | 20,701 | 25,547 | Cannot compare in UI: neither `app.py` `_render_overview_tab` nor React `/overview` renders sub-category totals. |
| [ ] | `sneakers` | 20,188 | 24,915 | Cannot compare in UI: neither `app.py` `_render_overview_tab` nor React `/overview` renders sub-category totals. |
| [ ] | `winterwear` | 16,035 | 19,784 | Cannot compare in UI: neither `app.py` `_render_overview_tab` nor React `/overview` renders sub-category totals. |
| [ ] | `ethnic_footwear` | 14,659 | 18,085 | Cannot compare in UI: neither `app.py` `_render_overview_tab` nor React `/overview` renders sub-category totals. |
| [ ] | `cookware` | 14,236 | 17,567 | Cannot compare in UI: neither `app.py` `_render_overview_tab` nor React `/overview` renders sub-category totals. |
| [ ] | `dinnerware` | 12,240 | 15,104 | Cannot compare in UI: neither `app.py` `_render_overview_tab` nor React `/overview` renders sub-category totals. |
| [ ] | `curtains` | 9,762 | 12,046 | Cannot compare in UI: neither `app.py` `_render_overview_tab` nor React `/overview` renders sub-category totals. |

## Product Weekly Figures — `SKU-0LNJNANY` (`/product/SKU-0LNJNANY`)

| Checked | Week | Low (`p10`) | Expected (`p50`) | High (`p90`) | Note (`app.py` vs React `web/`) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| [x] | Week 1 | 76.83 | 181.11 | 392.57 | `77` / `181` / `393` rounded; matches `app.py` `_sku_result` & `_render_product_breakdown` (`weeks_view`) and React `WeeklyChart` (`R4_predictions.csv`). |
| [x] | Week 2 | 115.93 | 254.66 | 593.06 | `116` / `255` / `593` rounded; matches `app.py` `_sku_result` & `_render_product_breakdown` (`weeks_view`) and React `WeeklyChart`. |
| [x] | Week 3 | 109.65 | 268.28 | 585.21 | `110` / `268` / `585` rounded; matches `app.py` `_sku_result` & `_render_product_breakdown` (`weeks_view`) and React `WeeklyChart`. |
| [x] | Week 4 | 89.54 | 206.11 | 416.17 | `90` / `206` / `416` rounded; matches `app.py` `_sku_result` & `_render_product_breakdown` (`weeks_view`) and React `WeeklyChart`. |
| [x] | Week 5 | 73.94 | 158.98 | 358.47 | `74` / `159` / `358` rounded; matches `app.py` `_sku_result` & `_render_product_breakdown` (`weeks_view`) and React `WeeklyChart`. |
| [x] | Week 6 | 55.72 | 130.24 | 252.55 | `56` / `130` / `253` rounded; matches `app.py` `_sku_result` & `_render_product_breakdown` (`weeks_view`) and React `WeeklyChart`. |
| [x] | Week 7 | 54.72 | 123.81 | 247.25 | `55` / `124` / `247` rounded; matches `app.py` `_sku_result` & `_render_product_breakdown` (`weeks_view`) and React `WeeklyChart`. |
| [x] | Week 8 | 42.78 | 96.17 | 209.95 | `43` / `96` / `210` rounded; matches `app.py` `_sku_result` & `_render_product_breakdown` (`weeks_view`) and React `WeeklyChart`; 8-week sum `1,419` in `WeeklyChart`. |

## Product Breakdown Parts — `SKU-0LNJNANY` (`/product/SKU-0LNJNANY`)

| Checked | Part | Units | Note (`app.py` vs React `web/`) |
| :---: | :--- | :---: | :--- |
| [x] | `analogue_blend_units` | 740.61 (`+741`) | `+741` in React `Breakdown`; `740.61` in `app.py` `_render_product_breakdown` (`explanations.csv`). |
| [x] | `base_units` | 1,067.64 (`+1,068`) | `+1,068` in React `Breakdown`; `1,067.64` in `app.py` `_render_product_breakdown` (`explanations.csv`). |
| [x] | `driver_1` (`analogue_blend`) | -312.50 (`-313`) | `-313` in React `Breakdown`; `-312.50` in `app.py` `_render_product_breakdown` (`explanations.csv`). |
| [x] | `driver_2` (`price_inr_scaled`) | -83.80 (`-84`) | `-84` in React `Breakdown`; `-83.80` in `app.py` `_render_product_breakdown` (`explanations.csv`). |
| [x] | `driver_3` (`brand_tier_private_label`) | +35.88 (`+36`) | `+36` in React `Breakdown`; `+35.88` in `app.py` `_render_product_breakdown` (`explanations.csv`). |
| [x] | `driver_4` (`sub_category_t_shirts`) | -24.18 (`-24`) | `-24` in React `Breakdown`; `-24.18` in `app.py` `_render_product_breakdown` (`explanations.csv`). |
| [x] | `driver_5` (`marketing_spend_flag`) | +24.11 (`+24`) | `+24` in React `Breakdown`; `+24.11` in `app.py` `_render_product_breakdown` (`explanations.csv`). |
| [x] | `other_drivers_units` | -28.38 (`-28`) | `-28` in React `Breakdown`; `-28.38` in `app.py` `_render_product_breakdown` (`explanations.csv`). |
| [x] | Total (`p50_total`) | 1,419.38 (`1,419`) | `1,419` in React `ProductDetail` (`we expect to sell`, `8-week expected total`, `Total across all 8 parts`); `1,419 units` in `app.py` `_render_buy_plan_tab` & `_render_product_breakdown`. |
| [x] | Recommended buy (`buy_qty`) | 1,751 (`1,750` in sentence) | `1,751` in React `ProductDetail` (`order this many`) & `BuyPlan` (`1,751`); `1,751 units` in `app.py` `_render_buy_plan_tab` metric row (`recommended`). |
| [x] | Unsure score (`summary.csv` `SKU-0LNJNANY`) | 37.3 (`37.28` in `app.py`) | `37.3` in React `ProductDetail` (`how unsure we are`) and `37.2820` (`37.3`) in `app.py` `_sku_confidence` after #68 (`UNCERTAINTY_WEIGHTS`); replaces stale `28.4` pre-#68 number. |

## Accuracy (`/accuracy`)

| Checked | Metric | Expected (`metrics_final.json`) | Note (`app.py` vs React `web/`) |
| :---: | :--- | :---: | :--- |
| [x] | Holdout WAPE (`holdout_after.wape`) | 0.4104 (`41.04%`) | `0.4104` in `app.py` `_render_accuracy` (`Forecast error`); `41.04%` in React `/accuracy` (`Dev holdout WAPE` / comparison table). |
| [x] | Holdout coverage (`holdout_after.coverage`) | 0.7886 (`78.86%`) | `78.86%` (`0.7886` in table) in `app.py` `_render_accuracy` (`Sales inside our range`); `78.86%` in React `/accuracy` (`Interval coverage`). |
| [x] | Holdout primary score (`holdout_after.primary_score`) | 0.6747 | `0.6747` in `app.py` `_render_accuracy` (`Competition score`); `0.6747` in React `/accuracy` (`Primary score`). |

## New Product (`/new`)

| Checked | Item | Expected | Note |
| :---: | :--- | :--- | :--- |
| [ ] | Live single-SKU forecast (`Create new product`) | Matches `render_new_product_tab` (`ui_new_product.py`) / `predict.predict_one()` | Cannot compare in static `vite preview`: `Live API offline` without `FULL_CODE/api.py` running locally (`Browse existing (150)` loads all 150 reference SKUs offline). |
