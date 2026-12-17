# Five Worst Held-Out Dev SKUs (`metrics_final.json`)

Source: `FULL_CODE/artifacts/metrics_final.json` (`five_worst_dev_skus`), `FULL_CODE/artifacts/R4_dev_predictions.csv`, and `pack/data/` (`sku_attributes_history.csv`, `weekly_sales_history.csv`, `dev_truth.csv`), using final-mode similarity on history launched before `2025-07-07` only (`712` eligible SKUs with full 8-week curves; `LOO` 75th-percentile nearest distance = `1.626`).

| Rank | SKU ID | Sub-Category | Colour | Material | Price Band | Nearest Dist (Pct) | 5-NN Disagreement (`std/mean`, Range) | Unseen Attribute | Predicted 8-Wk Total (`P10`–`P90`) | Actual 8-Wk Total | Abs Error |
|---:|---|---|---|---|---|---:|---|---|---|---|---:|
| 1 | `SKU-1SANU9U1` | `t_shirts` | `Lavender` | `Cotton Blend` | `value` | `1.428` (53.5%) | `0.447` (`5,620`–`15,054` units) | None | `7,677.4` (`3,391.0`–`14,498.1`) | `17,120` | `9,442.6` |
| 2 | `SKU-C4U0DCF2` | `jeans` | `Dark Wash Blue` | `Stretch Denim` | `value` | `1.446` (55.8%) | `0.160` (`3,330`–`5,438` units) | None | `4,842.4` (`2,390.5`–`8,885.0`) | `12,137` | `7,294.6` |
| 3 | `SKU-3ZA1ILA7` | `jeans` | `Dark Wash Blue` | `Stretch Denim` | `value` | `1.550` (67.6%) | `0.159` (`3,330`–`5,299` units) | None | `4,454.8` (`2,327.5`–`7,144.9`) | `9,296` | `4,841.2` |
| 4 | `SKU-MRFVUXN6` | `t_shirts` | `Lavender` | `Cotton` | `value` | `0.979` (16.9%) | `0.345` (`5,762`–`18,002` units) | None | `9,508.9` (`3,598.0`–`18,197.1`) | `5,232` | `4,276.9` |
| 5 | `SKU-7SZ7AZCA` | `bedsheets` | `Multicolour` | `Polycotton` | `mid` | `1.284` (41.4%) | `0.307` (`1,907`–`3,989` units) | None | `2,408.5` (`1,272.8`–`4,826.0`) | `6,555` | `4,146.5` |

## Plain-English Notes on Each Miss

1. **`SKU-1SANU9U1`** (`t_shirts`, `value`, `Rs. 449`, launched `2025-09-15`): Neighbours sold very differently (`5,620` to `15,054` units, pulling the weighted neighbour total to `9,357`), and actual festive-window demand (`17,120`, peaking at `3,884` in week 3) exceeded every similar past SKU.
2. **`SKU-C4U0DCF2`** (`jeans`, `value`, `Rs. 899`, launched `2025-09-22`): Cause unknown from attributes and neighbours alone — all 5 closest past jeans sold tightly around `3,330`–`5,438` units, yet actual sales reached `12,137` (`2.5x` forecast).
3. **`SKU-3ZA1ILA7`** (`jeans`, `value`, `Rs. 699`, launched `2025-09-01`): Cause unknown from attributes alone — its 5 closest past jeans sold `3,330`–`5,299` units (with 4 of 5 priced higher at `Rs. 949`–`1,049`), while actual sales surged in weeks 5–8 (`1,437`–`1,967`/wk) to `9,296` total.
4. **`SKU-MRFVUXN6`** (`t_shirts`, `value`, `Rs. 499`, launched `2025-09-01`): Neighbours sold very differently (`5,762` to `18,002` units, weighted `11,873`), pushing the `P50` forecast to `9,508.9` (`Rs. 499` vs `Rs. 299`–`449` neighbours), whereas actual sales stayed at `5,232` (still inside `[P10, P90]` every week).
5. **`SKU-7SZ7AZCA`** (`bedsheets`, `mid`, `Rs. 1,099`, `premium_brand`, launched `2025-09-29`): Cause unknown beyond price differences — all 5 closest bedsheets sold `1,907`–`3,989` units (with 4 of 5 priced higher at `Rs. 1,499`–`2,399`), while this SKU sold `6,555` units (`2.7x` forecast, above `P90` in all 8 weeks).
