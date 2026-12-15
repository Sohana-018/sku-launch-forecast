# sku-launch-forecast

Forecasting the first 8 weeks of demand for a **brand-new retail product** (cold start: no
sales history), using only its attributes and the launch curves of similar past products.

Built for ZENITH '26, problem RT-04 (cold-start demand forecasting).

## Problem

A retailer launches new products every season. Before a launch we must decide how many units
to buy, but the product has no sales history. Buy too little and we stock out (lost margin);
buy too much and we clear the leftover at markdown (loss).

## Approach

Given only the new product's attributes (category, price band, brand tier, launch month,
marketing flag):

1. **Similarity finder** - encode attributes as numbers and find the 5 closest past launches
   (category weighted highest, then price band).
2. **Blended launch curve** - average those launches' week 1-8 sales, closer ones counting
   more, to get a base forecast.
3. **Quantile model band (with leave-one-out analogue features)** - for each training SKU,
   compute its leave-one-out analogue blend (weeks 1-8) from its 5 nearest neighbours excluding
   itself and pass it as an input feature to three gradient-boosting models (10th / 50th / 90th
   percentile); for a new SKU, pass its 5-neighbour blend from history.
4. **Buy rule** - the newsvendor critical ratio, `stockout cost / (stockout + markdown cost)`,
   picks the point of the band to buy at, per week.
5. **Check and explain** - leave-one-out backtest WAPE across products, SKU-grouped
   cross-validation (`GroupKFold` by `sku_id`) WAPE and band coverage on unseen products with no
   leakage, and **SHAP** (`shap.TreeExplainer` on the P50 model) for the top demand drivers.
6. **Confidence-aware similarity** - scores each new SKU by the mean distance to its 5 nearest
   analogues against the 75th percentile of leave-one-out history distances (`1.20`). Above
   threshold (`low confidence`, `"closest analogue is far"`), the app and notebook fall back
   50/50 toward the category-average curve and widen the P10-P90 band by `1.3x` around P50.

## Results (sample data)

Evaluated on `data/sample_sales.csv` (64 synthetic products, 8 weeks each) with leak-free SKU-grouped cross-validation:

- **Blend leave-one-out WAPE (64 SKUs):** `21.2%`
- **Baseline SKU-grouped CV WAPE:** `13.9%` | **Band coverage:** `69.7%` (target `80%`)
- **Confidence-aware SKU-grouped CV WAPE:** `14.8%` | **Band coverage:** `69.9%` (target `80%`)
- **Normal vs. unusual SKU comparison:** `top / mid / mid / Oct / mkt=1` scores `high confidence` (`mean dist 0.63`, total buy `1,538` units); `jeans / high / value / Apr / mkt=0` scores `low confidence` (`mean dist 1.46`, `"closest analogue is far"`, total buy `687` units with wider band)

## Run the demo

An interactive app that uses the same logic as `forecast.ipynb`. Pick a category, price band,
brand tier, launch month and marketing flag, and it shows the 5 most similar past launches,
the weeks 1-8 forecast band (P10 / P50 / P90), the buy quantity per week and in total, and the
top SHAP demand drivers.

```
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 in your browser. The first load takes a few seconds while the
three quantile models train. Numbers come from the synthetic sample data in
`data/sample_sales.csv`, not the organizers' dataset.

## How to run

```
pip install -r requirements.txt
jupyter notebook forecast.ipynb
```

Run all cells top to bottom. Everything runs on the included sample data; no downloads needed.

## Files

- `app.py` - interactive Streamlit demo app
- `forecast.ipynb` - the whole pipeline, step by step, with plots
- `data/sample_sales.csv` - 64 synthetic past products (8 weeks of sales each)
- `requirements.txt` - Python packages

## Data note

`data/sample_sales.csv` is **synthetic sample data we generated to demonstrate the method**.
It is not the organizers' dataset. On real data the same code applies: replace the CSV and
the `new_sku` attributes in the notebook.
The pack's CSVs go in `data/`, and `data/` is gitignored.
