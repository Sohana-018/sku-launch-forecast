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

## Results (sample data)

Evaluated on `data/sample_sales.csv` (64 synthetic products, 8 weeks each) with leak-free SKU-grouped cross-validation:

- **Blend leave-one-out WAPE (64 SKUs):** `21.2%`
- **Model WAPE (8-fold SKU-grouped CV):** `13.9%`
- **Band coverage on unseen products:** `70%` (target `80%`)

## How to run

```
pip install -r requirements.txt
jupyter notebook forecast.ipynb
```

Run all cells top to bottom. Everything runs on the included sample data; no downloads needed.

## Files

- `forecast.ipynb` - the whole pipeline, step by step, with plots
- `data/sample_sales.csv` - 64 synthetic past products (8 weeks of sales each)
- `requirements.txt` - Python packages

## Data note

`data/sample_sales.csv` is **synthetic sample data we generated to demonstrate the method**.
It is not the organizers' dataset. On real data the same code applies: replace the CSV and
the `new_sku` attributes in the notebook.
