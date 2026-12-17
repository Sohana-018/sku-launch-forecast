# New-SKU Launch Demand Forecast

Cold-start demand forecasting and newsvendor buy-quantity recommendation for brand-new retail SKUs over their first **8 weeks** (`HORIZON = 8`) with no prior sales history.

Given product attributes (`category`, `sub_category`, `colour`, `material`, `price_inr`, `price_band`, `brand_tier`, `launch_month`, `marketing_spend_flag`) and holiday calendar flags, the pipeline:

1. Finds the nearest historical analogue launches and builds leave-one-out / similarity-weighted curves (`similarity.py`).
2. Trains quantile Gradient Boosting models (`P10`, `P50`, `P90`) with out-of-fold conformal calibration and non-crossing enforcement (`model.py`, `calibrate.py`).
3. Measures similarity confidence (`uncertainty.py`) and applies confidence-aware interval widening and category fallback when analogues are distant.
4. Converts calibrated `P10`–`P90` bands into optimal newsvendor order quantities using the critical ratio `CU / (CU + CO)` (`decision.py`) and explains top demand drivers via SHAP (`explain.py`).

---

## Repository Structure

```text
.
├── FULL_CODE/           # Pipeline modules, Streamlit app, notebook, tests, artifacts, requirements
├── submission/          # Generated submission CSV (R4_predictions.csv)
├── .gitignore
└── README.md
```

`data/`, `pack/`, `models/`, `.env`, `.venv/`, and `node_modules/` are gitignored.

---

## Data Setup

Place the competition pack CSVs inside `data/` at the repository root (or extract the organiser bundle into `pack/` so CSVs sit in `pack/data/`):

- `sku_attributes_history.csv`
- `weekly_sales_history.csv`
- `new_skus.csv`
- `holiday_calendar.csv`
- `dev_truth.csv`
- `sample_sales.csv` (synthetic demo dataset used by `FULL_CODE/app.py` and `FULL_CODE/forecast.ipynb`)

The data loader resolves `R4_DATA` (if set), then `data/`, then `pack/data/`.

---

## Setup & Tests

Install dependencies from `FULL_CODE/requirements.txt`:

```bash
cd FULL_CODE
pip install -r requirements.txt
```

Run the test suite from inside `FULL_CODE/`:

```bash
cd FULL_CODE
python -m pytest -q
```

---

## Running the Pipeline & Regenerating the Submission

One command, run from inside `FULL_CODE/`, trains, calibrates, writes every output and checks the submission with the organisers' `evaluate.py --check-only`:

```bash
cd FULL_CODE
python run.py --mode final --require-official-check
```

It writes `../submission/R4_predictions.csv` and, in `artifacts/`: `model_bundle.joblib`, `calibration.json`, `buy_ratios.joblib`, `dev_holdout.json`, `R4_dev_predictions.csv` and `metrics_final.json`. The dev holdout trains a separate model on SKUs launched before 2025-07-07 and never changes the submission. Add `--skip-dev-holdout` to skip it (and `metrics_final.json`).

If the pack is not at `FULL_CODE/data/` or `FULL_CODE/pack/data/`, point to it and to the organisers' evaluator explicitly:

```bash
python run.py --mode final --require-official-check \
    --data-dir "<path to pack>/data" \
    --evaluate-script "<path to pack>/evaluate.py"
```

**Write the submission from the saved models only (no training, a few seconds):**

```bash
python run.py --from-artifacts --mode final --require-official-check \
    --data-dir "<path to pack>/data" \
    --evaluate-script "<path to pack>/evaluate.py"
```

This loads `artifacts/model_bundle.joblib`, `calibration.json` and `buy_ratios.joblib`, refuses to run if any is missing or they come from different runs, and writes the same `submission/R4_predictions.csv` byte for byte.

Optional commands (from inside `FULL_CODE/`):

- **Validate the submission format:**
  ```bash
  python validate_submission.py ../submission/R4_predictions.csv
  ```
- **Score against `pack/data/dev_truth.csv`:**
  ```bash
  python compare_models.py ../submission/R4_predictions.csv
  ```

---

## Interactive Demo App & Notebook

Launch the Streamlit demo from inside `FULL_CODE/` (uses synthetic `../data/sample_sales.csv` and displays analogue curves, confidence badges, `P10`–`P90` bands, SHAP drivers, and buy quantities):

```bash
cd FULL_CODE
streamlit run app.py
```

The walkthrough notebook is available at `FULL_CODE/forecast.ipynb`.

---

## Honest Holdout Results (107-SKU `dev_truth`)

Evaluated strictly on the **107-SKU holdout** (`dev_truth.csv`) with the training cutoff at `2025-07-07` (`712` training SKUs) in **final mode**:

| Metric | Value |
| :--- | :---: |
| **WAPE** | **41.1%** |
| **P10–P90 Coverage** | **78.6%** |
| **Primary Score** | **0.6740** |
