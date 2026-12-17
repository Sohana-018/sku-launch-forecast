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

## Setup

Use **Python 3.13**. From the repo root, create and activate a virtual environment, then install the requirements:

```bash
# Windows (PowerShell)
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1

# Mac / Linux
python3.13 -m venv .venv
source .venv/bin/activate

pip install -r FULL_CODE/requirements.txt
```

Unzip the organisers' pack and put it at the repo root as `pack/`, so that `pack/data/*.csv` and `pack/evaluate.py` exist. Do not create a `data/` folder.

Rough timings: tests about 7 minutes, a full run about 3 minutes, `--from-artifacts` about 12 seconds.

---

## Data Setup

Paths below are relative to the repository root (the folder that holds `FULL_CODE/`), not to `FULL_CODE/`. The simplest setup is to put the organisers' pack at `pack/` in the repo root (`pack/data/*.csv` and `pack/evaluate.py`); both are gitignored. Each script looks for the data in this order:

| Script | Where it looks for the pack data, in order |
| :--- | :--- |
| `run.py`, `write_metrics_final.py`, `write_least_confident.py`, `write_buy_explanations.py` | `--data-dir`, then the folder in `R4_DATA`, then `data/`, then `pack/data/`. A folder is used only if it holds all four input CSVs (everything below except `dev_truth.csv`). `dev_truth.csv` is read from the same folder for the dev holdout and `metrics_final.json`. |
| `app.py` | The folder in `R4_DATA`, then `data/` (if it holds `new_skus.csv` or `dev_truth.csv`), then `pack/data/` (if it holds `new_skus.csv`). With none of these, it shows the committed CSVs. No `--data-dir`. |
| `uncertainty.py` (run on its own) | `data/`, then `pack/data/`, then `FULL_CODE/data/`. It ignores `R4_DATA` and has no `--data-dir`. `run.py` passes it the data directly, so this matters only when it is run by itself. |
| `compare_models.py` | `pack/data/dev_truth.csv`, or the file given with `--truth`. |

`run.py` and `validate_submission.py` look for the organisers' evaluator at `pack/evaluate.py`; pass `--evaluate-script` to `run.py` if it is elsewhere.

Expected CSVs:

- `sku_attributes_history.csv`
- `weekly_sales_history.csv`
- `new_skus.csv`
- `holiday_calendar.csv`
- `dev_truth.csv`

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

A full run rewrites the files in FULL_CODE/artifacts/ with a new run id and timestamp; the predictions and the submission stay identical. Use --from-artifacts to reproduce the submission without changing any committed file.

This finds the pack data through `R4_DATA`, `data/` or `pack/data/` in the repo root, and the evaluator at `pack/evaluate.py` (see Data Setup). If they are elsewhere, point to them explicitly:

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
- **Score against `pack/data/dev_truth.csv`** (add `--truth <path>/dev_truth.csv` if the pack is elsewhere):
  ```bash
  python compare_models.py ../submission/R4_predictions.csv
  ```

---

## Interactive Demo App & Notebook

`forecast.ipynb` is a synthetic method demo on `tests/fixtures/sample_sales.csv`; the submitted results come from `run.py`, and `app.py` reads the pack data or the committed CSVs.

Launch the Streamlit dashboard from inside `FULL_CODE/`:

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
| **WAPE** | **41.0%** |
| **P10–P90 Coverage** | **78.9%** |
| **Primary Score** | **0.6747** |
