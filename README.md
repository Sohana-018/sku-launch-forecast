# New-SKU Launch Demand Forecast

Forecasts the first 8 weeks of national demand for 150 brand-new retail products that have never been sold, with a calibrated low/middle/high range (`p10`/`p50`/`p90`) and a recommended buy quantity for each.

Built for **R4 — Demand Forecasting for the New Product With No History** (TalentAP Mega Hackathon 2026).

## Contents

1. [What it does](#1-what-it-does)
2. [How to run it](#2-how-to-run-it)
3. [How to run the tests](#3-how-to-run-the-tests)
4. [Architecture](#4-architecture)
5. [AI usage](#5-ai-usage)
6. [Pre-built code, data and licences](#6-pre-built-code-data-and-licences)
7. [Limitations and known issues](#7-limitations-and-known-issues)

---

## 1. What it does

**The problem.** A retailer launches new SKUs every season with no sales history. Over-ordering ends in markdowns; under-ordering sells out in week two. Buyers need a forecast they can trust, and an honest range around it.

**Who it is for.** Merchandise buyers and planners deciding how much of each new product to order before launch.

**Main features**

- **Analogue search:** for each new SKU, finds the 5 most similar past launches on weighted attributes (category, sub-category, price, colour, material, brand tier, launch month, marketing flag) and blends their 8-week sales curves (`similarity.py`).
- **Quantile model:** gradient-boosted quantile models (P10, P50, P90) trained on attributes, week number and the analogue blend. The final P50 is the average of the analogue blend and the model's median (`model.py`).
- **Calibrated ranges:** a conformal (CQR) correction, fitted on out-of-fold predictions, adjusts the bands so that about 80% of actual weeks fall inside [P10, P90], the competition target (`calibrate.py`).
- **Buy quantity:** buy = P50 total × a ratio. The ratio is the 5/7 quantile of past actual/forecast ratios, from the newsvendor critical ratio `CU / (CU + CO)` = 200 / (200 + 80). Low-confidence SKUs get their own ratio (`buy.csv`).
- **Explanations:** SHAP breakdown of each SKU's P50 into the analogue blend, a base value and its top 5 drivers (`explanations.csv`).
- **Uncertainty ranking:** a 0–100 "unsure score" per SKU, from analogue distance, neighbour disagreement, range width and never-seen colours or materials, with two plain-English reasons each. The 10 least-confident SKUs go to `least_confident_10.csv`.
- **Plain statements:** `explain.explain_text()` turns a forecast into short sentences a buyer can read: how many units to expect, the likely range, the 2–3 biggest reasons, how confident we are, how many to buy and any holiday week. Numbers are rounded and there is no P10/P50/P90 or SHAP jargon (`explain.py`).
- **Dashboard:** two front ends over the same committed artifacts — the Streamlit app as the reference (`app.py`, five tabs; see [Dashboard](#dashboard-tabs) below) and `web/` as the Vite + React + TypeScript app that reads them with no backend, plus an optional live single-SKU API (`FULL_CODE/api.py`) for Create mode.

### Results on the honest holdout

The run trains a separate model only on SKUs launched before `2025-07-07` (712 SKUs) and scores it on the organisers' 107 practice SKUs (`dev_truth.csv`). These numbers come from `FULL_CODE/artifacts/metrics_final.json`:

| Metric | Organisers' baseline | Ours, before calibration | **Ours, final** |
| :--- | :---: | :---: | :---: |
| WAPE (lower is better) | 44.6% | 41.0% | **41.0%** |
| P10–P90 coverage (target 80%) | 71.4% | 75.9% | **78.9%** |
| Scaled interval score (lower is better) | 2.1352 | 2.0216 | **2.0124** |
| **Primary score** (higher is better) | 0.6257 | 0.6652 | **0.6747** |

**Four rolling origins.** The same pipeline refit at four cutoffs and scored on the launches that followed each one, so the result does not rest on a single split:

| Origin | Cutoff | Train SKUs | Dev SKUs | WAPE | Coverage | Primary |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| O1 | 2025-07-07 | 712 | 107 | 41.04% | 78.86% | 0.6747 |
| O2 | 2025-10-06 | 819 | 97 | 42.94% | 80.54% | 0.6580 |
| O3 | 2026-01-05 | 916 | 91 | 42.75% | 76.79% | 0.6552 |
| O4 | 2026-04-06 | 1,007 | 43 | 42.03% | 79.94% | 0.6723 |
| **Mean** | | | | **42.19%** | **79.03%** | **0.6650** |

Uncertainty weights (`config.UNCERTAINTY_WEIGHTS`) are set from the four-origin mean Spearman rho — `distance 0.20`, `disagreement 0.39`, `range_width 0.31`, and `unseen 0.10` (`unseen` was constant in every cohort so its rho is undefined, kept at a `0.10` floor with the other three renormalised into `0.90`; `artifacts/uncertainty_signal_ranking.json`). Those weights were measured on the same four rolling origins they are scored on, so the re-weighting is in-sample: the mean composite Spearman rho moved from 0.1179 to 0.1257 and the mean top-decile lift from 2.57 to 2.54, both within noise, and it is not claimed as an improvement.

The reported portfolio total is summed from unrounded values before rounding once (336,155 units), and buy quantities are computed per product before summing (414,799 units), which is why total buy is not a single ratio times total forecast.

Figures: `FULL_CODE/artifacts/figures/`.

---

## 2. How to run it

### Prerequisites

- **Python 3.13** (tested with 3.13.17). All packages are pinned in `FULL_CODE/requirements.txt`.
- The organisers' data pack, `R4_New_Product_Demand_Forecasting.zip`. It is not in this repo.
- No API keys, accounts or GPU are needed.

### Install

From the repo root:

```bash
# Windows (PowerShell)
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1

# Mac / Linux
python3.13 -m venv .venv
source .venv/bin/activate

pip install -r FULL_CODE/requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that window first.

### Data

Unzip the pack and put it at the repo root as `pack/`. Do not create a `data/` folder. These paths must exist:

```text
pack/
├── evaluate.py                     # organisers' scorer (used for the official format check)
└── data/
    ├── sku_attributes_history.csv  # required
    ├── weekly_sales_history.csv    # required
    ├── new_skus.csv                # required
    ├── holiday_calendar.csv        # required
    ├── dev_truth.csv               # needed for the dev holdout and metrics_final.json
    └── store_clusters.csv          # in the pack, not read by our code
```

`pack/`, `data/`, `models/`, `.env` and `.venv/` are gitignored. The data is synthetic and comes only from the organisers' pack.

Where each script looks for the data, in order (paths are relative to the repo root):

| Script | Lookup order |
| :--- | :--- |
| `run.py`, `write_metrics_final.py`, `write_least_confident.py`, `write_buy_explanations.py` | `--data-dir`, then `R4_DATA`, then `data/`, then `pack/data/`. A folder is used only if it holds all four required CSVs. |
| `app.py` | `R4_DATA`, then `data/` (if it holds `new_skus.csv` or `dev_truth.csv`), then `pack/data/` (if it holds `new_skus.csv`). With none of these, it shows the committed CSVs. |
| `uncertainty.py` (run on its own) | `R4_DATA`, then `data/`, then `pack/data/`, then `FULL_CODE/data/`. `run.py` passes it the data directly. |
| `validate_uncertainty.py`, `check_neighbours.py`, `scripts/check_neighbours.py`, `baseline/baseline.py` | `R4_DATA`, then `data/`, then `pack/data/`. A folder is used only if it holds the files that script reads. |
| `compare_models.py` | `pack/data/dev_truth.csv`, or the file given with `--truth`. |

`run.py` and `validate_submission.py` look for the evaluator at `pack/evaluate.py`. Pass `--evaluate-script` to `run.py` if it is elsewhere.

### Environment variables

The code reads one environment variable, and it is optional. No `.env` file is used.

| Name | Purpose | Required | Example |
| :--- | :--- | :--- | :--- |
| `R4_DATA` | Folder holding the pack CSVs, if not at `pack/data/`. Every script except `compare_models.py` checks it first (see the lookup table above) | Optional | `R4_DATA=/home/me/R4_New_Product_Demand_Forecasting/data` |

### Run

All commands run from inside `FULL_CODE/`. Rough timings: tests about 7 minutes, a full run about 3 minutes, `--from-artifacts` about 12 seconds.

**Reproduce the submission from the saved models (no training, about 12 seconds):**

```bash
cd FULL_CODE
python run.py --from-artifacts --mode final --require-official-check
```

This loads `artifacts/model_bundle.joblib`, `calibration.json` and `buy_ratios.joblib`. It refuses to run if any is missing or they come from different runs, and writes the same `submission/R4_predictions.csv` byte for byte. It also rewrites `buy.csv`, `explanations.csv` and `least_confident_10.csv` (identical content).

**Full run: train, calibrate, write every output and run the official format check (about 3 minutes):**

```bash
cd FULL_CODE
python run.py --mode final --require-official-check
```

It writes `../submission/R4_predictions.csv`, `buy.csv`, `explanations.csv` and `least_confident_10.csv`. In `artifacts/` it writes `model_bundle.joblib`, `calibration.json`, `buy_ratios.joblib`, `dev_holdout.json`, `R4_dev_predictions.csv` and `metrics_final.json`. The dev holdout trains a separate model on SKUs launched before 2025-07-07 and never changes the submission. Add `--skip-dev-holdout` to skip it (and `metrics_final.json`).

A full run rewrites the files in FULL_CODE/artifacts/ with a new run id and timestamp; the predictions and the submission stay identical. Use --from-artifacts to reproduce the submission without changing any committed file.

If the pack is not at `pack/`, point to it explicitly (this works with either command):

```bash
python run.py --mode final --require-official-check \
    --data-dir "<path to pack>/data" \
    --evaluate-script "<path to pack>/evaluate.py"
```

**Input manifest & rebuild verification:**

`FULL_CODE/artifacts/input_manifest.json` pins the organiser pack CSVs (`sku_attributes_history.csv`, `weekly_sales_history.csv`, `holiday_calendar.csv`, `new_skus.csv`, `dev_truth.csv`, and `store_clusters.csv`) by SHA-256 hash, byte size, row count, and columns. Only the four required pack CSVs (`sku_attributes_history.csv`, `weekly_sales_history.csv`, `holiday_calendar.csv`, `new_skus.csv`) must be present, and the other two are verified when they exist. `run_pipeline()` checks inputs against it automatically on every run (pass `verify_inputs=False` or `--no-verify-inputs` when testing on synthetic data). Regenerate the manifest from the pack with:

```bash
cd FULL_CODE
python run.py --write-manifest
```

Run `python -m pytest tests/test_rebuild_identical.py -q` (from inside `FULL_CODE/`) to verify input hashes against the manifest and prove that `run.predict_from_saved_artifacts()` still rebuilds `submission/R4_predictions.csv` with an identical SHA-256 from this code.

**Dashboard:**

```bash
cd FULL_CODE
streamlit run app.py
```

With the pack at `pack/`, the app runs live inference and shows "Data source: Live inference (pack/data)". Without the pack, it shows the committed outputs.

<a id="dashboard-tabs"></a>The sidebar filters by category and confidence, and **Find a product** searches by product name (the SKU ID is shown in brackets; without the pack only SKU IDs are available, except for the 10 least-confident products). The five tabs:

| Tab | What it shows |
| :--- | :--- |
| **Overview** | Four headline numbers (products forecast, expected 8-week units, recommended buy, products needing a closer look), the 10 least-confident products with the reason for each, expected units and buy by category, and a full product table. **How accurate is this?** at the bottom shows the dev-holdout accuracy against the organisers' baseline (forecast error 0.4104, 78.86% of actual sales inside our range, competition score 0.6747) and, when `dev_truth.csv` is present, the stock-cost comparison. |
| **Product details** | For the product picked in the sidebar: the plain statements first (expected units, likely range, top reasons, confidence, buy, holiday week), then the week-by-week chart with holiday weeks shaded and named. **Show details** (off by default) adds how the expected units add up (similar past products, starting point, top 5 factors) and what makes the forecast less certain. |
| **Buy plan** | The buy sentence, the recommended quantity, your own quantity with **Save quantity override**, the last 10 overrides and **Download buy plan (CSV)**. |
| **New product** | A form for a product that is not in the pack: category, sub-category, brand tier, colour, material (or a new one), price (the price band is filled in automatically), launch Monday, optional name and marketing support. **Forecast demand** runs `predict.predict_one()` with the frozen model and shows any warnings, then the plain statements in a **What to expect** box (expected units, likely range, top reasons, confidence, buy, holiday week), the four headline numbers, a **Week by week** chart (likely range as a band, expected units as a line, holiday weeks shaded and named; the tooltip gives the week's start date) and the 5 closest past products with a plain **Similarity** label (Very close / Close / Loose). |
| **Holiday impact** | How past holiday weeks changed sales (`ui_holidays.py`). A **How holidays change sales** box gives plain sentences for the three holidays with the biggest uplift (for example "In Diwali weeks, past products sold about 36% more than in ordinary weeks.") and notes that the forecasts stay unchanged. A table lists each holiday's extra sales (%), the number of past weeks seen and the range across sub-categories. Pick a **Holiday** to see a bar chart of its extra sales by sub-category. The calendar lists every holiday week in the forecast window (from the earliest new-product launch to the end of 2026) with its holiday names. Without the pack the tab shows a short note instead. |

**Optional checks:**

```bash
# Format check with the organisers' evaluate.py --check-only
python validate_submission.py ../submission/R4_predictions.csv

# Score our dev-holdout predictions and the organisers' baseline against dev_truth.csv
python compare_models.py artifacts/R4_dev_predictions.csv artifacts/baseline/R4_dev_predictions.csv

# Regenerate the organisers' baseline predictions in artifacts/baseline/ (a few seconds)
python baseline/baseline.py
```

`baseline/baseline.py` writes only `artifacts/baseline/R4_predictions.csv` and `R4_dev_predictions.csv`, and reproduces the committed files byte for byte.

`compare_models.py` needs predictions for the 107 dev SKUs. The submission covers the 150 new SKUs, which have no truth file, so scoring it gives 0.

### Web dashboard

```bash
cd web && npm ci
npm run dev
npm run build && npx vite preview --port 4173
npm test      # node --test, 57 tests
npm run lint  # oxlint
```

`web/PARITY.md` is the side-by-side checklist against Streamlit.

---

## 3. How to run the tests

```bash
cd FULL_CODE
python -m pytest -q
```

Expected result (**234 tests collected**):

- **With the pack present:** **234 passed, 0 failed, 0 skipped** (about 6–7 minutes).
- **Without the pack (no `pack/` folder and `R4_DATA` pointing to an empty folder):** **194 passed, 0 failed, 40 skipped** (about 6 minutes). Most tests build small synthetic datasets in temporary folders (`test_app.py` and `test_explain.py` need only the committed outputs in `FULL_CODE/`). The 40 pack-dependent tests skip: 20 in `test_catalog.py`, `test_contracts_v2.py` and `test_holiday_effects.py`, and 20 that use `tests/pack_guard.py` in `test_predict_one.py`, `test_new_product_contracts.py`, `test_new_product_tab.py`, `test_similarity_final.py`, `test_ui_holidays.py` and `test_uncertainty.py`.

The test configuration is pytest's default; there is no `pytest.ini` or `conftest.py`.

| File | Tests | What it covers |
| :--- | :---: | :--- |
| `test_explain.py` | 34 | SHAP driver units, plain feature labels, plain-language statements (rounding, reasons, confidence, buy, the biggest holiday week, missing keys) |
| `test_similarity_final.py` | 33 | Final-mode attribute encoding, colour normalisation, weights, neighbour search, stable tie-breaks and the product-name fallback |
| `test_predict_one.py` | 23 | Single-SKU `predict_one()` contract shape, festive calendar warnings, lazy bundle load, average-lift holiday units and labels, real drivers, and the Gate 1 check that all 150 SKUs match the submission and `buy.csv` |
| `test_calibrate.py` | 18 | CQR calibration, interval metrics, buy-ratio quantile edge cases |
| `test_model.py` | 15 | Feature tables, quantile bands (non-negative, ordered), out-of-fold CV |
| `test_run.py` | 15 | End-to-end pipeline on synthetic data, data-folder lookup, `--from-artifacts`, artifact consistency |
| `test_predict.py` | 12 | Prediction pipeline, saved-artifact validation, submission format |
| `test_catalog.py` | 11 | Product validation warnings, price bands vs history, Monday launch window (pack-dependent tests skip without pack) |
| `test_holiday_effects.py` | 11 | Holiday calendar `week_flags`, sub-category and overall flag lifts (pack-dependent tests skip without pack) |
| `test_contracts_v2.py` | 9 | v2 `USE_HOLIDAY_FEATURES` switch, product schema, `catalog` and `holiday_effects` contracts (pack-dependent tests skip without pack) |
| `test_uncertainty.py` | 8 | Unsure-score components and reasons |
| `test_similarity_baseline.py` | 7 | Locks the earlier baseline similarity behaviour |
| `test_new_product_contracts.py` | 6 | v2 `neighbours_for`, `score_one`, and `render_new_product_tab` Phase 0 contracts |
| `test_new_product_tab.py` | 6 | New product form: launch Mondays, product building, similarity labels, render and submit (plain statements, weekly chart, no raw names) |
| `test_app.py` | 4 | Streamlit app renders the five tabs without errors, headline and accuracy numbers match the committed outputs, no raw column names visible, override saves |
| `test_data_dir_lookup.py` | 4 | `R4_DATA` lookup order in `uncertainty.py`, `validate_uncertainty.py` and both `check_neighbours.py` scripts |
| `test_data_resolve.py` | 4 | `data.resolve_data_dir()` precedence (`R4_DATA`, `data/`, `pack/data/`) and missing-file errors |
| `test_least_confident.py` | 3 | `write_least_confident.py` cross-checks against `buy.csv` |
| `test_metrics_final.py` | 3 | `write_metrics_final.py` on a tiny fake set of artifacts |
| `test_plain_statements.py` | 3 | `plain_statement` wording in `write_buy_explanations.py` (fixed fixture, determinism, low-confidence wording) and a non-empty statement for all 150 SKUs in `explanations.csv` |
| `test_explain_contract.py` | 2 | `driver_units` and `explain_text` return shapes (CONTRACTS.md 9.2) |
| `test_ui_holidays.py` | 2 | Holiday impact tab: plain lift table, calendar and chart with the pack; a short note and no crash without it |
| `test_evaluate_naive_rule.py` | 1 | `scripts/evaluate_naive_rule.py` comparison is deterministic on a fixture |

The tests do not run the real pack end to end. The real-data check is `run.py --require-official-check`, which runs the organisers' `evaluate.py --check-only`.

---

## 4. Architecture

### Folder structure

```text
.
├── README.md
├── LICENSE                 # MIT
├── .gitignore
├── submission/
│   ├── .gitattributes      # stores CSVs with LF so git status stays clean after a fresh clone; not scored
│   └── R4_predictions.csv  # the scored file: 1,200 rows (150 SKUs × weeks 1–8)
└── FULL_CODE/
    ├── .gitattributes      # stores CSVs with LF line endings
    ├── run.py              # one-command pipeline (entry point)
    ├── app.py              # Streamlit dashboard (entry point)
    ├── config.py           # all constants (horizon, costs, weights, model settings)
    ├── data.py             # load CSVs, build 8-week launch curves, national totals
    ├── similarity.py       # attribute encoding, 5-nearest-neighbour search, curve blending
    ├── model.py            # features, GBDT quantile models, out-of-fold CV
    ├── calibrate.py        # CQR calibration, interval metrics, buy-ratio quantile
    ├── predict.py          # batch prediction, artifact loading and checks, submission writer
    ├── uncertainty.py      # 0–100 unsure score and plain-English reasons
    ├── decision.py         # newsvendor buy rule (used by the app's stock-cost comparison)
    ├── explain.py          # SHAP driver units, plain labels and plain-language statements
    ├── ui_theme.py         # card, metric row and statement block helpers for the app tabs
    ├── write_buy_explanations.py  # buy.csv + explanations.csv
    ├── write_least_confident.py   # least_confident_10.csv
    ├── write_metrics_final.py     # artifacts/metrics_final.json
    ├── make_figures.py     # artifacts/figures/*.png from metrics_final.json
    ├── validate_submission.py     # wraps pack/evaluate.py --check-only
    ├── compare_models.py   # score prediction files against dev_truth.csv
    ├── validate_uncertainty.py, check_neighbours.py, scripts/check_neighbours.py  # audit scripts
    ├── baseline/baseline.py        # organisers' baseline, adapted to this repo (see section 6)
    ├── forecast.ipynb      # method walkthrough on a 64-product synthetic sample
    ├── buy.csv, explanations.csv, least_confident_10.csv  # presentation outputs
    ├── artifacts/          # saved models, calibration, holdout report, metrics, figures, baseline predictions
    ├── outputs/            # uncertainty write-ups (demo SKUs, five worst dev SKUs)
    ├── tests/              # pytest suite + tests/fixtures/sample_sales.csv
    ├── CONTRACTS.md        # data and scoring facts checked against the pack
    ├── phase0_record.txt   # early environment snapshot (pip list); not used by the code
    ├── .streamlit/config.toml  # dashboard theme
    └── requirements.txt
└── web/
    ├── index.html
    ├── package.json
    ├── vite.config.ts
    ├── PARITY.md           # side-by-side parity checklist against Streamlit
    ├── README.md
    ├── scripts/
    │   └── copy_artifacts.mjs  # copies committed artifacts into public/artifacts before dev and build
    └── src/
        ├── routes/         # Overview, BuyPlan, NewProduct, ProductDetail, Holidays, Accuracy
        ├── components/
        └── lib/            # tested pure modules
```

### Data flow

```mermaid
flowchart LR
    A[pack/data CSVs] --> B[data.py<br/>8-week launch curves,<br/>launches since 2023-07-03]
    B --> C[similarity.py<br/>5 nearest past launches,<br/>blended curve]
    B --> D[model.py<br/>GBDT P10/P50/P90<br/>8-fold out-of-fold CV]
    C --> D
    D --> E[calibrate.py<br/>CQR q for 80% coverage,<br/>buy ratio = 5/7 quantile]
    E --> F[predict.py<br/>P50 = ½ blend + ½ GBDT median,<br/>calibrated bands]
    F --> G[submission/R4_predictions.csv]
    F --> H[buy.csv, explanations.csv]
    F --> I[uncertainty.py<br/>least_confident_10.csv]
    F --> J[artifacts/*.joblib, *.json]
    J --> K[app.py dashboard]
    G --> L[pack/evaluate.py --check-only]
```

`run.py` runs these steps in order. The dev holdout, a second model trained on launches before 2025-07-07 and scored on `dev_truth.csv`, runs alongside and writes `dev_holdout.json` and `metrics_final.json`. It never changes the submission.

### Tech stack

Python 3.13 · pandas · NumPy · scikit-learn (`GradientBoostingRegressor` with quantile loss, `GroupKFold`) · SHAP · joblib · Streamlit · matplotlib · pytest. The React app is a static build over the committed artifacts, with the optional local API (`FULL_CODE/api.py`) for live inference.

---

## 5. AI usage

### At runtime

The project uses **no AI models or AI APIs** at runtime. There are no calls to OpenAI, Anthropic, Gemini, Hugging Face, LangChain or any other AI service, and no agents. The forecasting models are classical machine learning (scikit-learn gradient boosting), trained locally on the pack data. SHAP is an explanation library, not an AI service.

### During development

- **Claude Code** (Anthropic's coding assistant, model Claude Opus 5.5) was used during development. Ten commits carry a `Co-Authored-By: Claude Opus 5.5` trailer. With it, we:
  - restored a missing test fixture;
  - pinned `requirements.txt`;
  - added the `--confidence-fallback` experiment flag;
  - added `write_metrics_final.py`, the one-command `run.py` with `--from-artifacts`, `write_least_confident.py`, `write_buy_explanations.py` and `make_figures.py`;
  - fixed a cross-machine neighbour tie-break bug;
  - made the stored paths and CSV line endings portable;
  - corrected and extended this README.

  A team member asked for and checked each change, using the test suite and the official format check, before it was merged.
- **ChatGPT** was used by all four team members to understand the problem statement.
- **Claude (claude.ai)** helped review this README and drafted the pitch deck and the speaking script.
- No other AI tools were used, and no AI was used for the notebook text or the analysis.

---

## 6. Pre-built code, data and licences

### Code we did not write ourselves

| What | Source | Changes | Licence |
| :--- | :--- | :--- | :--- |
| `FULL_CODE/baseline/baseline.py` | The organisers' TalentAP R4 baseline (`pack/baseline/baseline.py` in the R4 pack) | Finds the data like `run.py` (`R4_DATA`, `data/`, `pack/data/`); writes only the two committed LF CSVs to `FULL_CODE/artifacts/baseline/` (the cluster-allocation stretch output is removed); `mkdir(parents=True)`; docstring updated. The forecasting logic is unchanged | No licence stated in the pack |
| `FULL_CODE/artifacts/baseline/*.csv` | Output of the organisers' baseline | None | As above |

No starter template or boilerplate was used, and no code snippets were copied from outside sources.

### Dataset

The organisers' R4 pack for the TalentAP Mega Hackathon 2026. All data is synthetic, and the retailer (Saffron Retail Group) is fictional. Its stated licence is "Synthetic data generated." The data is not redistributed in this repo.

### Third-party libraries

Versions are pinned in `FULL_CODE/requirements.txt`. Licences below are from each installed package's metadata.

| Library | Version | Licence | Used for |
| :--- | :--- | :--- | :--- |
| pandas | 3.1.2 | BSD-3-Clause | Data tables |
| numpy | 2.5.5 | BSD-3-Clause (bundled parts under other permissive licences) | Numerics |
| scikit-learn | 1.10.0 | BSD-3-Clause | Gradient boosting quantile models, cross-validation |
| joblib | 1.6.0 | BSD-3-Clause | Saving models |
| shap | 0.54.1 | MIT | Demand-driver explanations |
| streamlit | 1.68.0 | Apache-2.0 | Dashboard |
| matplotlib | 3.11.2 | Matplotlib licence (PSF-based) | Figures |
| pytest | 9.2.0 | MIT | Tests |
| ipykernel | 7.4.0 | BSD-3-Clause | Notebook kernel |
| nbstripout | 0.9.2 | MIT | Dev tool for stripping notebook outputs |

### This project's licence

MIT, copyright 2026 IdeaVerse. See `LICENSE`.

---

## 7. Limitations and known issues

**Model and data**

- **No real history for new SKUs.** Forecasts can only be as good as the most similar past launches. Four of the five worst dev SKUs sold well above every similar past launch (`FULL_CODE/outputs/worst_five_reasons.md`), and the model cannot anticipate that.
- **Accuracy.** Holdout WAPE is 41%, so expect sizeable per-SKU errors. Coverage on the holdout is 78.9%, slightly under the 80% target.
- **Unseen attributes.** 9 of the 150 new SKUs have a colour or material never sold before. They are flagged in the unsure score.
- **Small data.** About 1,050 past SKUs have full 8-week launch curves (launched since 2023-07-03), and the honest holdout has 107 SKUs.
- **National forecast only.** Store clusters are summed. There is no store-level allocation, and `store_clusters.csv` is not used.
- **No external signals.** Price is assumed constant for 8 weeks, and there is no competitor, weather or social-media data (none exists in the pack).
- **Holidays are tested and neutral.** The calendar flags are wired into the model behind `USE_HOLIDAY_FEATURES` and scored on all four origins: mean primary 0.6659 with them against 0.6650 without, and two of the four origins slightly worse. The gain sits inside the paired-bootstrap noise, so the flag stays off (`artifacts/holiday_experiment.json`). Launch month is already in the model as sin/cos, so the flags add little the season encoding was not already carrying. Holiday effects shown in the app are average uplifts from past sales, not modelled effects.
- **Deeper trees do not help.** Depth 4 with 300 trees lowers mean WAPE to 41.57% from 42.19%, but triples the conformal offset from 0.048 to about 0.15 because the out-of-fold residual tail fattens, and the score falls to 0.6632. Depth 2 stays (`artifacts/depth_sweep.json`).
- **Confidence fallback is off.** A tested option that blends category-average curves into the analogue blend for low-confidence SKUs lowered the holdout score (0.6747 to 0.6704), so it is off by default (`--confidence-fallback`). Details are in `metrics_final.json` under `confidence_fallback_test`.

**Engineering**

- **A full run rewrites the committed artifacts** with a new run id and timestamp. The predictions are unchanged. Use `--from-artifacts` to leave the repo clean.
- **Data lookup still differs in two places.** `app.py` and its Holiday impact tab (`ui_holidays.py`) use `R4_DATA` even when that folder is incomplete, and `compare_models.py` reads `pack/data/dev_truth.csv` unless given `--truth`. All other scripts follow the order in section 2.
- **The tests take 6–7 minutes** across 234 tests; the 40 pack-dependent tests skip when the pack is absent (section 3).

**Next steps**

1. Replace the single quantile GBR with a two-learner blend, the change with the clearest path past 0.68.
2. Similarity weights learned from validation data instead of set by hand.
3. Buy quantities split across the 6 store clusters (the stretch goal).
4. Re-forecast the remaining weeks after week 1–2 sales arrive.
5. Stock-out and markdown costs per category from real finance numbers.
6. Features from product names (e.g. "cable knit", "Jaipuri print").
