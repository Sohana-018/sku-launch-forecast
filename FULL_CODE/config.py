"""Shared project constants (values only, no logic)."""

MODE = "final"
HORIZON = 8
DAYS_PER_WEEK = 7
MONTHS_PER_YEAR = 12
MIN_LAUNCH_DATE = "2023-07-03"
TRAIN_CUTOFFS = ("2025-07-07", "2025-10-06", "2026-01-05", "2026-04-06")
TRAIN_CUTOFF = TRAIN_CUTOFFS[0]  # keep every existing caller working

CU = 200
CO = 80
TARGET_COVERAGE = 0.80
SEED = 0
W_WAPE = 0.60
W_COVERAGE = 0.25
W_INTERVAL = 0.15
K_INTERVAL = 4.0
ALPHA = 0.2
TOL = 1e-6

K_NEIGHBOURS = 5
POOL_K = 5
USE_PARTIAL_POOLING = False
TARGET_TRANSFORM = "raw"  # "raw" or "log1p"
VOLUME_WEIGHTED = False
CV_STRATEGY = "sku"  # "sku" or "cluster"
BASELINE_EPS = 1e-9
FINAL_EPS = 0.25
CONF_PERCENTILE = 75
LOW_CONF_BLEND_WEIGHT = 0.5
LOW_CONF_BAND_FACTOR = 1.3

PRICE_NUM = {"low": 0, "mid": 1, "high": 2}
BRAND_NUM = {"value": 0, "mid": 1, "premium": 2}

SEASON_AMP = 0.25
SEASON_PEAK_MONTH = 10
BASELINE_CATEGORY_WEIGHT = 2.0
BASELINE_PRICE_WEIGHT = 1.5
BASELINE_BRAND_WEIGHT = 1.0
BASELINE_SEASON_WEIGHT = 1.0
BASELINE_MARKETING_WEIGHT = 1.0

FINAL_WEIGHTS = {
    "category": 2.0,
    "sub_category": 3.0,
    "price_band": 1.5,
    "brand_tier": 0.5,
    "colour": 1.0,
    "material": 0.75,
    "price_inr": 1.0,
    "launch_month": 1.0,
    "marketing_spend_flag": 0.3,
}

# Uncertainty score weights (composite 0-100 score; unrelated to FINAL_WEIGHTS).
# Measured 2026-12-22 across the 4 rolling origins (O1=107, O2=97, O3=91, O4=43 SKUs):
#   per-origin Spearman rho with realised error:
#     distance     : O1=0.1317, O2=0.1035, O3=0.0969, O4=-0.0815 (mean=+0.0627 -> 0.20 of 0.90)
#     disagreement : O1=0.0469, O2=0.0857, O3=0.1470, O4=0.1969  (mean=+0.1191 -> 0.39 of 0.90)
#     range_width  : O1=0.0734, O2=-0.0229, O3=0.1347, O4=0.2007 (mean=+0.0965 -> 0.31 of 0.90)
#     unseen       : constant (0.0) across all four cohorts so its rho is undefined; a 0.10 floor
#                    is kept deliberately so a never-seen colour or material still raises the score,
#                    and the measured shares for the three signals are renormalised into 0.90.
UNCERTAINTY_WEIGHTS = {
    "distance": 0.20,
    "disagreement": 0.39,
    "range_width": 0.31,
    "unseen": 0.10,
}

GBDT_PARAMS = {
    "n_estimators": 120,
    "max_depth": 2,
    "learning_rate": 0.08,
    "min_samples_leaf": 8,
    "random_state": SEED,
}
DEPTH_SWEEP = (2, 3, 4, 6)
TREE_COUNT_BY_DEPTH = {2: 120, 3: 200, 4: 300, 6: 300}
QUANTILES = (0.1, 0.5, 0.9)
CV_FOLDS = 8
TOP_N_DRIVERS = 5
DEFAULT_SELECT_INDEX = 1
PREVIEW_NEW_SKUS = 3
FIGSIZE_FORECAST = (9, 4.5)
FIGSIZE_SHAP = (8, 4.2)
GRID_ALPHA = 0.3
BAND_ALPHA = 0.25

# v2 build, 18 December 2026. Holiday calendar flags stay out of the model
# until scripts/holiday_experiment.py beats primary 0.6747 on the 107 practice SKUs.
HOLIDAY_COLS = (
    "has_national_holiday",
    "navratri_durga_puja_flag",
    "diwali_week_flag",
    "festive_sale_flag",
    "eoss_sale_flag",
    "wedding_season_flag",
)
IMD_SEASONS = ("monsoon", "post_monsoon", "pre_monsoon", "winter")
USE_HOLIDAY_FEATURES = False
