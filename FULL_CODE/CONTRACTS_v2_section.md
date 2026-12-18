# 9. v2 contracts, 18 December 2026

Protected numbers: primary score 0.6747, 119 tests passing, submission/R4_predictions.csv sha256 69e8cd66b2d9a4b91745a491329134c5681359e2831e17cd5d469d1e499fdc44.

Product record. One new product is a dict with exactly these ten keys, which is what data.load_new_skus returns: sku_id, category, sub_category, colour, material, price_inr, price_band, brand_tier, launch_month, marketing_spend_flag. launch_date (a Monday, YYYY-MM-DD) is passed separately wherever it is needed, because the loaders drop it.

get_options() -> dict. catalog.py, A. Category to sub-category to seen colours, seen materials, and price range (min, typical low, typical high, max). Used by B.
price_band_for(sub_category, price) -> str. catalog.py, A. value, mid or premium, from the cut-offs in the history. Used by B and C.
launch_window() -> tuple. catalog.py, A. First and last allowed Monday, so all eight weeks fall inside the calendar, which ends 28 December 2026. Used by B.
validate_product(product) -> tuple. catalog.py, A. Cleaned product plus a list of plain warnings, such as an unseen colour or a price far outside the range. Used by C.
week_flags(week_start) -> dict. holiday_effects.py, A. That week's flags and holiday names. Used by C and D.
lift_table() -> dataframe, lift_by_subcategory(flag) -> dataframe. holiday_effects.py, A. Average lift per holiday flag, overall and by sub-category. Used by A and C.
neighbours_for(product_row, bundle) -> list. similarity.py, B. The five look-alikes: sku, name, distance, eight-week units. Used by C.
score_one(product_row, prediction, bundle) -> dict. uncertainty.py, B. Unsure score 0 to 100, level High/Medium/Low, two reasons, ranked against the 150 new SKUs. Used by C.
driver_units(bundle, feature_rows) -> dataframe. explain.py, D. SHAP units per feature, the same split explanations.csv uses today. Used by C.
predict_one(product, use_holidays=None) -> dict. predict.py, C. Returns weeks (8 rows of week number, week start, P10, P50, P90, holiday names, holiday effect in units), total (8-week P10, P50, P90), buy (quantity, ratio used, whether the low-confidence ratio applied), neighbours, confidence, drivers, and warnings. Used by B and D.
explain_text(result) -> str. explain.py, D. Headline, range, two or three reasons, confidence, buy and holiday sentences. Used by B and D.
card(), metric_row(), statement_block(). ui_theme.py, D. Shared look for every tab. Used by A and B.

Buy quantity in predict_one is round(ratio_used x 8-week P50 total), the rule that produced the shipped buy.csv. decision.buy_from_band is not used for the 150 new SKUs.07:11 PM