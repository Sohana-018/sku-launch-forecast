export const SUMMARY_ROW_KEYS = [
  "sku_id",
  "p10_total",
  "p50_total",
  "p90_total",
  "buy_qty",
  "unsure_score",
] as const;

export interface SummaryRow {
  sku_id: string;
  p10_total: number;
  p50_total: number;
  p90_total: number;
  buy_qty: number;
  unsure_score: number;
}

export const BUY_ROW_KEYS = [
  "sku_id",
  "buy_qty",
  "p50_total",
  "ratio_used",
  "is_low_conf",
  "pack_size",
  "min_order",
] as const;

export interface BuyRow {
  sku_id: string;
  buy_qty: number;
  p50_total: number;
  ratio_used: number;
  is_low_conf: boolean;
  pack_size: number;
  min_order: number;
}

export const EXPLANATION_ROW_KEYS = [
  "sku_id",
  "p50_total",
  "analogue_blend_units",
  "base_units",
  "driver_1_name",
  "driver_1_units",
  "driver_2_name",
  "driver_2_units",
  "driver_3_name",
  "driver_3_units",
  "driver_4_name",
  "driver_4_units",
  "driver_5_name",
  "driver_5_units",
  "other_drivers_units",
  "plain_statement",
] as const;

export interface ExplanationRow {
  sku_id: string;
  p50_total: number;
  analogue_blend_units: number;
  base_units: number;
  driver_1_name: string;
  driver_1_units: number;
  driver_2_name: string;
  driver_2_units: number;
  driver_3_name: string;
  driver_3_units: number;
  driver_4_name: string;
  driver_4_units: number;
  driver_5_name: string;
  driver_5_units: number;
  other_drivers_units: number;
  plain_statement: string;
}

export const LEAST_CONFIDENT_ROW_KEYS = [
  "sku_id",
  "unsure_score",
  "p50_total",
  "is_low_conf",
  "reason",
  "reason_1",
  "reason_2",
] as const;

export interface LeastConfidentRow {
  sku_id: string;
  unsure_score: number;
  p50_total: number;
  is_low_conf: boolean;
  reason: string;
  reason_1: string;
  reason_2: string;
}

export const PRODUCT_ROW_KEYS = [
  "sku_id",
  "sku_name",
  "category",
  "sub_category",
  "launch_date",
  "unit_price",
  "colour",
  "material",
  "price_band",
  "marketing_spend_flag",
] as const;

export interface ProductRow {
  sku_id: string;
  sku_name: string;
  category: string;
  sub_category: string;
  launch_date: string;
  unit_price: number;
  colour: string;
  material: string;
  price_band: string;
  marketing_spend_flag: number;
}

export const HOLIDAY_WEEK_ROW_KEYS = [
  "week_start",
  "diwali_week_flag",
  "festive_sale_flag",
  "eoss_sale_flag",
  "has_national_holiday",
  "wedding_season_flag",
  "holidays_in_week",
] as const;

export interface HolidayWeekRow {
  week_start: string;
  diwali_week_flag: number;
  festive_sale_flag: number;
  eoss_sale_flag: number;
  has_national_holiday: number;
  wedding_season_flag: number;
  holidays_in_week: string;
}

export const WEEKLY_ROW_KEYS = [
  "sku_id",
  "week_number",
  "p10",
  "p50",
  "p90",
] as const;

export interface WeeklyRow {
  sku_id: string;
  week_number: number;
  p10: number;
  p50: number;
  p90: number;
}

export const DEV_PREDICTION_ROW_KEYS = [
  "sku_id",
  "week_number",
  "p10",
  "p50",
  "p90",
  "is_low_conf",
] as const;

export interface DevPredictionRow {
  sku_id: string;
  week_number: number;
  p10: number;
  p50: number;
  p90: number;
  is_low_conf: boolean;
}

export interface MetricSet {
  wape: number;
  coverage: number;
  coverage_error: number;
  scaled_interval_score: number;
  primary_score: number;
}

export interface WorstDevSku {
  sku_id: string;
  predicted_total: number;
  actual_total: number;
  error: number;
  is_low_conf: boolean;
  inside_band_share: number;
}

export interface OriginHoldoutEntry {
  origin: string;
  n_train_skus: number;
  n_dev_skus: number;
  q: number;
  holdout_before: MetricSet;
  holdout_after: MetricSet;
  baseline_holdout?: MetricSet;
}

export interface BootstrapInterval {
  point_diff: number;
  mean_diff: number;
  ci_low: number;
  ci_high: number;
  share_a_beats_b: number;
  n_skus: number;
  n_boot: number;
}

export interface BootstrapComparison {
  metric: string;
  direction: string;
  per_origin: Record<string, BootstrapInterval>;
  pooled: BootstrapInterval;
}

export interface BootstrapSection {
  source: string;
  baseline_method: string;
  baseline_verification: string;
  ours_vs_baseline: BootstrapComparison;
  calibrated_vs_uncalibrated: BootstrapComparison;
}

export const HOLIDAY_LIFT_FILE_KEYS = ["generated_at", "flags", "by_subcategory"] as const;

export const HOLIDAY_FLAG_ROW_KEYS = [
  "flag",
  "label",
  "lift",
  "min_lift",
  "max_lift",
  "n_subcategories",
  "n_flagged_weeks",
] as const;

export interface HolidayFlagRow {
  flag: string;
  label: string;
  lift: number;
  min_lift: number;
  max_lift: number;
  n_subcategories: number;
  n_flagged_weeks: number;
}

export const HOLIDAY_SUBCATEGORY_ROW_KEYS = [
  "sub_category",
  "flagged_mean",
  "unflagged_mean",
  "lift",
  "n_flagged_weeks",
] as const;

export interface HolidaySubcategoryRow {
  sub_category: string;
  flagged_mean: number;
  unflagged_mean: number;
  lift: number;
  n_flagged_weeks: number;
}

export interface HolidayLiftFile {
  generated_at: string;
  flags: HolidayFlagRow[];
  by_subcategory: Record<string, HolidaySubcategoryRow[]>;
}

export interface MetricsFinal {
  generated_at: string;
  generated_by: string;
  run_ids: {
    dev_holdout: string;
    calibration: string;
  };
  dev_holdout: {
    n_train_skus: number;
    n_dev_skus: number;
    train_cutoff: string;
    q: number;
    holdout_before: MetricSet;
    holdout_after: MetricSet;
  };
  train_oof: {
    q: number;
    before: MetricSet;
    after: MetricSet;
    cross_fitted_oof_after: MetricSet;
  };
  organizers_baseline_dev: {
    source: string;
    n_dev_skus: number;
    metrics: MetricSet;
  };
  confidence_fallback_test: {
    source: string;
    overall_primary_score: { off: number; on: number };
    low_conf_subset: {
      n_dev_skus: number;
      primary_score: { off: number; on: number };
    };
    q: { off: number; on: number };
    decision: string;
  };
  five_worst_dev_skus: WorstDevSku[];
  dev_holdout_by_origin?: Record<string, OriginHoldoutEntry>;
  bootstrap?: BootstrapSection;
}
