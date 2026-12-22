import Papa from "papaparse";
import type {
  BuyRow,
  DevPredictionRow,
  ExplanationRow,
  HolidayLiftFile,
  HolidayWeekRow,
  LeastConfidentRow,
  MetricsFinal,
  ProductRow,
  SummaryRow,
  WeeklyRow,
} from "./types";

function artifactUrl(name: string): string {
  return `${import.meta.env.BASE_URL}artifacts/${name}`;
}

function toFiniteNumber(value: unknown, fileName: string, column: string): number {
  const raw = typeof value === "string" ? value.trim() : value;
  const num = Number(raw);
  if (raw === "" || raw === null || raw === undefined || !Number.isFinite(num)) {
    throw new Error(`Invalid numeric value in ${fileName} column "${column}": ${String(value)}`);
  }
  return num;
}

function toBoolean(value: unknown, fileName: string, column: string): boolean {
  const text = String(value ?? "").trim().toLowerCase();
  if (text === "true" || text === "1") return true;
  if (text === "false" || text === "0") return false;
  throw new Error(`Invalid boolean value in ${fileName} column "${column}": ${String(value)}`);
}

async function fetchCsvRows(fileName: string): Promise<Record<string, string>[]> {
  const res = await fetch(artifactUrl(fileName));
  if (!res.ok) {
    throw new Error(`Failed to fetch ${fileName}: ${res.status} ${res.statusText}`);
  }
  const text = await res.text();
  const parsed = Papa.parse<Record<string, string>>(text, {
    header: true,
    skipEmptyLines: true,
  });
  if (parsed.errors.length > 0) {
    throw new Error(`CSV parse error in ${fileName}: ${parsed.errors[0].message}`);
  }
  return parsed.data;
}

async function fetchJson<T>(fileName: string): Promise<T> {
  const res = await fetch(artifactUrl(fileName));
  if (!res.ok) {
    throw new Error(`Failed to fetch ${fileName}: ${res.status} ${res.statusText}`);
  }
  return (await res.json()) as T;
}

export async function loadWeeklyRows(): Promise<WeeklyRow[]> {
  const fileName = "R4_predictions.csv";
  const rows = await fetchCsvRows(fileName);
  return rows.map((r) => ({
    sku_id: String(r.sku_id ?? "").trim(),
    week_number: toFiniteNumber(r.week_number, fileName, "week_number"),
    p10: toFiniteNumber(r.p10, fileName, "p10"),
    p50: toFiniteNumber(r.p50, fileName, "p50"),
    p90: toFiniteNumber(r.p90, fileName, "p90"),
  }));
}

export async function loadBuyRows(): Promise<BuyRow[]> {
  const fileName = "buy.csv";
  const rows = await fetchCsvRows(fileName);
  return rows.map((r) => ({
    sku_id: String(r.sku_id ?? "").trim(),
    buy_qty: toFiniteNumber(r.buy_qty, fileName, "buy_qty"),
    p50_total: toFiniteNumber(r.p50_total, fileName, "p50_total"),
    ratio_used: toFiniteNumber(r.ratio_used, fileName, "ratio_used"),
    is_low_conf: toBoolean(r.is_low_conf, fileName, "is_low_conf"),
    pack_size: toFiniteNumber(r.pack_size, fileName, "pack_size"),
    min_order: toFiniteNumber(r.min_order, fileName, "min_order"),
  }));
}

export async function loadExplanationRows(): Promise<ExplanationRow[]> {
  const fileName = "explanations.csv";
  const rows = await fetchCsvRows(fileName);
  return rows.map((r) => ({
    sku_id: String(r.sku_id ?? "").trim(),
    p50_total: toFiniteNumber(r.p50_total, fileName, "p50_total"),
    analogue_blend_units: toFiniteNumber(r.analogue_blend_units, fileName, "analogue_blend_units"),
    base_units: toFiniteNumber(r.base_units, fileName, "base_units"),
    driver_1_name: String(r.driver_1_name ?? "").trim(),
    driver_1_units: toFiniteNumber(r.driver_1_units, fileName, "driver_1_units"),
    driver_2_name: String(r.driver_2_name ?? "").trim(),
    driver_2_units: toFiniteNumber(r.driver_2_units, fileName, "driver_2_units"),
    driver_3_name: String(r.driver_3_name ?? "").trim(),
    driver_3_units: toFiniteNumber(r.driver_3_units, fileName, "driver_3_units"),
    driver_4_name: String(r.driver_4_name ?? "").trim(),
    driver_4_units: toFiniteNumber(r.driver_4_units, fileName, "driver_4_units"),
    driver_5_name: String(r.driver_5_name ?? "").trim(),
    driver_5_units: toFiniteNumber(r.driver_5_units, fileName, "driver_5_units"),
    other_drivers_units: toFiniteNumber(r.other_drivers_units, fileName, "other_drivers_units"),
    plain_statement: String(r.plain_statement ?? ""),
  }));
}

export async function loadLeastConfidentRows(): Promise<LeastConfidentRow[]> {
  const fileName = "least_confident_10.csv";
  const rows = await fetchCsvRows(fileName);
  return rows.map((r) => ({
    sku_id: String(r.sku_id ?? "").trim(),
    unsure_score: toFiniteNumber(r.unsure_score, fileName, "unsure_score"),
    p50_total: toFiniteNumber(r.p50_total, fileName, "p50_total"),
    is_low_conf: toBoolean(r.is_low_conf, fileName, "is_low_conf"),
    reason: String(r.reason ?? ""),
    reason_1: String(r.reason_1 ?? ""),
    reason_2: String(r.reason_2 ?? ""),
  }));
}

export async function loadDevPredictions(): Promise<DevPredictionRow[]> {
  const fileName = "R4_dev_predictions.csv";
  const rows = await fetchCsvRows(fileName);
  return rows.map((r) => ({
    sku_id: String(r.sku_id ?? "").trim(),
    week_number: toFiniteNumber(r.week_number, fileName, "week_number"),
    p10: toFiniteNumber(r.p10, fileName, "p10"),
    p50: toFiniteNumber(r.p50, fileName, "p50"),
    p90: toFiniteNumber(r.p90, fileName, "p90"),
    is_low_conf: toBoolean(r.is_low_conf, fileName, "is_low_conf"),
  }));
}

export async function loadProducts(): Promise<ProductRow[]> {
  const fileName = "products.csv";
  const rows = await fetchCsvRows(fileName);
  return rows.map((r) => ({
    sku_id: String(r.sku_id ?? ""),
    sku_name: String(r.sku_name ?? ""),
    category: String(r.category ?? ""),
    sub_category: String(r.sub_category ?? ""),
    launch_date: String(r.launch_date ?? ""),
    unit_price: toFiniteNumber(r.unit_price, fileName, "unit_price"),
    colour: String(r.colour ?? "").trim(),
    material: String(r.material ?? "").trim(),
    price_band: String(r.price_band ?? "").trim(),
    marketing_spend_flag: toFiniteNumber(r.marketing_spend_flag, fileName, "marketing_spend_flag"),
  }));
}

export async function loadSummary(): Promise<SummaryRow[]> {
  const fileName = "summary.csv";
  const rows = await fetchCsvRows(fileName);
  return rows.map((r) => ({
    sku_id: String(r.sku_id ?? "").trim(),
    p10_total: toFiniteNumber(r.p10_total, fileName, "p10_total"),
    p50_total: toFiniteNumber(r.p50_total, fileName, "p50_total"),
    p90_total: toFiniteNumber(r.p90_total, fileName, "p90_total"),
    buy_qty: toFiniteNumber(r.buy_qty, fileName, "buy_qty"),
    unsure_score: toFiniteNumber(r.unsure_score, fileName, "unsure_score"),
  }));
}

export async function loadHolidayWeekRows(): Promise<HolidayWeekRow[]> {
  const fileName = "holiday_weeks.csv";
  const rows = await fetchCsvRows(fileName);
  return rows.map((r) => ({
    week_start: String(r.week_start ?? "").trim(),
    diwali_week_flag: toFiniteNumber(r.diwali_week_flag, fileName, "diwali_week_flag"),
    festive_sale_flag: toFiniteNumber(r.festive_sale_flag, fileName, "festive_sale_flag"),
    eoss_sale_flag: toFiniteNumber(r.eoss_sale_flag, fileName, "eoss_sale_flag"),
    has_national_holiday: toFiniteNumber(r.has_national_holiday, fileName, "has_national_holiday"),
    wedding_season_flag: toFiniteNumber(r.wedding_season_flag, fileName, "wedding_season_flag"),
    holidays_in_week: String(r.holidays_in_week ?? "").trim(),
  }));
}

export async function loadHolidayLift(): Promise<HolidayLiftFile | null> {
  try {
    const res = await fetch(artifactUrl("holiday_lift.json"));
    if (!res.ok) return null;
    const json = (await res.json()) as HolidayLiftFile;
    if (!json || !Array.isArray(json.flags) || typeof json.by_subcategory !== "object") {
      return null;
    }
    return json;
  } catch {
    return null;
  }
}

export async function loadMetricsFinal(): Promise<MetricsFinal> {
  return fetchJson<MetricsFinal>("metrics_final.json");
}

export async function loadCalibration(): Promise<Record<string, unknown>> {
  return fetchJson<Record<string, unknown>>("calibration.json");
}

export async function loadDevHoldout(): Promise<Record<string, unknown>> {
  return fetchJson<Record<string, unknown>>("dev_holdout.json");
}

export async function loadNaiveRuleDev(): Promise<Record<string, unknown>> {
  return fetchJson<Record<string, unknown>>("naive_rule_dev.json");
}

export interface LoadedArtifacts {
  weekly: WeeklyRow[];
  buy: BuyRow[];
  explanations: ExplanationRow[];
  leastConfident: LeastConfidentRow[];
  devPredictions: DevPredictionRow[];
  products: ProductRow[];
  summary: SummaryRow[];
  holidayWeeks: HolidayWeekRow[];
  holidayLift: HolidayLiftFile | null;
  metricsFinal: MetricsFinal;
  calibration: Record<string, unknown>;
  devHoldout: Record<string, unknown>;
  naiveRuleDev: Record<string, unknown>;
}

export async function loadAll(): Promise<LoadedArtifacts> {
  const [
    weekly,
    buy,
    explanations,
    leastConfident,
    devPredictions,
    products,
    summary,
    holidayWeeks,
    holidayLift,
    metricsFinal,
    calibration,
    devHoldout,
    naiveRuleDev,
  ] = await Promise.all([
    loadWeeklyRows(),
    loadBuyRows(),
    loadExplanationRows(),
    loadLeastConfidentRows(),
    loadDevPredictions(),
    loadProducts(),
    loadSummary(),
    loadHolidayWeekRows(),
    loadHolidayLift(),
    loadMetricsFinal(),
    loadCalibration(),
    loadDevHoldout(),
    loadNaiveRuleDev(),
  ]);
  return {
    weekly,
    buy,
    explanations,
    leastConfident,
    devPredictions,
    products,
    summary,
    holidayWeeks,
    holidayLift,
    metricsFinal,
    calibration,
    devHoldout,
    naiveRuleDev,
  };
}
