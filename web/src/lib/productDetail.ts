import { formatSignedUnits, formatUnits } from "./format.ts";
import type { ExplanationRow, HolidayWeekRow, WeeklyRow } from "./types.ts";

export interface WeeklyChartPoint {
  week_number: number;
  weekLabel: string;
  week_start: string;
  p10: number;
  p50: number;
  p90: number;
  bandRange: [number, number];
  isHoliday: boolean;
  holidayNames: string[];
  holidayLabel: string;
}

export interface HolidayRun {
  startWeek: number;
  endWeek: number;
  x1: number;
  x2: number;
  names: string[];
  label: string;
}

export interface BreakdownPart {
  key: string;
  label: string;
  units: number;
  formattedUnits: string;
}

const FLAG_FALLBACK_LABELS: readonly [keyof HolidayWeekRow, string][] = [
  ["diwali_week_flag", "Diwali"],
  ["festive_sale_flag", "Festive sale"],
  ["eoss_sale_flag", "End-of-season sale"],
  ["has_national_holiday", "National holiday"],
  ["wedding_season_flag", "Wedding season"],
];

const PLAIN_DRIVER_NAMES: Readonly<Record<string, string>> = {
  analogue_blend: "sales of the 5 most similar past products",
  price_inr_scaled: "price compared with others in its sub-category",
  launch_month_sin: "launch month",
  launch_month_cos: "launch month",
  marketing_spend_flag: "marketing campaign",
  week_number: "week after launch",
};

const ONE_HOT_PREFIXES: readonly [string, string][] = [
  ["sub_category_", "sub-category"],
  ["brand_tier_", "brand tier"],
  ["price_band_", "price band"],
  ["category_", "category"],
  ["colour_", "colour"],
  ["material_", "material"],
];

export function plainDriverLabel(feature: string): string {
  const name = feature.trim();
  if (name in PLAIN_DRIVER_NAMES) {
    return PLAIN_DRIVER_NAMES[name];
  }
  for (const [prefix, kind] of ONE_HOT_PREFIXES) {
    if (name.startsWith(prefix)) {
      const raw = name.slice(prefix.length);
      const plain = raw === "t_shirts" ? "t-shirts" : raw.replaceAll("_", " ").trim();
      return `${kind}: ${plain}`;
    }
  }
  return name.replaceAll("_", " ").trim();
}

export function addDaysIso(isoDate: string, days: number): string {
  const parts = isoDate.trim().split("-");
  if (parts.length !== 3) return "";
  const y = Number(parts[0]);
  const m = Number(parts[1]);
  const d = Number(parts[2]);
  if (!Number.isInteger(y) || !Number.isInteger(m) || !Number.isInteger(d)) return "";
  const dt = new Date(Date.UTC(y, m - 1, d + days));
  return Number.isNaN(dt.getTime()) ? "" : dt.toISOString().slice(0, 10);
}

function extractHolidayNames(hw: HolidayWeekRow | undefined): { isHoliday: boolean; names: string[] } {
  if (!hw) return { isHoliday: false, names: [] };
  const explicitNames = hw.holidays_in_week
    .split(";")
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  const activeFlags = FLAG_FALLBACK_LABELS.filter(([col]) => Number(hw[col]) !== 0).map(([, label]) => label);
  const isHoliday = explicitNames.length > 0 || activeFlags.length > 0;
  if (!isHoliday) return { isHoliday: false, names: [] };
  const names = explicitNames.length > 0 ? explicitNames : [activeFlags[0]];
  return { isHoliday: true, names };
}

export function buildWeeklyChartData(
  weeklyRows: readonly WeeklyRow[],
  skuId: string,
  launchDate: string,
  holidayWeeks: readonly HolidayWeekRow[],
): {
  points: WeeklyChartPoint[];
  runs: HolidayRun[];
  yMax: number;
  legendLine: string;
} {
  const hwByDate = new Map<string, HolidayWeekRow>(holidayWeeks.map((hw) => [hw.week_start, hw]));
  const skuRows = weeklyRows
    .filter((r) => r.sku_id === skuId)
    .sort((a, b) => a.week_number - b.week_number);

  let maxP90 = 0;
  const points: WeeklyChartPoint[] = skuRows.map((r) => {
    if (r.p90 > maxP90) maxP90 = r.p90;
    const weekStart = addDaysIso(launchDate, 7 * (r.week_number - 1));
    const info = extractHolidayNames(hwByDate.get(weekStart));
    return {
      week_number: r.week_number,
      weekLabel: `Week ${r.week_number}`,
      week_start: weekStart,
      p10: r.p10,
      p50: r.p50,
      p90: r.p90,
      bandRange: [r.p10, r.p90],
      isHoliday: info.isHoliday,
      holidayNames: info.names,
      holidayLabel: info.names.join(", "),
    };
  });

  const runs: HolidayRun[] = [];
  let activeRun: { startWeek: number; endWeek: number; nameSet: Set<string> } | null = null;

  for (const pt of points) {
    if (pt.isHoliday) {
      if (activeRun && pt.week_number === activeRun.endWeek + 1) {
        activeRun.endWeek = pt.week_number;
        for (const n of pt.holidayNames) activeRun.nameSet.add(n);
      } else {
        if (activeRun) {
          const names = Array.from(activeRun.nameSet);
          const spanSuffix =
            activeRun.endWeek > activeRun.startWeek
              ? ` (weeks ${activeRun.startWeek}-${activeRun.endWeek})`
              : "";
          runs.push({
            startWeek: activeRun.startWeek,
            endWeek: activeRun.endWeek,
            x1: activeRun.startWeek - 0.45,
            x2: activeRun.endWeek + 0.45,
            names,
            label: `${names.join(", ")}${spanSuffix}`,
          });
        }
        activeRun = {
          startWeek: pt.week_number,
          endWeek: pt.week_number,
          nameSet: new Set(pt.holidayNames),
        };
      }
    } else if (activeRun) {
      const names = Array.from(activeRun.nameSet);
      const spanSuffix =
        activeRun.endWeek > activeRun.startWeek
          ? ` (weeks ${activeRun.startWeek}-${activeRun.endWeek})`
          : "";
      runs.push({
        startWeek: activeRun.startWeek,
        endWeek: activeRun.endWeek,
        x1: activeRun.startWeek - 0.45,
        x2: activeRun.endWeek + 0.45,
        names,
        label: `${names.join(", ")}${spanSuffix}`,
      });
      activeRun = null;
    }
  }
  if (activeRun) {
    const names = Array.from(activeRun.nameSet);
    const spanSuffix =
      activeRun.endWeek > activeRun.startWeek
        ? ` (weeks ${activeRun.startWeek}-${activeRun.endWeek})`
        : "";
    runs.push({
      startWeek: activeRun.startWeek,
      endWeek: activeRun.endWeek,
      x1: activeRun.startWeek - 0.45,
      x2: activeRun.endWeek + 0.45,
      names,
      label: `${names.join(", ")}${spanSuffix}`,
    });
  }

  const flaggedParts = points
    .filter((pt) => pt.isHoliday)
    .map((pt) => `Week ${pt.week_number}: ${pt.holidayLabel}`);
  const legendLine =
    flaggedParts.length > 0
      ? `Amber band = holiday week. ${flaggedParts.join("; ")}.`
      : "No holiday flags in the first 8 weeks.";

  return {
    points,
    runs,
    yMax: maxP90 > 0 ? 1.15 * maxP90 : 10,
    legendLine,
  };
}

export function buildBreakdownData(explanation: ExplanationRow): {
  parts: BreakdownPart[];
  biggestSentence: string;
  xDomain: [number, number];
} {
  const rawParts: { key: string; label: string; units: number }[] = [
    { key: "analogue_blend_units", label: "Sales of similar past products", units: explanation.analogue_blend_units },
    { key: "base_units", label: "Typical starting point", units: explanation.base_units },
    { key: "driver_1", label: plainDriverLabel(explanation.driver_1_name), units: explanation.driver_1_units },
    { key: "driver_2", label: plainDriverLabel(explanation.driver_2_name), units: explanation.driver_2_units },
    { key: "driver_3", label: plainDriverLabel(explanation.driver_3_name), units: explanation.driver_3_units },
    { key: "driver_4", label: plainDriverLabel(explanation.driver_4_name), units: explanation.driver_4_units },
    { key: "driver_5", label: plainDriverLabel(explanation.driver_5_name), units: explanation.driver_5_units },
    { key: "other_drivers_units", label: "All other factors", units: explanation.other_drivers_units },
  ];

  const parts: BreakdownPart[] = rawParts.map((p) => ({
    ...p,
    formattedUnits: formatSignedUnits(p.units),
  }));

  const driversOnly = rawParts.slice(2, 7);
  let biggest = driversOnly[0];
  for (const d of driversOnly) {
    if (Math.abs(d.units) > Math.abs(biggest.units)) {
      biggest = d;
    }
  }
  const biggestUnitsText = biggest.units < 0 ? formatSignedUnits(biggest.units) : formatUnits(biggest.units);
  const biggestSentence = `The biggest single reason is ${biggest.label}, about ${biggestUnitsText} units.`;

  let minVal = 0;
  let maxVal = 0;
  for (const p of rawParts) {
    if (p.units < minVal) minVal = p.units;
    if (p.units > maxVal) maxVal = p.units;
  }
  const span = Math.max(10, maxVal - minVal);
  const pad = 0.18 * span;
  const domainMin = minVal < 0 ? minVal - pad : 0;
  const domainMax = maxVal > 0 ? maxVal + pad : 10;

  return {
    parts,
    biggestSentence,
    xDomain: [domainMin, domainMax],
  };
}
