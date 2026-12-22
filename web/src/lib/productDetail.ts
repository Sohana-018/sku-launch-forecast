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
  diwali_week_flag: number;
  festive_sale_flag: number;
  eoss_sale_flag: number;
  has_national_holiday: number;
  wedding_season_flag: number;
  periodLabels: string[];
}

export interface HolidayRun {
  index: number;
  startWeek: number;
  endWeek: number;
  x1: number;
  x2: number;
  names: string[];
  label: string;
  row: 0 | 1;
}

export interface BreakdownPart {
  key: string;
  label: string;
  plainLabel: string;
  units: number;
  formattedUnits: string;
}

const FLAG_PERIOD_LABELS: readonly [keyof HolidayWeekRow, string][] = [
  ["diwali_week_flag", "Diwali week"],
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

function extractNamedHolidays(hw: HolidayWeekRow | undefined): string[] {
  if (!hw) return [];
  return hw.holidays_in_week
    .split(";")
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

function extractPeriodLabels(hw: HolidayWeekRow | undefined): string[] {
  if (!hw) return [];
  return FLAG_PERIOD_LABELS.filter(([col]) => Number(hw[col]) !== 0).map(([, label]) => label);
}

export function shouldNumberHolidayRuns(runs: readonly HolidayRun[], plotWidthPx: number): boolean {
  if (runs.length === 0 || plotWidthPx <= 0) return false;
  const pxPerUnit = plotWidthPx / 8; // domain [0.5, 8.5] has width 8
  const charWidth = 6.2; // approx glyph width at fontSize 11 fontWeight 600
  const spansByRow: Record<0 | 1, Array<{ left: number; right: number }>> = { 0: [], 1: [] };

  for (const run of runs) {
    const labelW = run.label.length * charWidth + 8;
    const x1Px = (run.x1 - 0.5) * pxPerUnit;
    const x2Px = (run.x2 - 0.5) * pxPerUnit;
    const rightAligned = run.startWeek >= 6;
    const left = rightAligned ? x2Px - 4 - labelW : x1Px + 4;
    const right = rightAligned ? x2Px - 4 : x1Px + 4 + labelW;
    if (left < 0 || right > plotWidthPx) {
      return true;
    }
    for (const prev of spansByRow[run.row]) {
      if (Math.max(prev.left, left) < Math.min(prev.right, right) + 8) {
        return true;
      }
    }
    spansByRow[run.row].push({ left, right });
  }
  return false;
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
    const hw = hwByDate.get(weekStart);
    const holidayNames = extractNamedHolidays(hw);
    const periodLabels = extractPeriodLabels(hw);
    return {
      week_number: r.week_number,
      weekLabel: `Week ${r.week_number}`,
      week_start: weekStart,
      p10: r.p10,
      p50: r.p50,
      p90: r.p90,
      bandRange: [r.p10, r.p90],
      // Only shade weeks that carry a named holiday in holidays_in_week; keep flags on point metadata.
      isHoliday: holidayNames.length > 0,
      holidayNames,
      holidayLabel: holidayNames.join(", "),
      diwali_week_flag: hw ? Number(hw.diwali_week_flag) : 0,
      festive_sale_flag: hw ? Number(hw.festive_sale_flag) : 0,
      eoss_sale_flag: hw ? Number(hw.eoss_sale_flag) : 0,
      has_national_holiday: hw ? Number(hw.has_national_holiday) : 0,
      wedding_season_flag: hw ? Number(hw.wedding_season_flag) : 0,
      periodLabels,
    };
  });

  const runs: HolidayRun[] = [];
  let activeRun: { startWeek: number; endWeek: number; nameSet: Set<string> } | null = null;

  const flushRun = () => {
    if (!activeRun) return;
    const names = Array.from(activeRun.nameSet);
    const spanSuffix =
      activeRun.endWeek > activeRun.startWeek
        ? ` (weeks ${activeRun.startWeek}-${activeRun.endWeek})`
        : "";
    const idx = runs.length;
    runs.push({
      index: idx,
      startWeek: activeRun.startWeek,
      endWeek: activeRun.endWeek,
      x1: activeRun.startWeek - 0.45,
      x2: activeRun.endWeek + 0.45,
      names,
      label: `${names.join(", ")}${spanSuffix}`,
      row: (idx % 2) as 0 | 1,
    });
    activeRun = null;
  };

  for (const pt of points) {
    if (pt.isHoliday) {
      if (activeRun && pt.week_number === activeRun.endWeek + 1) {
        activeRun.endWeek = pt.week_number;
        for (const n of pt.holidayNames) activeRun.nameSet.add(n);
      } else {
        flushRun();
        activeRun = {
          startWeek: pt.week_number,
          endWeek: pt.week_number,
          nameSet: new Set(pt.holidayNames),
        };
      }
    } else {
      flushRun();
    }
  }
  flushRun();

  const flaggedParts = points
    .filter((pt) => pt.isHoliday)
    .map((pt) => `Week ${pt.week_number}: ${pt.holidayLabel}`);
  const retailOnlyParts = points
    .filter((pt) => !pt.isHoliday && pt.periodLabels.length > 0)
    .map((pt) => `Week ${pt.week_number}: ${pt.periodLabels.join(", ")}`);

  let legendLine =
    flaggedParts.length > 0
      ? `Amber band = holiday week. ${flaggedParts.join("; ")}.`
      : "No named holidays in the first 8 weeks.";

  if (retailOnlyParts.length > 0) {
    legendLine += ` Retail flags: ${retailOnlyParts.join("; ")}.`;
  }

  return {
    points,
    runs,
    yMax: maxP90 > 0 ? 1.15 * maxP90 : 10,
    legendLine,
  };
}

export function buildHolidayLegendLine(
  points: readonly WeeklyChartPoint[],
  runs: readonly HolidayRun[],
  numbered: boolean,
): string {
  const retailOnlyParts = points
    .filter((pt) => !pt.isHoliday && pt.periodLabels.length > 0)
    .map((pt) => `Week ${pt.week_number}: ${pt.periodLabels.join(", ")}`);
  const retailSuffix =
    retailOnlyParts.length > 0 ? ` Retail flags: ${retailOnlyParts.join("; ")}.` : "";

  if (runs.length === 0) {
    return `No named holidays in the first 8 weeks.${retailSuffix}`;
  }

  if (numbered) {
    const runDescriptions = runs.map((run) => {
      const span =
        run.endWeek > run.startWeek
          ? `Weeks ${run.startWeek}-${run.endWeek}`
          : `Week ${run.startWeek}`;
      return `(${run.index + 1}) ${span}: ${run.names.join(", ")}`;
    });
    return `Amber band = holiday week. ${runDescriptions.join("; ")}.${retailSuffix}`;
  }

  const flaggedParts = points
    .filter((pt) => pt.isHoliday)
    .map((pt) => `Week ${pt.week_number}: ${pt.holidayLabel}`);
  return `Amber band = holiday week. ${flaggedParts.join("; ")}.${retailSuffix}`;
}

export function buildBreakdownData(explanation: ExplanationRow): {
  parts: BreakdownPart[];
  biggestSentence: string;
  xDomain: [number, number];
} {
  const rawParts: { key: string; label: string; plainLabel: string; units: number }[] = [
    {
      key: "analogue_blend_units",
      label: "Sales of similar past products (half of the forecast)",
      plainLabel: "sales of similar past products (half of the forecast)",
      units: explanation.analogue_blend_units,
    },
    {
      key: "base_units",
      label: "Typical starting point for any product",
      plainLabel: "typical starting point for any product",
      units: explanation.base_units,
    },
    {
      key: "driver_1",
      label: `#1: ${plainDriverLabel(explanation.driver_1_name)}`,
      plainLabel: plainDriverLabel(explanation.driver_1_name),
      units: explanation.driver_1_units,
    },
    {
      key: "driver_2",
      label: `#2: ${plainDriverLabel(explanation.driver_2_name)}`,
      plainLabel: plainDriverLabel(explanation.driver_2_name),
      units: explanation.driver_2_units,
    },
    {
      key: "driver_3",
      label: `#3: ${plainDriverLabel(explanation.driver_3_name)}`,
      plainLabel: plainDriverLabel(explanation.driver_3_name),
      units: explanation.driver_3_units,
    },
    {
      key: "driver_4",
      label: `#4: ${plainDriverLabel(explanation.driver_4_name)}`,
      plainLabel: plainDriverLabel(explanation.driver_4_name),
      units: explanation.driver_4_units,
    },
    {
      key: "driver_5",
      label: `#5: ${plainDriverLabel(explanation.driver_5_name)}`,
      plainLabel: plainDriverLabel(explanation.driver_5_name),
      units: explanation.driver_5_units,
    },
    {
      key: "other_drivers_units",
      label: "All other factors",
      plainLabel: "all other factors",
      units: explanation.other_drivers_units,
    },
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
  const biggestSentence =
    biggest.units < 0
      ? `The biggest single reason is ${biggest.plainLabel}, takes away about ${formatUnits(Math.abs(biggest.units))} units.`
      : `The biggest single reason is ${biggest.plainLabel}, adds about ${formatUnits(biggest.units)} units.`;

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
