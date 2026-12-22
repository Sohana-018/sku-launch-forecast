import assert from "node:assert/strict";
import test from "node:test";

import {
  addDaysIso,
  buildBreakdownData,
  buildHolidayLegendLine,
  buildWeeklyChartData,
  plainDriverLabel,
  shouldNumberHolidayRuns,
} from "./productDetail.ts";
import type { ExplanationRow, HolidayWeekRow, WeeklyRow } from "./types.ts";

test("addDaysIso computes weekly week_start dates matching launch_date + 7 * (week - 1)", () => {
  assert.equal(addDaysIso("2026-09-14", 0), "2026-09-14");
  assert.equal(addDaysIso("2026-09-14", 42), "2026-10-26");
  assert.equal(addDaysIso("2026-09-14", 49), "2026-11-02");
});

test("buildWeeklyChartData shades only named holiday weeks while keeping flags on week metadata", () => {
  const weekly: WeeklyRow[] = Array.from({ length: 8 }, (_, idx) => ({
    sku_id: "SKU-0LNJNANY",
    week_number: idx + 1,
    p10: 50,
    p50: 100,
    p90: 200,
  }));
  const holidays: HolidayWeekRow[] = [
    {
      week_start: "2026-07-06",
      diwali_week_flag: 0,
      festive_sale_flag: 0,
      eoss_sale_flag: 1,
      has_national_holiday: 0,
      wedding_season_flag: 0,
      holidays_in_week: "",
    },
    {
      week_start: "2026-08-10",
      diwali_week_flag: 0,
      festive_sale_flag: 0,
      eoss_sale_flag: 0,
      has_national_holiday: 1,
      wedding_season_flag: 0,
      holidays_in_week: "Independence Day",
    },
    {
      week_start: "2026-08-24",
      diwali_week_flag: 0,
      festive_sale_flag: 0,
      eoss_sale_flag: 0,
      has_national_holiday: 0,
      wedding_season_flag: 0,
      holidays_in_week: "Onam (Thiruvonam); Raksha Bandhan",
    },
  ];

  // 2026-07-06 launch: Week 1 has eoss_sale_flag=1 (no holiday band), Week 6 & Week 8 are shaded runs.
  const res = buildWeeklyChartData(weekly, "SKU-0LNJNANY", "2026-07-06", holidays);
  assert.equal(res.points.length, 8);
  assert.ok(Math.abs(res.yMax - 230) < 1e-9);
  assert.equal(res.points[0].isHoliday, false);
  assert.equal(res.points[0].eoss_sale_flag, 1);
  assert.deepEqual(res.points[0].periodLabels, ["End-of-season sale"]);

  assert.equal(res.runs.length, 2);
  assert.equal(res.runs[0].index, 0);
  assert.equal(res.runs[0].row, 0);
  assert.equal(res.runs[0].startWeek, 6);
  assert.equal(res.runs[0].label, "Independence Day");

  assert.equal(res.runs[1].index, 1);
  assert.equal(res.runs[1].row, 1);
  assert.equal(res.runs[1].startWeek, 8);
  assert.equal(res.runs[1].label, "Onam (Thiruvonam), Raksha Bandhan");

  // On very narrow plot width where label overflows bounds, fallback numbers runs on bands & legend.
  assert.equal(shouldNumberHolidayRuns(res.runs, 180), true);
  assert.equal(shouldNumberHolidayRuns(res.runs, 600), false);
  assert.equal(
    buildHolidayLegendLine(res.points, res.runs, true),
    "Amber band = holiday week. (1) Week 6: Independence Day; (2) Week 8: Onam (Thiruvonam), Raksha Bandhan. Retail flags: Week 1: End-of-season sale.",
  );
});

test("buildWeeklyChartData groups consecutive named Diwali weeks and formats plain legend", () => {
  const weekly: WeeklyRow[] = Array.from({ length: 8 }, (_, idx) => ({
    sku_id: "SKU-D",
    week_number: idx + 1,
    p10: 40,
    p50: 80,
    p90: 150,
  }));
  const holidays: HolidayWeekRow[] = [
    {
      week_start: "2026-10-26",
      diwali_week_flag: 1,
      festive_sale_flag: 1,
      eoss_sale_flag: 0,
      has_national_holiday: 0,
      wedding_season_flag: 0,
      holidays_in_week: "Diwali",
    },
    {
      week_start: "2026-11-02",
      diwali_week_flag: 1,
      festive_sale_flag: 1,
      eoss_sale_flag: 0,
      has_national_holiday: 0,
      wedding_season_flag: 0,
      holidays_in_week: "Diwali",
    },
  ];
  const res = buildWeeklyChartData(weekly, "SKU-D", "2026-10-12", holidays);
  assert.equal(res.runs.length, 1);
  assert.equal(res.runs[0].label, "Diwali (weeks 3-4)");
  assert.equal(buildHolidayLegendLine(res.points, res.runs, false), "Amber band = holiday week. Week 3: Diwali; Week 4: Diwali.");
});

test("buildBreakdownData uses app.py labels and takes-away wording for negative biggest driver", () => {
  const expl: ExplanationRow = {
    sku_id: "SKU-4ESQNWCZ",
    p50_total: 1353.87,
    analogue_blend_units: 784.32,
    base_units: 1067.64,
    driver_1_name: "analogue_blend",
    driver_1_units: -273.01,
    driver_2_name: "price_inr_scaled",
    driver_2_units: -150.49,
    driver_3_name: "brand_tier_private_label",
    driver_3_units: -34.94,
    driver_4_name: "sub_category_t_shirts",
    driver_4_units: -14.59,
    driver_5_name: "marketing_spend_flag",
    driver_5_units: -7.59,
    other_drivers_units: -17.45,
    plain_statement: "",
  };

  assert.equal(plainDriverLabel("sub_category_t_shirts"), "sub-category: t-shirts");
  const { parts, biggestSentence, xDomain } = buildBreakdownData(expl);
  assert.equal(parts.length, 8);
  assert.equal(parts[0].label, "Sales of similar past products (half of the forecast)");
  assert.equal(parts[2].label, "#1: sales of the 5 most similar past products");
  assert.equal(
    biggestSentence,
    "The biggest single reason is sales of the 5 most similar past products, takes away about 273 units.",
  );
  assert.ok(xDomain[0] < -273);
  assert.ok(xDomain[1] > 1068);
});
