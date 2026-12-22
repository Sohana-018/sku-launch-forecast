import assert from "node:assert/strict";
import test from "node:test";

import {
  addDaysIso,
  buildBreakdownData,
  buildWeeklyChartData,
  plainDriverLabel,
} from "./productDetail.ts";
import type { ExplanationRow, HolidayWeekRow, WeeklyRow } from "./types.ts";

test("addDaysIso computes weekly week_start dates matching launch_date + 7 * (week - 1)", () => {
  assert.equal(addDaysIso("2026-09-14", 0), "2026-09-14");
  assert.equal(addDaysIso("2026-09-14", 42), "2026-10-26");
  assert.equal(addDaysIso("2026-09-14", 49), "2026-11-02");
});

test("buildWeeklyChartData groups consecutive holiday weeks into one run with non-overlapping label", () => {
  const weekly: WeeklyRow[] = Array.from({ length: 8 }, (_, idx) => ({
    sku_id: "SKU-H",
    week_number: idx + 1,
    p10: 50,
    p50: 100,
    p90: 200,
  }));
  const holidays: HolidayWeekRow[] = [
    {
      week_start: "2026-10-19",
      diwali_week_flag: 0,
      festive_sale_flag: 1,
      eoss_sale_flag: 0,
      has_national_holiday: 0,
      wedding_season_flag: 0,
      holidays_in_week: "Dussehra",
    },
    {
      week_start: "2026-10-26",
      diwali_week_flag: 0,
      festive_sale_flag: 1,
      eoss_sale_flag: 0,
      has_national_holiday: 0,
      wedding_season_flag: 0,
      holidays_in_week: "",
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

  // 2026-09-14 launch -> weeks 6, 7, 8 hit 2026-10-19, 2026-10-26, 2026-11-02
  const res = buildWeeklyChartData(weekly, "SKU-H", "2026-09-14", holidays);
  assert.equal(res.points.length, 8);
  assert.ok(Math.abs(res.yMax - 230) < 1e-9);
  assert.equal(res.runs.length, 1);
  assert.equal(res.runs[0].startWeek, 6);
  assert.equal(res.runs[0].endWeek, 8);
  assert.equal(res.runs[0].label, "Dussehra, Festive sale, Diwali (weeks 6-8)");
  assert.equal(
    res.legendLine,
    "Amber band = holiday week. Week 6: Dussehra; Week 7: Festive sale; Week 8: Diwali.",
  );
});

test("buildWeeklyChartData builds repeated Diwali legend cleanly when two Diwali weeks are adjacent", () => {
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
  // 2026-10-12 launch -> week 3 = 2026-10-26, week 4 = 2026-11-02
  const res = buildWeeklyChartData(weekly, "SKU-D", "2026-10-12", holidays);
  assert.equal(res.runs.length, 1);
  assert.equal(res.runs[0].label, "Diwali (weeks 3-4)");
  assert.equal(res.legendLine, "Amber band = holiday week. Week 3: Diwali; Week 4: Diwali.");
});

test("buildBreakdownData builds 8 parts including negative drivers and largest reason sentence", () => {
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
  assert.equal(biggestSentence, "The biggest single reason is sales of the 5 most similar past products, about -273 units.");
  assert.ok(xDomain[0] < -273);
  assert.ok(xDomain[1] > 1068);
});
