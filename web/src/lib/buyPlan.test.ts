import assert from "node:assert/strict";
import test from "node:test";

import { costAtQuantity } from "./cost.ts";
import {
  buildBuyPlanCsv,
  computeBudgetOverage,
  computePlacedOrder,
  describeCostTradeoff,
  type OverrideRecord,
} from "./buyPlan.ts";
import type { ProductSummaryRow } from "./filters.ts";

const SAMPLE_ROW: ProductSummaryRow = {
  sku_id: "SKU-TEST-1",
  sku_name: "Test Kurta",
  category: "apparel",
  sub_category: "kurtas",
  launch_date: "2026-07-06",
  p10_total: 400,
  p50_total: 700,
  p90_total: 1000,
  buy_qty: 820,
  ratio_used: 1.23,
  is_low_conf: false,
  unsure_score: 22,
  pack_size: 1,
  min_order: 0,
};

test("computePlacedOrder applies ceil(qty / pack_size) * pack_size and min_order", () => {
  assert.equal(computePlacedOrder(820, 1, 0), 820);
  assert.equal(computePlacedOrder(821, 50, 0), 850);
  assert.equal(computePlacedOrder(120, 25, 200), 200);
  assert.equal(computePlacedOrder(0, 10, 0), 0);
});

test("describeCostTradeoff uses plain words without CU or CO symbols", () => {
  const cRec = costAtQuantity(820, 400, 700, 1000, 200, 80);
  const cLess = costAtQuantity(620, 400, 700, 1000, 200, 80);
  const cMore = costAtQuantity(1020, 400, 700, 1000, 200, 80);

  const fewerMsg = describeCostTradeoff(620, 820, cLess, cRec);
  assert.match(fewerMsg, /Ordering 200 fewer saves about .* in leftover stock and risks about .* in stockouts\./);
  assert.equal(/\b(CU|CO)\b/i.test(fewerMsg), false);

  const moreMsg = describeCostTradeoff(1020, 820, cMore, cRec);
  assert.match(moreMsg, /Ordering 200 more cuts expected stockout risk/);
  assert.equal(/\b(CU|CO)\b/i.test(moreMsg), false);
});

test("computeBudgetOverage compares cu * placedQty against cost budget", () => {
  // Budget 0 never fires.
  assert.equal(computeBudgetOverage(500, 0, 200), null);

  // Budget above orderCost (200 * 500 = 100,000) does not fire.
  assert.equal(computeBudgetOverage(500, 120_000, 200), null);

  // Budget exceeded by cost (100,000 > 87,600) even though placedQty (500) < 87,600.
  const exact = computeBudgetOverage(500, 87_600, 200);
  assert.ok(exact !== null);
  assert.equal(exact.orderCost, 100_000);
  assert.equal(exact.overageCost, 12_400);
  assert.equal(exact.overageUnits, 62);
  assert.equal(exact.message, "Over budget by 12,400, about 62 units.");

  // Non-multiple overage rounds unit figure up (ceil(overageCost / cu)).
  const fractional = computeBudgetOverage(500, 87_500, 200);
  assert.ok(fractional !== null);
  assert.equal(fractional.overageCost, 12_500);
  assert.equal(fractional.overageUnits, Math.ceil(12_500 / 200));
});

test("buildBuyPlanCsv preserves base columns and appends override + cost columns at the end", () => {
  const ov: OverrideRecord = {
    sku_id: "SKU-TEST-1",
    recommended: 820,
    your_qty: 830,
    difference: 10,
    ordered: 850,
    pack_size: 50,
    min_order: 200,
    cost_at_your_qty: 12345,
    cost_at_recommended: 11000,
    note: "pack adjusted",
  };
  const csv = buildBuyPlanCsv([SAMPLE_ROW], new Map([[SAMPLE_ROW.sku_id, ov]]), 200, 80, {
    "SKU-TEST-1": { decision: "override", note: "pack adjusted", at: "2026-12-22T10:00:00Z" },
  });
  const lines = csv.trim().split("\n");
  assert.equal(lines.length, 2);
  assert.equal(
    lines[0],
    "sku_id,buy_qty,p50_total,ratio_used,is_low_conf,planner_buy_qty,ordered_qty,pack_size,min_order,cost_at_planner_qty,cost_at_recommended,decision,note",
  );
  const cols = lines[1].split(",");
  assert.equal(cols[0], "SKU-TEST-1");
  assert.equal(cols[5], "830");
  assert.equal(cols[6], "850");
  assert.equal(cols[7], "50");
  assert.equal(cols[8], "200");
  assert.ok(Number(cols[9]) > 0);
  assert.ok(Number(cols[10]) > 0);
  assert.equal(cols[11], "override");
  assert.equal(cols[12], "pack adjusted");
});
