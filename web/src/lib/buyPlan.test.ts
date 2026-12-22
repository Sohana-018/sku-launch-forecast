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
  unit_price: 1349,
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

test("computeBudgetOverage compares unitPrice * placedQty against rupee budget", () => {
  // Budget 0 never fires.
  assert.equal(computeBudgetOverage(500, 0, 1349), null);

  // Budget above orderCost (1349 * 500 = 674,500) does not fire.
  assert.equal(computeBudgetOverage(500, 700_000, 1349), null);

  // Budget exceeded by rupee orderCost (1349 * 500 = 674,500 > 600,000).
  const exact = computeBudgetOverage(500, 600_000, 1349);
  assert.ok(exact !== null);
  assert.equal(exact.orderCost, 674_500);
  assert.equal(exact.overageCost, 74_500);
  assert.equal(exact.overageUnits, Math.ceil(74_500 / 1349));
  assert.equal(exact.message, "Over budget by 74,500, about 56 units.");

  // Exact multiple of unitPrice yields whole overageUnits.
  const mult = computeBudgetOverage(500, 671_802, 1349);
  assert.ok(mult !== null);
  assert.equal(mult.overageCost, 2_698);
  assert.equal(mult.overageUnits, 2);
});

test("buildBuyPlanCsv rounds both planner and recommended quantities and exposes placed recommendation", () => {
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
    "sku_id,buy_qty,p50_total,ratio_used,is_low_conf,planner_buy_qty,ordered_qty,recommended_ordered_qty,pack_size,min_order,cost_at_planner_qty,cost_at_recommended,decision,note",
  );
  const cols = lines[1].split(",");
  assert.equal(cols[0], "SKU-TEST-1");
  assert.equal(cols[5], "830");
  assert.equal(cols[6], "850");
  // Recommended 820 rounded to pack_size 50, floored at min_order 200 -> 850
  assert.equal(cols[7], "850");
  assert.equal(cols[8], "50");
  assert.equal(cols[9], "200");
  assert.equal(cols[10], cols[11]);
  assert.equal(cols[12], "override");
  assert.equal(cols[13], "pack adjusted");
});

test("buildBuyPlanCsv exercises pack_size 12 and min_order 24 rounding on both sides", () => {
  const packedRow: ProductSummaryRow = {
    ...SAMPLE_ROW,
    sku_id: "SKU-PACK-12",
    p10_total: 10,
    p50_total: 13,
    p90_total: 30,
    buy_qty: 13,
    pack_size: 12,
    min_order: 24,
  };
  const ov: OverrideRecord = {
    sku_id: packedRow.sku_id,
    recommended: 13,
    your_qty: 25,
    difference: 12,
    ordered: computePlacedOrder(25, 12, 24),
    pack_size: 12,
    min_order: 24,
    cost_at_your_qty: 0,
    cost_at_recommended: 0,
    note: "",
  };
  const csv = buildBuyPlanCsv([packedRow], new Map([[packedRow.sku_id, ov]]), 200, 80);
  const cols = csv.trim().split("\n")[1].split(",");
  assert.equal(cols[1], "13"); // raw buy_qty
  assert.equal(cols[5], "25"); // raw planner_buy_qty
  assert.equal(cols[6], "36"); // computePlacedOrder(25, 12, 24)
  assert.equal(cols[7], "24"); // computePlacedOrder(13, 12, 24)

  const expectedPlanner = Math.round(costAtQuantity(36, 10, 13, 30, 200, 80).expected_cost);
  const expectedRec = Math.round(costAtQuantity(24, 10, 13, 30, 200, 80).expected_cost);
  assert.equal(Number(cols[10]), expectedPlanner);
  assert.equal(Number(cols[11]), expectedRec);
});
