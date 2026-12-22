import assert from "node:assert/strict";
import test from "node:test";

import { computePlacedOrder } from "./buyPlan.ts";
import { costAtQuantity, type CostBreakdown } from "./cost.ts";

interface CostCase {
  name: string;
  qty: number;
  p10: number;
  p50: number;
  p90: number;
  cu: number;
  co: number;
  expected: CostBreakdown;
}

// Expected values generated directly from FULL_CODE/decision.py:cost_at_quantity().
const PYTHON_PINNED_CASES: readonly CostCase[] = [
  {
    name: "zero_qty",
    qty: 0,
    p10: 100.0,
    p50: 200.0,
    p90: 350.0,
    cu: 200.0,
    co: 80.0,
    expected: {
      expected_cost: 43000.0,
      stockout_cost: 43000.0,
      leftover_cost: 0.0,
      expected_shortfall: 215.0,
      expected_leftover: 0.0,
    },
  },
  {
    name: "negative_qty",
    qty: -15,
    p10: 100.0,
    p50: 200.0,
    p90: 350.0,
    cu: 200.0,
    co: 80.0,
    expected: {
      expected_cost: 43000.0,
      stockout_cost: 43000.0,
      leftover_cost: 0.0,
      expected_shortfall: 215.0,
      expected_leftover: 0.0,
    },
  },
  {
    name: "below_p10",
    qty: 60,
    p10: 100.0,
    p50: 200.0,
    p90: 350.0,
    cu: 200.0,
    co: 80.0,
    expected: {
      expected_cost: 31000.0,
      stockout_cost: 31000.0,
      leftover_cost: 0.0,
      expected_shortfall: 155.0,
      expected_leftover: 0.0,
    },
  },
  {
    name: "inside_lower_band",
    qty: 140,
    p10: 100.0,
    p50: 200.0,
    p90: 350.0,
    cu: 200.0,
    co: 80.0,
    expected: {
      expected_cost: 17016.0,
      stockout_cost: 16440.0,
      leftover_cost: 576.0,
      expected_shortfall: 82.2,
      expected_leftover: 7.199999999999999,
    },
  },
  {
    name: "at_p50",
    qty: 200,
    p10: 100.0,
    p50: 200.0,
    p90: 350.0,
    cu: 200.0,
    co: 80.0,
    expected: {
      expected_cost: 11400.0,
      stockout_cost: 9000.0,
      leftover_cost: 2400.0,
      expected_shortfall: 45.0,
      expected_leftover: 30.0,
    },
  },
  {
    name: "inside_upper_band",
    qty: 280,
    p10: 100.0,
    p50: 200.0,
    p90: 350.0,
    cu: 200.0,
    co: 80.0,
    expected: {
      expected_cost: 8989.333333333332,
      stockout_cost: 2706.666666666666,
      leftover_cost: 6282.666666666666,
      expected_shortfall: 13.533333333333331,
      expected_leftover: 78.53333333333333,
    },
  },
  {
    name: "above_p90",
    qty: 500,
    p10: 100.0,
    p50: 200.0,
    p90: 350.0,
    cu: 200.0,
    co: 80.0,
    expected: {
      expected_cost: 22800.0,
      stockout_cost: 0.0,
      leftover_cost: 22800.0,
      expected_shortfall: 0.0,
      expected_leftover: 285.0,
    },
  },
  {
    name: "degenerate_equal",
    qty: 175,
    p10: 200.0,
    p50: 200.0,
    p90: 200.0,
    cu: 200.0,
    co: 80.0,
    expected: {
      expected_cost: 5000.0,
      stockout_cost: 5000.0,
      leftover_cost: 0.0,
      expected_shortfall: 25.0,
      expected_leftover: 0.0,
    },
  },
  {
    name: "custom_weights",
    qty: 1751,
    p10: 780.4,
    p50: 1419.38,
    p90: 2890.1,
    cu: 150.0,
    co: 120.0,
    expected: {
      expected_cost: 88249.18360476501,
      stockout_cost: 43554.12422486945,
      leftover_cost: 44695.05937989556,
      expected_shortfall: 290.3608281657963,
      expected_leftover: 372.4588281657963,
    },
  },
];

function assertClose(actual: number, expected: number, label: string): void {
  const diff = Math.abs(actual - expected);
  assert.ok(diff <= 1e-9, `${label}: expected ${expected}, got ${actual} (diff=${diff})`);
}

for (const tc of PYTHON_PINNED_CASES) {
  test(`costAtQuantity matches Python reference for ${tc.name}`, () => {
    const got = costAtQuantity(tc.qty, tc.p10, tc.p50, tc.p90, tc.cu, tc.co);
    assertClose(got.expected_cost, tc.expected.expected_cost, "expected_cost");
    assertClose(got.stockout_cost, tc.expected.stockout_cost, "stockout_cost");
    assertClose(got.leftover_cost, tc.expected.leftover_cost, "leftover_cost");
    assertClose(got.expected_shortfall, tc.expected.expected_shortfall, "expected_shortfall");
    assertClose(got.expected_leftover, tc.expected.expected_leftover, "expected_leftover");
  });
}

test("costAtQuantity at placed order applies pack_size 12 and min_order 24 for both recommendation and planner", () => {
  const placedRec = computePlacedOrder(13, 12, 24);
  const placedPlanner = computePlacedOrder(25, 12, 24);
  assert.equal(placedRec, 24);
  assert.equal(placedPlanner, 36);

  const costAtRawRec = costAtQuantity(13, 10, 15, 30);
  const costAtPlacedRec = costAtQuantity(placedRec, 10, 15, 30);
  const costAtPlacedPlanner = costAtQuantity(placedPlanner, 10, 15, 30);
  assert.notEqual(costAtPlacedRec.expected_cost, costAtRawRec.expected_cost);
  assert.ok(costAtPlacedPlanner.expected_cost > costAtPlacedRec.expected_cost);
});
