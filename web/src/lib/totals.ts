import type { ProductSummaryRow } from "./filters.ts";
import type { ExplanationRow } from "./types.ts";

export interface ExpectedRowLike {
  p50_total: number;
}

export interface BuyRowLike {
  buy_qty: number;
}

export interface WeeklyP50Like {
  p50: number;
}

export type ExplanationPartsLike = Pick<
  ExplanationRow,
  | "base_units"
  | "analogue_blend_units"
  | "driver_1_units"
  | "driver_2_units"
  | "driver_3_units"
  | "driver_4_units"
  | "driver_5_units"
  | "other_drivers_units"
>;

export interface HeadlineTotals {
  productCount: number;
  expectedTotal: number;
  buyTotal: number;
  buyLift: number;
  lowConfCount: number;
  lowConfShare: number;
  topRow: ProductSummaryRow | undefined;
}

function finiteOrZero(n: number): number {
  return Number.isFinite(n) ? n : 0;
}

/**
 * Sum unrounded expected 8-week demand across rows; caller rounds once for display.
 */
export function sumExpected(rows: readonly ExpectedRowLike[]): number {
  let total = 0;
  for (const row of rows) {
    total += finiteOrZero(row.p50_total);
  }
  return total;
}

/**
 * Sum unrounded buy quantities across rows; caller rounds once for display.
 */
export function sumBuy(rows: readonly BuyRowLike[]): number {
  let total = 0;
  for (const row of rows) {
    total += finiteOrZero(row.buy_qty);
  }
  return total;
}

/**
 * Sum the eight unrounded explanation components for one SKU.
 */
export function sumParts(explanation: ExplanationPartsLike): number {
  return (
    finiteOrZero(explanation.base_units) +
    finiteOrZero(explanation.analogue_blend_units) +
    finiteOrZero(explanation.driver_1_units) +
    finiteOrZero(explanation.driver_2_units) +
    finiteOrZero(explanation.driver_3_units) +
    finiteOrZero(explanation.driver_4_units) +
    finiteOrZero(explanation.driver_5_units) +
    finiteOrZero(explanation.other_drivers_units)
  );
}

/**
 * Sum unrounded weekly p50 values; caller rounds once for display.
 */
export function sumWeekly(weeklyRows: readonly WeeklyP50Like[]): number {
  let total = 0;
  for (const row of weeklyRows) {
    total += finiteOrZero(row.p50);
  }
  return total;
}

/**
 * Compute headline portfolio metrics from unrounded row values.
 */
export function headline(rows: readonly ProductSummaryRow[]): HeadlineTotals {
  const expectedTotal = sumExpected(rows);
  const buyTotal = sumBuy(rows);
  let lowConfCount = 0;
  let topRow: ProductSummaryRow | undefined;

  for (const row of rows) {
    if (row.is_low_conf) lowConfCount += 1;
    if (!topRow || row.p50_total > topRow.p50_total) {
      topRow = row;
    }
  }

  const productCount = rows.length;
  const buyLift = expectedTotal > 0 ? (buyTotal - expectedTotal) / expectedTotal : 0;
  const lowConfShare = productCount > 0 ? lowConfCount / productCount : 0;

  return {
    productCount,
    expectedTotal,
    buyTotal,
    buyLift,
    lowConfCount,
    lowConfShare,
    topRow,
  };
}
