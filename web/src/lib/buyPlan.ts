import { costAtQuantity, type CostBreakdown } from "./cost.ts";
import type { DecisionsMap } from "./decisions.ts";
import type { ProductSummaryRow } from "./filters.ts";
import { formatCost, formatUnits, roundCost, roundUnits } from "./format.ts";

export const BUY_EXPORT_FILENAME = "buy_plan_with_overrides.csv";

export interface OverrideRecord {
  sku_id: string;
  recommended: number;
  your_qty: number;
  difference: number;
  ordered: number;
  pack_size: number;
  min_order: number;
  cost_at_your_qty: number;
  cost_at_recommended: number;
  note: string;
}

export interface BudgetOverage {
  orderCost: number;
  overageCost: number;
  overageUnits: number;
  message: string;
}

export function sanitizePackSize(raw: number): number {
  if (!Number.isFinite(raw) || raw < 1) return 1;
  return Math.max(1, roundUnits(raw));
}

export function sanitizeMinOrder(raw: number): number {
  if (!Number.isFinite(raw) || raw < 0) return 0;
  return Math.max(0, roundUnits(raw));
}

export function sanitizeQty(raw: number): number {
  if (!Number.isFinite(raw) || raw < 0) return 0;
  return Math.max(0, roundUnits(raw));
}

export function computePlacedOrder(yourQty: number, packSize: number, minOrder: number): number {
  const q = sanitizeQty(yourQty);
  const pack = sanitizePackSize(packSize);
  const minOrd = sanitizeMinOrder(minOrder);
  const packed = Math.ceil(q / pack) * pack;
  return Math.max(packed, minOrd);
}

export function describeCostTradeoff(
  orderedQty: number,
  recommendedQty: number,
  orderedCost: CostBreakdown,
  recommendedCost: CostBreakdown,
): string {
  const qtyDiff = roundUnits(orderedQty) - roundUnits(recommendedQty);
  if (qtyDiff === 0) {
    return `This matches the recommended order quantity, with an expected cost of ${formatCost(recommendedCost.expected_cost)}.`;
  }

  const leftoverDiff = orderedCost.leftover_cost - recommendedCost.leftover_cost;
  const stockoutDiff = orderedCost.stockout_cost - recommendedCost.stockout_cost;

  if (qtyDiff < 0) {
    const savedLeftover = Math.max(0, -leftoverDiff);
    const addedStockout = Math.max(0, stockoutDiff);
    return `Ordering ${formatUnits(Math.abs(qtyDiff))} fewer saves about ${formatCost(savedLeftover)} in leftover stock and risks about ${formatCost(addedStockout)} in stockouts.`;
  }

  const savedStockout = Math.max(0, -stockoutDiff);
  const addedLeftover = Math.max(0, leftoverDiff);
  return `Ordering ${formatUnits(qtyDiff)} more cuts expected stockout risk by about ${formatCost(savedStockout)} and adds about ${formatCost(addedLeftover)} in leftover stock.`;
}

export function computeBudgetOverage(
  placedQty: number,
  budgetCost: number,
  unitPrice: number,
): BudgetOverage | null {
  const cap = Number.isFinite(budgetCost) && budgetCost > 0 ? budgetCost : 0;
  const price = Number.isFinite(unitPrice) && unitPrice > 0 ? unitPrice : 0;
  const qty = sanitizeQty(placedQty);
  const orderCost = price * qty;
  if (cap <= 0 || orderCost <= cap) return null;

  const overageCost = orderCost - cap;
  const overageUnits = price > 0 ? Math.ceil(overageCost / price) : 0;
  return {
    orderCost,
    overageCost,
    overageUnits,
    message: `Over budget by ${formatCost(overageCost)}, about ${formatUnits(overageUnits)} units.`,
  };
}

function csvCell(value: string | number | boolean): string {
  const str = String(value);
  if (str.includes(",") || str.includes('"') || str.includes("\n") || str.includes("\r")) {
    return `"${str.replaceAll('"', '""')}"`;
  }
  return str;
}

export function buildBuyPlanCsv(
  rows: readonly ProductSummaryRow[],
  overridesBySku: ReadonlyMap<string, OverrideRecord>,
  cu: number,
  co: number,
  decisions: DecisionsMap = {},
): string {
  const header = [
    "sku_id",
    "buy_qty",
    "p50_total",
    "ratio_used",
    "is_low_conf",
    "planner_buy_qty",
    "ordered_qty",
    "recommended_ordered_qty",
    "pack_size",
    "min_order",
    "cost_at_planner_qty",
    "cost_at_recommended",
    "decision",
    "note",
  ].join(",");

  const lines = [header];
  for (const row of rows) {
    const ov = overridesBySku.get(row.sku_id);
    const dec = decisions[row.sku_id];
    const plannerQty = ov ? ov.your_qty : row.buy_qty;
    const packSize = ov ? ov.pack_size : sanitizePackSize(row.pack_size);
    const minOrder = ov ? ov.min_order : sanitizeMinOrder(row.min_order);
    const orderedQty = ov ? ov.ordered : computePlacedOrder(plannerQty, packSize, minOrder);
    const recommendedOrderedQty = computePlacedOrder(row.buy_qty, packSize, minOrder);
    const costPlanner = costAtQuantity(orderedQty, row.p10_total, row.p50_total, row.p90_total, cu, co);
    const costRec = costAtQuantity(
      recommendedOrderedQty,
      row.p10_total,
      row.p50_total,
      row.p90_total,
      cu,
      co,
    );
    const decisionVal = dec ? dec.decision : ov ? "override" : "";
    const noteVal = dec ? dec.note : ov?.note ?? "";

    lines.push(
      [
        row.sku_id,
        row.buy_qty,
        row.p50_total,
        row.ratio_used,
        row.is_low_conf ? "True" : "False",
        plannerQty,
        orderedQty,
        recommendedOrderedQty,
        packSize,
        minOrder,
        roundCost(costPlanner.expected_cost),
        roundCost(costRec.expected_cost),
        decisionVal,
        noteVal,
      ]
        .map(csvCell)
        .join(","),
    );
  }

  return `${lines.join("\n")}\n`;
}
