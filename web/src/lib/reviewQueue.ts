import type { LeastConfidentRow, ProductRow, SummaryRow } from "./types.ts";

export interface ReviewQueueRow {
  sku_id: string;
  sku_name: string;
  unsure_score: number;
  p10_total: number;
  p50_total: number;
  p90_total: number;
  buy_qty: number;
  reason_1: string;
  reason_2: string;
}

export function buildReviewQueueRows(
  leastConfident: readonly LeastConfidentRow[],
  products: readonly ProductRow[],
  summary: readonly SummaryRow[],
): ReviewQueueRow[] {
  const productById = new Map(products.map((p) => [p.sku_id, p]));
  const summaryById = new Map(summary.map((s) => [s.sku_id, s]));

  return leastConfident.map((lc) => {
    const prod = productById.get(lc.sku_id);
    const sum = summaryById.get(lc.sku_id);
    return {
      sku_id: lc.sku_id,
      sku_name: prod?.sku_name ?? lc.sku_id,
      unsure_score: lc.unsure_score,
      p10_total: sum?.p10_total ?? 0,
      p50_total: sum?.p50_total ?? lc.p50_total,
      p90_total: sum?.p90_total ?? 0,
      buy_qty: sum?.buy_qty ?? 0,
      reason_1: lc.reason_1,
      reason_2: lc.reason_2,
    };
  });
}
