export type LeftoverLevel = "none" | "some" | "high";

export interface LeftoverRiskInput {
  buy_qty: number;
  p10_total: number;
  p90_total: number;
}

export interface LeftoverRiskResult {
  leftoverUnits: number;
  leftoverCost: number;
  shortfallUnits: number;
  level: LeftoverLevel;
}

export function leftoverRisk(row: LeftoverRiskInput, co: number): LeftoverRiskResult {
  const buyQty = Number.isFinite(row.buy_qty) ? row.buy_qty : 0;
  const p10 = Number.isFinite(row.p10_total) ? row.p10_total : 0;
  const p90 = Number.isFinite(row.p90_total) ? row.p90_total : 0;
  const unitCo = Number.isFinite(co) && co >= 0 ? co : 0;

  const leftoverUnits = Math.max(0, buyQty - p10);
  const shortfallUnits = Math.max(0, p90 - buyQty);
  const leftoverCost = leftoverUnits * unitCo;

  let level: LeftoverLevel = "none";
  if (leftoverUnits > 0.2 * buyQty) {
    level = "high";
  } else if (leftoverUnits > 0) {
    level = "some";
  }

  return {
    leftoverUnits,
    leftoverCost,
    shortfallUnits,
    level,
  };
}
