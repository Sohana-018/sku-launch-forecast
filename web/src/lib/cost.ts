export const DEFAULT_CU = 200;
export const DEFAULT_CO = 80;

export interface CostBreakdown {
  expected_cost: number;
  stockout_cost: number;
  leftover_cost: number;
  expected_shortfall: number;
  expected_leftover: number;
}

function sanitizedBand(p10Total: number, p50Total: number, p90Total: number): [number, number, number] {
  const p10 = Math.max(0, p10Total);
  const p50 = Math.max(p10, p50Total);
  const p90 = Math.max(p50, p90Total);
  return [p10, p50, p90];
}

export function demandCdf(x: number, p10Total: number, p50Total: number, p90Total: number): number {
  const [p10, p50, p90] = sanitizedBand(p10Total, p50Total, p90Total);
  if (x < p10) return 0;
  if (x >= p90) return 1;
  if (x < p50) {
    return Math.min(1, Math.max(0, 0.1 + 0.4 * ((x - p10) / (p50 - p10))));
  }
  return Math.min(1, Math.max(0, 0.5 + 0.4 * ((x - p50) / (p90 - p50))));
}

export function costAtQuantity(
  qty: number,
  p10Total: number,
  p50Total: number,
  p90Total: number,
  cu: number = DEFAULT_CU,
  co: number = DEFAULT_CO,
): CostBreakdown {
  const q = Math.max(0, qty);
  const cuF = Math.max(0, cu);
  const coF = Math.max(0, co);
  const [p10, p50, p90] = sanitizedBand(p10Total, p50Total, p90Total);

  let expectedLeftover = 0;
  if (p50 > p10 && q > p10) {
    const b1 = Math.min(q, p50);
    const fb1 = 0.1 + 0.4 * ((b1 - p10) / (p50 - p10));
    expectedLeftover += 0.5 * (0.1 + fb1) * (b1 - p10);
  }
  if (p90 > p50 && q > p50) {
    const b2 = Math.min(q, p90);
    const fb2 = 0.5 + 0.4 * ((b2 - p50) / (p90 - p50));
    expectedLeftover += 0.5 * (0.5 + fb2) * (b2 - p50);
  }
  if (q > p90) {
    expectedLeftover += q - p90;
  }

  let expectedShortfall = 0;
  if (q < p10) {
    expectedShortfall += p10 - q;
  }
  if (p50 > p10 && q < p50) {
    const a1 = Math.max(q, p10);
    const fa1 = 0.1 + 0.4 * ((a1 - p10) / (p50 - p10));
    expectedShortfall += 0.5 * (1.0 - fa1 + 0.5) * (p50 - a1);
  }
  if (p90 > p50 && q < p90) {
    const a2 = Math.max(q, p50);
    const fa2 = 0.5 + 0.4 * ((a2 - p50) / (p90 - p50));
    expectedShortfall += 0.5 * (1.0 - fa2 + 0.1) * (p90 - a2);
  }

  const stockoutCost = cuF * expectedShortfall;
  const leftoverCost = coF * expectedLeftover;
  return {
    expected_cost: stockoutCost + leftoverCost,
    stockout_cost: stockoutCost,
    leftover_cost: leftoverCost,
    expected_shortfall: expectedShortfall,
    expected_leftover: expectedLeftover,
  };
}
