import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import Papa from "papaparse";
import { buildProductRows } from "./filters.ts";
import { roundUnits } from "./format.ts";
import { headline, sumBuy, sumExpected, sumParts, sumWeekly } from "./totals.ts";
import type { BuyRow, ExplanationRow, ProductRow, SummaryRow, WeeklyRow } from "./types.ts";

const REPO_ROOT = resolve(import.meta.dirname, "..", "..", "..");
const WEB_SRC = resolve(import.meta.dirname, "..");

function parseCsv<T>(relPath: string): T[] {
  const raw = readFileSync(resolve(REPO_ROOT, relPath), "utf8");
  return Papa.parse<T>(raw, {
    header: true,
    dynamicTyping: true,
    skipEmptyLines: true,
  }).data;
}

test("unrounded weekly p50 sums equal summary.csv p50_total within 1e-6 for every SKU", () => {
  const weekly = parseCsv<WeeklyRow>("submission/R4_predictions.csv");
  const summary = parseCsv<SummaryRow>("FULL_CODE/artifacts/summary.csv");

  const weeklyBySku = new Map<string, WeeklyRow[]>();
  for (const row of weekly) {
    const list = weeklyBySku.get(row.sku_id);
    if (list) list.push(row);
    else weeklyBySku.set(row.sku_id, [row]);
  }

  assert.equal(summary.length, 150);
  for (const row of summary) {
    const skuWeekly = weeklyBySku.get(row.sku_id) ?? [];
    assert.equal(skuWeekly.length, 8, `Expected 8 weekly rows for ${row.sku_id}`);
    const weeklySum = sumWeekly(skuWeekly);
    assert.ok(
      Math.abs(weeklySum - row.p50_total) <= 1e-6,
      `Weekly sum mismatch for ${row.sku_id}: ${weeklySum} vs ${row.p50_total}`,
    );
  }
});

test("explanations.csv eight parts sum to p50_total within 1e-6 for every row", () => {
  const explanations = parseCsv<ExplanationRow>("FULL_CODE/explanations.csv");
  assert.equal(explanations.length, 150);

  for (const row of explanations) {
    const partsTotal = sumParts(row);
    assert.ok(
      Math.abs(partsTotal - row.p50_total) <= 1e-6,
      `Parts sum mismatch for ${row.sku_id}: ${partsTotal} vs ${row.p50_total}`,
    );
  }
});

test("headline expected total equals 336,155.49 unrounded (336,155 rounded) and sumBuy equals 414,799", () => {
  const products = parseCsv<ProductRow>("FULL_CODE/artifacts/products.csv");
  const summary = parseCsv<SummaryRow>("FULL_CODE/artifacts/summary.csv");
  const buy = parseCsv<BuyRow>("FULL_CODE/buy.csv").map((row) => ({
    ...row,
    is_low_conf: String(row.is_low_conf).trim().toLowerCase() === "true",
  }));
  const joined = buildProductRows(products, summary, buy);

  const summarySum = sumExpected(summary);
  const stats = headline(joined);

  assert.ok(Math.abs(summarySum - 336155.49) < 0.005, `Unexpected summary sum: ${summarySum}`);
  assert.ok(Math.abs(stats.expectedTotal - summarySum) <= 1e-6);
  assert.equal(roundUnits(stats.expectedTotal), 336155);
  assert.equal(sumBuy(buy), 414799);
  assert.equal(roundUnits(stats.buyTotal), 414799);
  assert.equal(stats.productCount, 150);
  assert.equal(stats.lowConfCount, 33);
});

test("unit files do not call Math.round or toFixed directly", () => {
  const unitFiles = [
    "lib/totals.ts",
    "lib/productDetail.ts",
    "lib/buyPlan.ts",
    "lib/leftover.ts",
    "routes/Overview.tsx",
    "routes/BuyPlan.tsx",
    "routes/ProductDetail.tsx",
    "routes/NewProduct.tsx",
    "components/Breakdown.tsx",
    "components/WeeklyChart.tsx",
    "components/ProductTable.tsx",
    "components/HeroBand.tsx",
    "components/ReviewQueue.tsx",
  ];

  for (const rel of unitFiles) {
    const text = readFileSync(resolve(WEB_SRC, rel), "utf8");
    assert.equal(
      /\bMath\.round\b/.test(text),
      false,
      `${rel} must use roundUnits from format.ts instead of Math.round`,
    );
    assert.equal(
      /\.toFixed\b/.test(text),
      false,
      `${rel} must use formatUnits from format.ts instead of .toFixed`,
    );
  }
});
