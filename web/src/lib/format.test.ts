import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import Papa from "papaparse";
import { buildProductRows } from "./filters.ts";
import { formatPercent, formatUnits, roundUnits } from "./format.ts";
import type { BuyRow, ProductRow, SummaryRow } from "./types.ts";

const REPO_ROOT = resolve(import.meta.dirname, "..", "..", "..");

test("roundUnits and formatUnits handle integers, decimals, and non-finite inputs", () => {
  assert.equal(roundUnits(336155.48), 336155);
  assert.equal(roundUnits(-0), 0);
  assert.equal(roundUnits(Number.NaN), 0);
  assert.equal(formatUnits(414799), "414,799");
  assert.equal(formatUnits(82.46, { decimals: 1 }), "82.5");
  assert.equal(formatPercent(0.4104, 2), "41.04%");
});

test("committed artifacts produce 150 products, 336,155 expected, 414,799 to order, and 33 low-conf", () => {
  const productsCsv = readFileSync(resolve(REPO_ROOT, "FULL_CODE/artifacts/products.csv"), "utf8");
  const summaryCsv = readFileSync(resolve(REPO_ROOT, "FULL_CODE/artifacts/summary.csv"), "utf8");
  const buyCsv = readFileSync(resolve(REPO_ROOT, "FULL_CODE/buy.csv"), "utf8");

  const products = Papa.parse<ProductRow>(productsCsv, { header: true, dynamicTyping: true, skipEmptyLines: true }).data;
  const summary = Papa.parse<SummaryRow>(summaryCsv, { header: true, dynamicTyping: true, skipEmptyLines: true }).data;
  const buy = Papa.parse<BuyRow>(buyCsv, { header: true, dynamicTyping: true, skipEmptyLines: true }).data;

  const joined = buildProductRows(products, summary, buy);
  const totalExpected = joined.reduce((acc, r) => acc + r.p50_total, 0);
  const totalOrder = joined.reduce((acc, r) => acc + r.buy_qty, 0);
  const lowConfCount = buy.filter((r) => String(r.is_low_conf).toLowerCase() === "true").length;

  assert.equal(joined.length, 150);
  assert.equal(formatUnits(totalExpected), "336,155");
  assert.equal(formatUnits(totalOrder), "414,799");
  assert.equal(lowConfCount, 33);
});
