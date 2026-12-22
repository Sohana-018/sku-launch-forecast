import assert from "node:assert/strict";
import test from "node:test";
import { helpContextForPath, helpLines, type HelpProductRow } from "./help.ts";

const SAMPLE_ROW: HelpProductRow = {
  sku_name: "Cotton Kurta Indigo",
  p10_total: 810.2,
  p50_total: 1245.6,
  p90_total: 1890.4,
  buy_qty: 1620,
  unsure_score: 78.4,
  is_low_conf: true,
  reason: "The 5 similar products sold very differently.",
};

test("helpContextForPath resolves overview, product, new, and suppresses technical routes", () => {
  assert.equal(helpContextForPath("/overview"), "overview");
  assert.equal(helpContextForPath("/buy"), "overview");
  assert.equal(helpContextForPath("/product/SKU-123"), "product");
  assert.equal(helpContextForPath("/new"), "new");
  assert.equal(helpContextForPath("/holidays"), null);
  assert.equal(helpContextForPath("/accuracy"), null);
});

test("helpLines returns 5 buyer-wording lines for every context using current verbatim labels", () => {
  const overview = helpLines("overview");
  assert.equal(overview.length, 5);
  const overviewJoined = overview.join(" ");
  for (const label of [
    "we expect to sell",
    "order this many",
    "need a closer look",
    "how unsure we are",
    "safety margin",
    "order qty",
    "low to high",
  ]) {
    assert.ok(overviewJoined.includes(label), `overview missing label "${label}"`);
  }
  assert.ok(overviewJoined.includes("Override"));

  const productFlagged = helpLines("product", SAMPLE_ROW);
  assert.equal(productFlagged.length, 5);
  const productJoined = productFlagged.join(" ");
  assert.ok(productJoined.includes("Cotton Kurta Indigo"));
  assert.ok(productJoined.includes("1,246"));
  assert.ok(productJoined.includes("810"));
  assert.ok(productJoined.includes("1,890"));
  assert.ok(productJoined.includes("1,620"));
  assert.ok(productJoined.includes("78.4"));
  assert.ok(productJoined.includes("The 5 similar products sold very differently."));
  assert.ok(productJoined.includes("How the expected units add up"));

  const productNormal = helpLines("product", {
    ...SAMPLE_ROW,
    is_low_conf: false,
    unsure_score: 21.3,
    reason: undefined,
  });
  assert.equal(productNormal.length, 5);
  assert.ok(productNormal[2].includes("Not flagged need a closer look"));
  assert.ok(productNormal[2].includes("21.3"));

  const newLines = helpLines("new");
  assert.equal(newLines.length, 5);
  const newJoined = newLines.join(" ");
  assert.ok(newJoined.includes("launch window"));
  assert.ok(newJoined.includes("Monday"));
  assert.ok(newJoined.includes("we expect to sell"));
  assert.ok(newJoined.includes("low to high"));
  assert.ok(newJoined.includes("order this many"));

  const allText = [...overview, ...productFlagged, ...productNormal, ...newLines].join(" ");
  for (const jargon of [/\bP10\b/, /\bP50\b/, /\bP90\b/, /\bSHAP\b/, /\bconformal\b/i, /http/i]) {
    assert.equal(jargon.test(allText), false, `Forbidden term matched: ${String(jargon)}`);
  }
});
