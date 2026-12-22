import assert from "node:assert/strict";
import test from "node:test";
import { helpContextForPath, helpLines, type HelpProductRow } from "./help.ts";
import { PLAIN_LABELS } from "./plain.ts";

const SAMPLE_ROW: HelpProductRow = {
  sku_name: "Cotton Kurta Indigo",
  p10_total: 810.2,
  p50_total: 1245.6,
  p90_total: 1890.4,
  buy_qty: 1620,
  unsure_score: 78.4,
  is_low_conf: true,
};

const FIELD_LABELS = [
  PLAIN_LABELS["Expected (P50)"],
  PLAIN_LABELS["Recommended buy"],
  PLAIN_LABELS["Low confidence"],
  PLAIN_LABELS["Uncertainty score"],
  PLAIN_LABELS["P10 \u2013 P90"],
  PLAIN_LABELS["Buy qty"],
  PLAIN_LABELS.Flag,
];

function assertQuotedLabelsClean(lines: readonly string[], contextName: string) {
  assert.equal(lines.length, 5, `${contextName} should return exactly 5 lines`);
  for (const line of lines) {
    const outsideQuotes = line.replaceAll(/"[^"]*"/g, "");
    for (const label of FIELD_LABELS) {
      assert.equal(
        outsideQuotes.toLowerCase().includes(label.toLowerCase()),
        false,
        `${contextName} line contains mapped field label "${label}" outside quotes: ${line}`,
      );
      const matches = line.toLowerCase().split(label.toLowerCase()).length - 1;
      assert.ok(
        matches <= 1,
        `${contextName} line prints mapped label "${label}" more than once: ${line}`,
      );
    }

    const quotedTokens = Array.from(line.matchAll(/"([^"]+)"/g), (m) => m[1].toLowerCase());
    assert.equal(
      new Set(quotedTokens).size,
      quotedTokens.length,
      `${contextName} line repeats a quoted label: ${line}`,
    );
  }
}

test("helpContextForPath resolves overview, product, new, and suppresses technical routes", () => {
  assert.equal(helpContextForPath("/overview"), "overview");
  assert.equal(helpContextForPath("/buy"), "overview");
  assert.equal(helpContextForPath("/product/SKU-123"), "product");
  assert.equal(helpContextForPath("/new"), "new");
  assert.equal(helpContextForPath("/holidays"), null);
  assert.equal(helpContextForPath("/accuracy"), null);
});

test("helpLines quotes mapped field labels without repeating them and preserves product numbers", () => {
  const overview = helpLines("overview");
  assertQuotedLabelsClean(overview, "overview");
  assert.ok(overview.join(" ").includes("Override"));

  const productFlagged = helpLines("product", SAMPLE_ROW);
  assertQuotedLabelsClean(productFlagged, "product(flagged)");
  const flaggedText = productFlagged.join(" ");
  assert.ok(flaggedText.includes("Cotton Kurta Indigo"));
  assert.ok(flaggedText.includes("1,246"));
  assert.ok(flaggedText.includes("810"));
  assert.ok(flaggedText.includes("1,890"));
  assert.ok(flaggedText.includes("1,620"));
  assert.ok(flaggedText.includes("78.4"));
  assert.ok(productFlagged[2].includes("which is wide."));
  assert.ok(flaggedText.includes("How the expected units add up"));

  const productNormal = helpLines("product", {
    ...SAMPLE_ROW,
    is_low_conf: false,
    unsure_score: 21.3,
  });
  assertQuotedLabelsClean(productNormal, "product(normal)");
  assert.ok(productNormal[2].includes('This product is not marked "need a closer look"'));
  assert.ok(productNormal[2].includes("21.3"));
  assert.ok(productNormal[2].includes("which is normal."));

  const productFallback = helpLines("product");
  assertQuotedLabelsClean(productFallback, "product(fallback)");

  const newLines = helpLines("new");
  assertQuotedLabelsClean(newLines, "new");
  assert.ok(newLines.join(" ").includes('"launch window"'));
  assert.ok(newLines.join(" ").includes('"Monday snap"'));

  const allText = [...overview, ...productFlagged, ...productNormal, ...productFallback, ...newLines].join(" ");
  for (const jargon of [/\bP10\b/, /\bP50\b/, /\bP90\b/, /\bSHAP\b/, /\bconformal\b/i, /http/i]) {
    assert.equal(jargon.test(allText), false, `Forbidden term matched: ${String(jargon)}`);
  }
});
