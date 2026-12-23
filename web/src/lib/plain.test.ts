import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import test from "node:test";
import { PLAIN_LABELS, plainLabel } from "./plain.ts";

const WEB_SRC = resolve(import.meta.dirname, "..");

test("plainLabel maps every documented technical term to plain buyer words", () => {
  const expected: Record<string, string> = {
    P10: "P10 (low)",
    P50: "P50 (expected)",
    P90: "P90 (high)",
    "P10 \u2013 P90": "P10\u2013P90 (low to high)",
    "Expected (P50)": "P50 (expected)",
    "Expected units": "P50 (expected)",
    "Expected demand": "P50 (expected)",
    "Recommended buy": "order this many",
    "Uncertainty score": "how unsure we are",
    "Unsure score": "how unsure we are",
    "Low confidence": "need a closer look",
    SHAP: "what moved the number",
    "Buy qty": "order qty",
    Ratio: "safety margin",
    Flag: "needs a look",
  };

  assert.deepEqual(Object.keys(PLAIN_LABELS).sort(), Object.keys(expected).sort());
  for (const [term, plain] of Object.entries(expected)) {
    assert.equal(plainLabel(term), plain);
  }
});

test("plainLabel returns unknown terms unchanged without throwing", () => {
  assert.equal(plainLabel("Category"), "Category");
  assert.equal(plainLabel("some unknown label"), "some unknown label");
  assert.equal(plainLabel(""), "");
});

test("buyer-facing owned files do not expose raw P10/P50/P90/SHAP/conformal display text", () => {
  const ownedFiles = [
    "routes/Overview.tsx",
    "routes/BuyPlan.tsx",
    "routes/ProductDetail.tsx",
    "routes/NewProduct.tsx",
    "components/WeeklyChart.tsx",
    "components/Breakdown.tsx",
    "components/ProductTable.tsx",
    "components/ReviewQueue.tsx",
  ];

  const forbiddenDisplayPatterns = [
    />[^<]*\b(?:P10|P50|P90)\b[^<]*</,
    /["'`](?:Low|Expected|High)\s*\(P(?:10|50|90)\)["'`]/,
    /["'`]P10[\s\u2013-]+P90["'`]/,
    /\bSHAP\b/,
    /\bconformal\b/i,
    /current sidebar filters/,
  ];

  for (const rel of ownedFiles) {
    // Strip plainLabel("...") calls so mapping keys are allowed as lookup arguments,
    // while bare display strings are caught.
    const raw = readFileSync(resolve(WEB_SRC, rel), "utf8");
    const stripped = raw.replaceAll(/plainLabel\((["'`])(?:(?!\1).)*\1\)/g, "");
    for (const pattern of forbiddenDisplayPatterns) {
      assert.equal(
        pattern.test(stripped),
        false,
        `${rel} matched forbidden display pattern ${String(pattern)}`,
      );
    }
  }
});
