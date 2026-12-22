import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  BUY_ROW_KEYS,
  DEV_PREDICTION_ROW_KEYS,
  EXPLANATION_ROW_KEYS,
  HOLIDAY_FLAG_ROW_KEYS,
  HOLIDAY_LIFT_FILE_KEYS,
  HOLIDAY_SUBCATEGORY_ROW_KEYS,
  HOLIDAY_WEEK_ROW_KEYS,
  LEAST_CONFIDENT_ROW_KEYS,
  PRODUCT_ROW_KEYS,
  SUMMARY_ROW_KEYS,
  WEEKLY_ROW_KEYS,
} from "./types.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..", "..", "..");

function readCsvHeader(relativePath: string): string[] {
  const fullPath = path.join(repoRoot, relativePath);
  const content = fs.readFileSync(fullPath, "utf-8");
  const firstLine = content.split(/\r?\n/, 1)[0] ?? "";
  return firstLine
    .replace(/^\uFEFF/, "")
    .split(",")
    .map((h) => h.trim())
    .filter((h) => h.length > 0);
}

function assertHeaderMatches(relativePath: string, expectedKeys: readonly string[]): void {
  const actual = new Set(readCsvHeader(relativePath));
  const expected = new Set(expectedKeys);
  assert.deepEqual(
    actual,
    expected,
    `Header mismatch for ${relativePath}: got [${[...actual].join(", ")}], expected [${[...expected].join(", ")}]`,
  );
}

test("submission/R4_predictions.csv header matches WeeklyRow keys", () => {
  assertHeaderMatches("submission/R4_predictions.csv", WEEKLY_ROW_KEYS);
});

test("FULL_CODE/buy.csv header matches BuyRow keys", () => {
  assertHeaderMatches("FULL_CODE/buy.csv", BUY_ROW_KEYS);
  const header = readCsvHeader("FULL_CODE/buy.csv");
  assert.ok(header.includes("pack_size"));
  assert.ok(header.includes("min_order"));
});

test("FULL_CODE/explanations.csv header matches ExplanationRow keys", () => {
  assertHeaderMatches("FULL_CODE/explanations.csv", EXPLANATION_ROW_KEYS);
});

test("FULL_CODE/least_confident_10.csv header matches LeastConfidentRow keys", () => {
  assertHeaderMatches("FULL_CODE/least_confident_10.csv", LEAST_CONFIDENT_ROW_KEYS);
  const header = readCsvHeader("FULL_CODE/least_confident_10.csv");
  assert.ok(header.includes("reason_1"));
  assert.ok(header.includes("reason_2"));
});

test("FULL_CODE/artifacts/R4_dev_predictions.csv header matches DevPredictionRow keys", () => {
  assertHeaderMatches("FULL_CODE/artifacts/R4_dev_predictions.csv", DEV_PREDICTION_ROW_KEYS);
});

test("FULL_CODE/artifacts/products.csv header matches ProductRow keys", () => {
  assertHeaderMatches("FULL_CODE/artifacts/products.csv", PRODUCT_ROW_KEYS);
  const header = readCsvHeader("FULL_CODE/artifacts/products.csv");
  assert.deepEqual(
    header,
    [...PRODUCT_ROW_KEYS],
    "products.csv column order must match PRODUCT_ROW_KEYS exactly",
  );
});

test("FULL_CODE/artifacts/summary.csv header matches SummaryRow keys", () => {
  assertHeaderMatches("FULL_CODE/artifacts/summary.csv", SUMMARY_ROW_KEYS);
});

test("FULL_CODE/artifacts/holiday_weeks.csv header matches HolidayWeekRow keys", () => {
  assertHeaderMatches("FULL_CODE/artifacts/holiday_weeks.csv", HOLIDAY_WEEK_ROW_KEYS);
});

test("FULL_CODE/artifacts/holiday_lift.json keys match HolidayLiftFile types", () => {
  const fullPath = path.join(repoRoot, "FULL_CODE/artifacts/holiday_lift.json");
  const parsed = JSON.parse(fs.readFileSync(fullPath, "utf-8")) as {
    generated_at: unknown;
    flags: Record<string, unknown>[];
    by_subcategory: Record<string, Record<string, unknown>[]>;
  };

  assert.deepEqual(new Set(Object.keys(parsed)), new Set(HOLIDAY_LIFT_FILE_KEYS));
  assert.ok(Array.isArray(parsed.flags) && parsed.flags.length > 0, "flags must be non-empty");

  const expectedFlagKeys = new Set(HOLIDAY_FLAG_ROW_KEYS);
  const expectedSubKeys = new Set(HOLIDAY_SUBCATEGORY_ROW_KEYS);

  for (const row of parsed.flags) {
    assert.deepEqual(new Set(Object.keys(row)), expectedFlagKeys);
    const flag = String(row.flag);
    const subRows = parsed.by_subcategory[flag];
    assert.ok(Array.isArray(subRows) && subRows.length > 0, `by_subcategory[${flag}] must be non-empty`);
    for (const sub of subRows) {
      assert.deepEqual(new Set(Object.keys(sub)), expectedSubKeys);
    }
  }
});
