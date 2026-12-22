import assert from "node:assert/strict";
import test from "node:test";
import { leftoverRisk } from "./leftover.ts";

test("leftoverRisk returns none when p10_total meets or exceeds buy_qty", () => {
  const res = leftoverRisk({ buy_qty: 100, p10_total: 120, p90_total: 160 }, 80);
  assert.equal(res.leftoverUnits, 0);
  assert.equal(res.leftoverCost, 0);
  assert.equal(res.shortfallUnits, 60);
  assert.equal(res.level, "none");

  const exact = leftoverRisk({ buy_qty: 100, p10_total: 100, p90_total: 100 }, 80);
  assert.equal(exact.leftoverUnits, 0);
  assert.equal(exact.leftoverCost, 0);
  assert.equal(exact.shortfallUnits, 0);
  assert.equal(exact.level, "none");
});

test("leftoverRisk returns some when leftoverUnits is positive and at most 20% of buy_qty", () => {
  const res = leftoverRisk({ buy_qty: 100, p10_total: 80, p90_total: 140 }, 50);
  assert.equal(res.leftoverUnits, 20);
  assert.equal(res.leftoverCost, 1000);
  assert.equal(res.shortfallUnits, 40);
  assert.equal(res.level, "some");
});

test("leftoverRisk returns high when leftoverUnits exceeds 20% of buy_qty", () => {
  const res = leftoverRisk({ buy_qty: 1751, p10_total: 1050, p90_total: 2200 }, 80);
  assert.equal(res.leftoverUnits, 701);
  assert.equal(res.leftoverCost, 56080);
  assert.equal(res.shortfallUnits, 449);
  assert.equal(res.level, "high");
});

test("leftoverRisk scales leftoverCost directly with the supplied co value", () => {
  const a = leftoverRisk({ buy_qty: 100, p10_total: 60, p90_total: 90 }, 80);
  const b = leftoverRisk({ buy_qty: 100, p10_total: 60, p90_total: 90 }, 120);
  assert.equal(a.leftoverCost, 3200);
  assert.equal(b.leftoverCost, 4800);
  assert.equal(a.shortfallUnits, 0);
  assert.equal(b.level, "high");
});
