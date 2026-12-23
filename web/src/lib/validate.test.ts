import assert from "node:assert/strict";
import test from "node:test";

import { snapToLaunchMonday, validateLaunchDate } from "./validate.ts";

const FIRST = "2026-07-06";
const LAST = "2026-09-28";

test("Wednesday inside the window snaps back to that week's Monday", () => {
  const res = snapToLaunchMonday("2026-07-08", FIRST, LAST);
  assert.deepEqual(res, { snapped: "2026-07-06", moved: true });

  const midRes = snapToLaunchMonday("2026-08-12", FIRST, LAST);
  assert.deepEqual(midRes, { snapped: "2026-08-10", moved: true });
});

test("date before the window clamps to the first Monday", () => {
  const res = snapToLaunchMonday("2026-06-24", FIRST, LAST);
  assert.deepEqual(res, { snapped: FIRST, moved: true });
});

test("date after the window clamps to the last Monday", () => {
  const res = snapToLaunchMonday("2026-10-07", FIRST, LAST);
  assert.deepEqual(res, { snapped: LAST, moved: true });
});

test("non-Monday is rejected by validateLaunchDate", () => {
  assert.equal(
    validateLaunchDate("2026-07-08", FIRST, LAST),
    "That date is not a Monday. Launch weeks start on Mondays.",
  );
  assert.equal(
    validateLaunchDate("2026-07-12", FIRST, LAST),
    "That date is not a Monday. Launch weeks start on Mondays.",
  );
});

test("out-of-window date is rejected by validateLaunchDate", () => {
  assert.equal(
    validateLaunchDate("2026-06-29", FIRST, LAST),
    "That date is outside the launch window.",
  );
  assert.equal(
    validateLaunchDate("2026-10-05", FIRST, LAST),
    "That date is outside the launch window.",
  );
});

test("default 2026-07-06 is a valid Monday inside the window", () => {
  assert.equal(validateLaunchDate(FIRST, FIRST, LAST), null);
  assert.deepEqual(snapToLaunchMonday(FIRST, FIRST, LAST), { snapped: FIRST, moved: false });
});

test("unparseable dates return YYYY-MM-DD format error while Tuesday returns Monday error", () => {
  assert.equal(validateLaunchDate("", FIRST, LAST), "Enter a date as YYYY-MM-DD.");
  assert.equal(validateLaunchDate("2026-13-45", FIRST, LAST), "Enter a date as YYYY-MM-DD.");
  assert.equal(
    validateLaunchDate("2026-07-07", FIRST, LAST),
    "That date is not a Monday. Launch weeks start on Mondays.",
  );
});
