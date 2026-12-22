import assert from "node:assert/strict";
import test from "node:test";

import {
  KEY,
  nextUnreviewedSku,
  parseDecisionsPayload,
  readDecisions,
  writeDecision,
  type DecisionsMap,
  type StorageLike,
} from "./decisions.ts";

class MemoryStorage implements StorageLike {
  private map = new Map<string, string>();

  getItem(key: string): string | null {
    return this.map.get(key) ?? null;
  }

  setItem(key: string, value: string): void {
    this.map.set(key, value);
  }
}

test("writeDecision writes one entry per SKU and replaces existing SKU keeping newer note", () => {
  const storage = new MemoryStorage();
  writeDecision("SKU-1", { decision: "accept", note: "initial ok", at: "2026-12-22T10:00:00.000Z" }, storage);
  writeDecision("SKU-2", { decision: "review", note: "check colour", at: "2026-12-22T10:01:00.000Z" }, storage);

  let stored = readDecisions(storage);
  assert.equal(Object.keys(stored).length, 2);
  assert.equal(stored["SKU-1"].decision, "accept");
  assert.equal(stored["SKU-1"].note, "initial ok");

  writeDecision("SKU-1", { decision: "override", note: "updated note", at: "2026-12-22T10:05:00.000Z" }, storage);
  stored = readDecisions(storage);
  assert.equal(Object.keys(stored).length, 2);
  assert.equal(stored["SKU-1"].decision, "override");
  assert.equal(stored["SKU-1"].note, "updated note");
  assert.equal(stored["SKU-1"].at, "2026-12-22T10:05:00.000Z");
});

test("store survives a JSON round trip and corrupted payloads return empty object without throwing", () => {
  const storage = new MemoryStorage();
  writeDecision("SKU-A", { decision: "accept", note: "looks solid", at: "2026-12-22T12:00:00.000Z" }, storage);

  const raw = storage.getItem(KEY);
  assert.ok(raw !== null);
  const roundTripped = parseDecisionsPayload(JSON.stringify(JSON.parse(raw)));
  assert.deepEqual(roundTripped, {
    "SKU-A": {
      decision: "accept",
      note: "looks solid",
      at: "2026-12-22T12:00:00.000Z",
    },
  });

  for (const bad of ["{not-json", "null", "[]", "42", '"hello"']) {
    storage.setItem(KEY, bad);
    assert.deepEqual(readDecisions(storage), {});
  }
});

test("nextUnreviewedSku wraps from end back to first unreviewed and stays put when all 10 are reviewed", () => {
  const skus = ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9"];
  const partial: DecisionsMap = {
    S0: { decision: "accept", note: "", at: "2026-12-22T00:00:00Z" },
    S2: { decision: "accept", note: "", at: "2026-12-22T00:00:00Z" },
    S9: { decision: "override", note: "", at: "2026-12-22T00:00:00Z" },
  };

  // From S9 (last item), wraps around S0 (already reviewed) to S1 (first unreviewed).
  assert.equal(nextUnreviewedSku(skus, "S9", partial), "S1");

  // When only S1 was left and we just reviewed S1, stays put on S1.
  const allDone: DecisionsMap = Object.fromEntries(
    skus.map((s) => [s, { decision: "accept", note: "", at: "2026-12-22T00:00:00Z" }]),
  );
  assert.equal(nextUnreviewedSku(skus, "S1", allDone), "S1");
});
