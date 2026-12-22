import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router-dom";

import {
  DEFAULT_CO,
  DEFAULT_CU,
  DEFAULT_FILTERS,
  FILTER_PARAM_KEYS,
  FiltersProvider,
  filterProductRows,
  parseFilters,
  resetFilterSearchParams,
  updateFilterSearchParams,
  useFilters,
  type FiltersContextValue,
  type ProductSummaryRow,
} from "./filters.ts";

const SAMPLE_ROWS: ProductSummaryRow[] = [
  {
    sku_id: "SKU-APP-1",
    sku_name: "Kavyora Cotton Kurta",
    category: "apparel",
    sub_category: "kurtas",
    launch_date: "2026-07-06",
    unit_price: 1349,
    p10_total: 400,
    p50_total: 700,
    p90_total: 1000,
    buy_qty: 820,
    ratio_used: 1.23,
    is_low_conf: false,
    unsure_score: 22,
    pack_size: 1,
    min_order: 0,
  },
  {
    sku_id: "SKU-APP-2",
    sku_name: "Trailvik Winter Jacket",
    category: "apparel",
    sub_category: "winterwear",
    launch_date: "2026-07-13",
    unit_price: 2499,
    p10_total: 100,
    p50_total: 300,
    p90_total: 600,
    buy_qty: 370,
    ratio_used: 1.24,
    is_low_conf: true,
    unsure_score: 68,
    pack_size: 1,
    min_order: 0,
  },
  {
    sku_id: "SKU-FOOT-1",
    sku_name: "SoleVibe Canvas Sneakers",
    category: "footwear",
    sub_category: "sneakers",
    launch_date: "2026-07-20",
    unit_price: 1999,
    p10_total: 500,
    p50_total: 900,
    p90_total: 1300,
    buy_qty: 1070,
    ratio_used: 1.23,
    is_low_conf: false,
    unsure_score: 18,
    pack_size: 1,
    min_order: 0,
  },
];

test("category filter narrows rows and filteredCount matches", () => {
  const result = filterProductRows(SAMPLE_ROWS, { ...DEFAULT_FILTERS, category: "apparel" });
  assert.equal(result.totalCount, 3);
  assert.equal(result.filteredCount, 2);
  assert.equal(result.filteredRows.length, result.filteredCount);
  assert.deepEqual(
    result.filteredRows.map((r) => r.sku_id),
    ["SKU-APP-1", "SKU-APP-2"],
  );
  assert.equal(result.lowConfCount, 1);

  const lowOnly = filterProductRows(SAMPLE_ROWS, {
    ...DEFAULT_FILTERS,
    category: "apparel",
    show: "needs_closer_look",
  });
  assert.equal(lowOnly.filteredCount, 1);
  assert.deepEqual(
    lowOnly.filteredRows.map((r) => r.sku_id),
    ["SKU-APP-2"],
  );
});

test("two components reading useFilters see the exact same object", () => {
  let seenByFirst: FiltersContextValue | null = null;
  let seenBySecond: FiltersContextValue | null = null;

  function FirstReader() {
    seenByFirst = useFilters();
    return createElement("span", null, String(seenByFirst.filteredCount));
  }

  function SecondReader() {
    seenBySecond = useFilters();
    return createElement("span", null, seenBySecond.category || "all");
  }

  const html = renderToStaticMarkup(
    createElement(
      MemoryRouter,
      { initialEntries: ["/overview"] },
      createElement(
        FiltersProvider,
        { rows: SAMPLE_ROWS },
        createElement(FirstReader),
        createElement(SecondReader),
      ),
    ),
  );

  assert.match(html, />3<\/span><span>all</);
  assert.ok(seenByFirst !== null);
  assert.equal(seenByFirst, seenBySecond);
  assert.strictEqual(seenByFirst, seenBySecond);
});

test("reset clears all five filter keys back to defaults", () => {
  const populated = updateFilterSearchParams(new URLSearchParams("extra=keep"), {
    category: "apparel",
    show: "needs_closer_look",
    query: "kurta",
    cu: 250,
    co: 95,
  });
  for (const key of FILTER_PARAM_KEYS) {
    assert.ok(populated.has(key), `expected URL param ${key} to be set`);
  }

  const cleared = resetFilterSearchParams(populated);
  for (const key of FILTER_PARAM_KEYS) {
    assert.equal(cleared.has(key), false, `expected URL param ${key} to be deleted on reset`);
  }
  assert.equal(cleared.get("extra"), "keep");

  const parsed = parseFilters(cleared);
  assert.deepEqual(parsed, {
    category: "",
    show: "all",
    query: "",
    cu: DEFAULT_CU,
    co: DEFAULT_CO,
  });
});

test("?category=apparel deep link opens filtered with matching counts", () => {
  let captured: FiltersContextValue | null = null;

  function DeepLinkConsumer() {
    captured = useFilters();
    return createElement(
      "div",
      { "data-count": String(captured.filteredCount) },
      captured.filteredRows.map((r) => r.sku_id).join(","),
    );
  }

  const html = renderToStaticMarkup(
    createElement(
      MemoryRouter,
      { initialEntries: ["/overview?category=apparel"] },
      createElement(
        FiltersProvider,
        { rows: SAMPLE_ROWS },
        createElement(DeepLinkConsumer),
      ),
    ),
  );

  assert.ok(captured !== null);
  const ctx = captured as FiltersContextValue;
  assert.equal(ctx.category, "apparel");
  assert.equal(ctx.filteredCount, 2);
  assert.equal(ctx.totalCount, 3);
  assert.deepEqual(
    ctx.filteredRows.map((r) => r.sku_id),
    ["SKU-APP-1", "SKU-APP-2"],
  );
  assert.match(html, /data-count="2"/);
  assert.match(html, /SKU-APP-1,SKU-APP-2/);
});
