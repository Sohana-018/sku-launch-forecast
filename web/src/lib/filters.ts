import { createContext, createElement, useCallback, useContext, useMemo, type ReactNode } from "react";
import { useSearchParams } from "react-router-dom";
import type { BuyRow, ProductRow, SummaryRow } from "./types.ts";

export type ShowFilter = "all" | "needs_closer_look" | "reviewed";

export interface FilterValues {
  category: string;
  show: ShowFilter;
  query: string;
  cu: number;
  co: number;
}

export interface ProductSummaryRow extends ProductRow {
  p10_total: number;
  p50_total: number;
  p90_total: number;
  buy_qty: number;
  ratio_used: number;
  is_low_conf: boolean;
  unsure_score: number;
  pack_size: number;
  min_order: number;
}

export interface FiltersContextValue extends FilterValues {
  allRows: ProductSummaryRow[];
  filteredRows: ProductSummaryRow[];
  categories: string[];
  totalCount: number;
  filteredCount: number;
  lowConfCount: number;
  hasActiveFilters: boolean;
  setCategory: (category: string) => void;
  setShow: (show: ShowFilter) => void;
  setQuery: (query: string) => void;
  setCu: (cu: number) => void;
  setCo: (co: number) => void;
  resetFilters: () => void;
}

export const DEFAULT_CU = 200;
export const DEFAULT_CO = 80;

export const DEFAULT_FILTERS: FilterValues = {
  category: "",
  show: "all",
  query: "",
  cu: DEFAULT_CU,
  co: DEFAULT_CO,
};

export const FILTER_PARAM_KEYS = ["category", "show", "query", "cu", "co"] as const;

function parseWeight(raw: string | null, fallback: number): number {
  if (raw === null || raw.trim() === "") return fallback;
  const num = Number(raw);
  if (!Number.isFinite(num) || num < 0) return fallback;
  return num;
}

function parseShow(raw: string | null): ShowFilter {
  if (raw === "needs_closer_look" || raw === "needs-closer-look") {
    return "needs_closer_look";
  }
  if (raw === "reviewed") {
    return "reviewed";
  }
  return "all";
}

export function parseFilters(searchParams: URLSearchParams): FilterValues {
  const category = (searchParams.get("category") ?? "").trim();
  const show = parseShow(searchParams.get("show"));
  const query = searchParams.get("query") ?? "";
  const cu = parseWeight(searchParams.get("cu"), DEFAULT_CU);
  const co = parseWeight(searchParams.get("co"), DEFAULT_CO);
  return { category, show, query, cu, co };
}

export function updateFilterSearchParams(
  prev: URLSearchParams,
  patch: Partial<FilterValues>,
): URLSearchParams {
  const next = new URLSearchParams(prev);
  const merged = { ...parseFilters(prev), ...patch };

  if (merged.category.trim()) {
    next.set("category", merged.category.trim());
  } else {
    next.delete("category");
  }

  if (merged.show !== "all") {
    next.set("show", merged.show);
  } else {
    next.delete("show");
  }

  if (merged.query.trim()) {
    next.set("query", merged.query);
  } else {
    next.delete("query");
  }

  if (Number.isFinite(merged.cu) && merged.cu >= 0 && merged.cu !== DEFAULT_CU) {
    next.set("cu", String(merged.cu));
  } else {
    next.delete("cu");
  }

  if (Number.isFinite(merged.co) && merged.co >= 0 && merged.co !== DEFAULT_CO) {
    next.set("co", String(merged.co));
  } else {
    next.delete("co");
  }

  return next;
}

export function resetFilterSearchParams(prev: URLSearchParams): URLSearchParams {
  const next = new URLSearchParams(prev);
  for (const key of FILTER_PARAM_KEYS) {
    next.delete(key);
  }
  return next;
}

export function buildProductRows(
  products: readonly ProductRow[],
  summary: readonly SummaryRow[],
  buy: readonly BuyRow[],
): ProductSummaryRow[] {
  const summaryById = new Map(summary.map((s) => [s.sku_id, s]));
  const buyById = new Map(buy.map((b) => [b.sku_id, b]));
  return products.map((p) => {
    const s = summaryById.get(p.sku_id);
    const b = buyById.get(p.sku_id);
    return {
      ...p,
      p10_total: s?.p10_total ?? 0,
      p50_total: s?.p50_total ?? b?.p50_total ?? 0,
      p90_total: s?.p90_total ?? 0,
      buy_qty: s?.buy_qty ?? b?.buy_qty ?? 0,
      ratio_used: b?.ratio_used ?? 0,
      is_low_conf: b?.is_low_conf ?? false,
      unsure_score: s?.unsure_score ?? 0,
      pack_size: b?.pack_size ?? 1,
      min_order: b?.min_order ?? 0,
    };
  });
}

const EMPTY_REVIEWED_SET: ReadonlySet<string> = new Set();

export function filterProductRows(
  rows: readonly ProductSummaryRow[],
  filters: FilterValues,
  reviewedSkuIds: ReadonlySet<string> = EMPTY_REVIEWED_SET,
): {
  filteredRows: ProductSummaryRow[];
  categories: string[];
  totalCount: number;
  filteredCount: number;
  lowConfCount: number;
  hasActiveFilters: boolean;
} {
  const categories = Array.from(
    new Set(rows.map((r) => r.category.trim()).filter((c) => c.length > 0)),
  ).sort((a, b) => a.localeCompare(b));

  const q = filters.query.trim().toLowerCase();
  const filteredRows = rows.filter((row) => {
    if (filters.category && row.category !== filters.category) {
      return false;
    }
    if (filters.show === "needs_closer_look" && !row.is_low_conf) {
      return false;
    }
    if (filters.show === "reviewed" && !reviewedSkuIds.has(row.sku_id)) {
      return false;
    }
    if (q) {
      const hayName = row.sku_name.toLowerCase();
      const hayId = row.sku_id.toLowerCase();
      if (!hayName.includes(q) && !hayId.includes(q)) {
        return false;
      }
    }
    return true;
  });

  const lowConfCount = filteredRows.reduce((acc, r) => acc + (r.is_low_conf ? 1 : 0), 0);
  const hasActiveFilters =
    filters.category !== "" ||
    filters.show !== "all" ||
    filters.query.trim() !== "" ||
    filters.cu !== DEFAULT_CU ||
    filters.co !== DEFAULT_CO;

  return {
    filteredRows,
    categories,
    totalCount: rows.length,
    filteredCount: filteredRows.length,
    lowConfCount,
    hasActiveFilters,
  };
}

const FiltersContext = createContext<FiltersContextValue | undefined>(undefined);

export function FiltersProvider({
  rows,
  reviewedSkuIds = EMPTY_REVIEWED_SET,
  children,
}: {
  rows: readonly ProductSummaryRow[];
  reviewedSkuIds?: ReadonlySet<string>;
  children: ReactNode;
}) {
  const [searchParams, setSearchParams] = useSearchParams();
  const filters = useMemo(() => parseFilters(searchParams), [searchParams]);

  const setCategory = useCallback(
    (category: string) => {
      setSearchParams((prev) => updateFilterSearchParams(prev, { category }), { replace: true });
    },
    [setSearchParams],
  );

  const setShow = useCallback(
    (show: ShowFilter) => {
      setSearchParams((prev) => updateFilterSearchParams(prev, { show }), { replace: true });
    },
    [setSearchParams],
  );

  const setQuery = useCallback(
    (query: string) => {
      setSearchParams((prev) => updateFilterSearchParams(prev, { query }), { replace: true });
    },
    [setSearchParams],
  );

  const setCu = useCallback(
    (cu: number) => {
      setSearchParams(
        (prev) => updateFilterSearchParams(prev, { cu: Number.isFinite(cu) && cu >= 0 ? cu : DEFAULT_CU }),
        { replace: true },
      );
    },
    [setSearchParams],
  );

  const setCo = useCallback(
    (co: number) => {
      setSearchParams(
        (prev) => updateFilterSearchParams(prev, { co: Number.isFinite(co) && co >= 0 ? co : DEFAULT_CO }),
        { replace: true },
      );
    },
    [setSearchParams],
  );

  const resetFilters = useCallback(() => {
    setSearchParams((prev) => resetFilterSearchParams(prev), { replace: true });
  }, [setSearchParams]);

  // Single memoized filter pass + counts shared with all routes and sidebar controls.
  const derived = useMemo(
    () => filterProductRows(rows, filters, reviewedSkuIds),
    [rows, filters, reviewedSkuIds],
  );

  const value = useMemo<FiltersContextValue>(
    () => ({
      ...filters,
      allRows: [...rows],
      ...derived,
      setCategory,
      setShow,
      setQuery,
      setCu,
      setCo,
      resetFilters,
    }),
    [filters, rows, derived, setCategory, setShow, setQuery, setCu, setCo, resetFilters],
  );

  return createElement(FiltersContext.Provider, { value }, children);
}

export function useFilters(): FiltersContextValue {
  const ctx = useContext(FiltersContext);
  if (!ctx) {
    throw new Error("useFilters must be used inside FiltersProvider");
  }
  return ctx;
}
