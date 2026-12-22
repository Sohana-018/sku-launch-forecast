import { useMemo, useState, type KeyboardEvent } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import type { ProductSummaryRow } from "../lib/filters";
import { formatUnits } from "../lib/format";

export type SortKey =
  | "name"
  | "category"
  | "sub_category"
  | "low"
  | "expected"
  | "high"
  | "order"
  | "unsure";

export type SortDir = "asc" | "desc";

const DEFAULT_SORT: SortKey = "expected";
const DEFAULT_DIR: SortDir = "desc";
const PAGE_SIZE_OPTIONS = [15, 25, 50, 0] as const;

const NUMERIC_KEYS = new Set<SortKey>(["low", "expected", "high", "order", "unsure"]);

interface ColumnDef {
  key: SortKey;
  label: string;
  numeric: boolean;
  colClass: string;
}

const COLUMNS: readonly ColumnDef[] = [
  { key: "name", label: "name", numeric: false, colClass: "col-name" },
  { key: "category", label: "category", numeric: false, colClass: "col-category" },
  { key: "sub_category", label: "sub-category", numeric: false, colClass: "col-sub-category" },
  { key: "low", label: "low", numeric: true, colClass: "col-low" },
  { key: "expected", label: "expected", numeric: true, colClass: "col-expected" },
  { key: "high", label: "high", numeric: true, colClass: "col-high" },
  { key: "order", label: "order", numeric: true, colClass: "col-order" },
  { key: "unsure", label: "unsure", numeric: true, colClass: "col-unsure" },
];

function parseSortKey(raw: string | null): SortKey {
  switch (raw) {
    case "name":
    case "category":
    case "sub_category":
    case "low":
    case "expected":
    case "high":
    case "order":
    case "unsure":
      return raw;
    default:
      return DEFAULT_SORT;
  }
}

function parseSortDir(raw: string | null, sortKey: SortKey): SortDir {
  if (raw === "asc" || raw === "desc") return raw;
  return sortKey === DEFAULT_SORT ? DEFAULT_DIR : NUMERIC_KEYS.has(sortKey) ? "desc" : "asc";
}

function compareRows(a: ProductSummaryRow, b: ProductSummaryRow, key: SortKey, dir: SortDir): number {
  const factor = dir === "asc" ? 1 : -1;
  let cmp = 0;

  switch (key) {
    case "name":
      cmp = a.sku_name.localeCompare(b.sku_name);
      break;
    case "category":
      cmp = a.category.localeCompare(b.category);
      break;
    case "sub_category":
      cmp = a.sub_category.localeCompare(b.sub_category);
      break;
    case "low":
      cmp = a.p10_total - b.p10_total;
      break;
    case "expected":
      cmp = a.p50_total - b.p50_total;
      break;
    case "high":
      cmp = a.p90_total - b.p90_total;
      break;
    case "order":
      cmp = a.buy_qty - b.buy_qty;
      break;
    case "unsure":
      cmp = a.unsure_score - b.unsure_score;
      break;
  }

  if (cmp !== 0) return cmp * factor;
  return a.sku_id.localeCompare(b.sku_id);
}

export default function ProductTable({
  filteredRows,
  totalCount,
}: {
  filteredRows: readonly ProductSummaryRow[];
  totalCount: number;
}) {
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();
  const [pageSize, setPageSize] = useState<number>(15);
  const [page, setPage] = useState<number>(1);

  const sortKey = parseSortKey(searchParams.get("sort"));
  const sortDir = parseSortDir(searchParams.get("dir"), sortKey);

  const sortedRows = useMemo(() => {
    const copy = [...filteredRows];
    copy.sort((a, b) => compareRows(a, b, sortKey, sortDir));
    return copy;
  }, [filteredRows, sortKey, sortDir]);

  const effectivePageSize = pageSize === 0 ? sortedRows.length || 1 : pageSize;
  const totalPages = Math.max(1, Math.ceil(sortedRows.length / effectivePageSize));
  const safePage = Math.min(page, totalPages);
  const startIdx = (safePage - 1) * effectivePageSize;
  const endIdx = Math.min(startIdx + effectivePageSize, sortedRows.length);
  const visibleRows = pageSize === 0 ? sortedRows : sortedRows.slice(startIdx, endIdx);

  function toggleSort(nextKey: SortKey) {
    const next = new URLSearchParams(searchParams);
    let nextDir: SortDir;
    if (nextKey === sortKey) {
      nextDir = sortDir === "desc" ? "asc" : "desc";
    } else {
      nextDir = NUMERIC_KEYS.has(nextKey) ? "desc" : "asc";
    }
    next.set("sort", nextKey);
    next.set("dir", nextDir);
    setPage(1);
    setSearchParams(next, { replace: true });
  }

  function navigateToSku(skuId: string) {
    const nextParams = new URLSearchParams(searchParams);
    nextParams.delete("sort");
    nextParams.delete("dir");
    const suffix = nextParams.toString();
    navigate(`/product/${encodeURIComponent(skuId)}${suffix ? `?${suffix}` : ""}`);
  }

  function handleRowKeyDown(e: KeyboardEvent<HTMLTableRowElement>, skuId: string) {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      navigateToSku(skuId);
    }
  }

  return (
    <section className="product-table-section">
      <div className="table-toolbar">
        <p className="table-count-line" data-testid="table-count">
          Showing {formatUnits(sortedRows.length > 0 ? startIdx + 1 : 0)}–{formatUnits(endIdx)} of{" "}
          {formatUnits(sortedRows.length)}
          {sortedRows.length !== totalCount ? ` (filtered from ${formatUnits(totalCount)})` : ""}
        </p>

        <div className="table-page-size">
          <label htmlFor="catalogue-page-size">Rows</label>
          <select
            id="catalogue-page-size"
            value={pageSize}
            onChange={(e) => {
              setPageSize(Number(e.target.value));
              setPage(1);
            }}
          >
            {PAGE_SIZE_OPTIONS.map((size) => (
              <option key={size} value={size}>
                {size === 0 ? "All" : size}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="panel product-table-panel">
        <div className="product-table-scroll">
          <table className="data-table product-table">
            <colgroup>
              {COLUMNS.map((col) => (
                <col key={col.key} className={col.colClass} />
              ))}
            </colgroup>
            <thead>
              <tr>
                {COLUMNS.map((col) => {
                  const isActive = col.key === sortKey;
                  const ariaSort = isActive
                    ? sortDir === "asc"
                      ? "ascending"
                      : "descending"
                    : "none";
                  return (
                    <th
                      key={col.key}
                      scope="col"
                      aria-sort={ariaSort}
                      className={col.numeric ? "num sticky-th" : "sticky-th"}
                    >
                      <button
                        type="button"
                        className={col.numeric ? "sort-btn sort-btn-num" : "sort-btn"}
                        onClick={() => toggleSort(col.key)}
                      >
                        <span>{col.label}</span>
                        <span className="sort-indicator" aria-hidden="true">
                          {isActive ? (sortDir === "asc" ? "▲" : "▼") : ""}
                        </span>
                      </button>
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {visibleRows.map((row) => (
                <tr
                  key={row.sku_id}
                  tabIndex={0}
                  role="link"
                  aria-label={`${row.sku_name} (${row.sku_id})`}
                  className="clickable-row"
                  onClick={() => navigateToSku(row.sku_id)}
                  onKeyDown={(e) => handleRowKeyDown(e, row.sku_id)}
                >
                  <td>
                    <div className="product-name-main">{row.sku_name}</div>
                    <div className="product-sku-sub">{row.sku_id}</div>
                  </td>
                  <td>{row.category}</td>
                  <td>{row.sub_category}</td>
                  <td className="num">{formatUnits(row.p10_total)}</td>
                  <td className="num">{formatUnits(row.p50_total)}</td>
                  <td className="num">{formatUnits(row.p90_total)}</td>
                  <td className="num">{formatUnits(row.buy_qty)}</td>
                  <td className="num">{formatUnits(row.unsure_score, { decimals: 1 })}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {pageSize !== 0 && totalPages > 1 && (
          <div className="table-pagination" role="navigation" aria-label="Catalogue pagination">
            <span className="pagination-status">
              Page <strong>{safePage}</strong> of {totalPages}
            </span>
            <div className="pagination-buttons">
              <button
                type="button"
                className="btn-secondary btn-sm"
                disabled={safePage <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
              >
                ← Previous
              </button>
              <button
                type="button"
                className="btn-secondary btn-sm"
                disabled={safePage >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              >
                Next →
              </button>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
