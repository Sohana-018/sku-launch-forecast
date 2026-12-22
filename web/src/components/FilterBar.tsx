import { useFilters, type ShowFilter } from "../lib/filters";
import { formatUnits } from "../lib/format";

export default function FilterBar() {
  const {
    category,
    show,
    query,
    categories,
    totalCount,
    filteredCount,
    hasActiveFilters,
    allRows,
    setCategory,
    setShow,
    setQuery,
    resetFilters,
  } = useFilters();

  return (
    <div className="filter-bar" role="region" aria-label="Product filters">
      <div className="filter-bar-controls">
        <label className="filter-inline-search">
          <span className="sr-only">Search SKU or name</span>
          <input
            type="search"
            aria-label="Product search"
            list="filterbar-product-names"
            placeholder="Search SKU or product name..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <datalist id="filterbar-product-names">
            {allRows.map((row) => (
              <option key={row.sku_id} value={row.sku_name}>
                {row.sku_id}
              </option>
            ))}
          </datalist>
        </label>

        <label className="filter-inline-select">
          <span className="filter-inline-label">Category</span>
          <select
            aria-label="Category"
            value={category}
            onChange={(e) => setCategory(e.target.value)}
          >
            <option value="">All categories</option>
            {categories.map((cat) => (
              <option key={cat} value={cat}>
                {cat}
              </option>
            ))}
          </select>
        </label>

        <label className="filter-inline-select">
          <span className="filter-inline-label">Show</span>
          <select
            aria-label="Show"
            value={show}
            onChange={(e) => setShow(e.target.value as ShowFilter)}
          >
            <option value="all">All products</option>
            <option value="needs_closer_look">Needs a closer look</option>
            <option value="reviewed">Reviewed</option>
          </select>
        </label>

        {hasActiveFilters && (
          <button type="button" className="filter-clear-btn" onClick={resetFilters}>
            Clear filters
          </button>
        )}
      </div>

      <span className="filter-bar-count">
        Showing <strong>{formatUnits(filteredCount)}</strong> of {formatUnits(totalCount)}
      </span>
    </div>
  );
}
