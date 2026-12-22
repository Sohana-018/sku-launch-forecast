import { NavLink, useSearchParams } from "react-router-dom";
import { useFilters, type ShowFilter } from "../lib/filters";

const NAV_ITEMS = [
  { to: "/overview", label: "Overview" },
  { to: "/buy", label: "Buy plan" },
  { to: "/new", label: "New product" },
  { to: "/accuracy", label: "Accuracy" },
] as const;

export default function Sidebar() {
  const [searchParams] = useSearchParams();
  const {
    category,
    show,
    query,
    cu,
    co,
    categories,
    totalCount,
    filteredCount,
    hasActiveFilters,
    allRows,
    setCategory,
    setShow,
    setQuery,
    setCu,
    setCo,
    resetFilters,
  } = useFilters();

  const search = searchParams.toString();
  const suffix = search ? `?${search}` : "";

  return (
    <aside className="app-sidebar" aria-label="Global controls and navigation">
      <div className="sidebar-brand">
        <span className="sidebar-brand-title">SKU Launch Forecast</span>
        <span className="sidebar-brand-count" data-testid="sidebar-count">
          Showing {filteredCount} of {totalCount}
        </span>
      </div>

      <nav className="sidebar-nav" aria-label="Primary">
        {NAV_ITEMS.map((item) => (
          <NavLink
            key={item.to}
            to={`${item.to}${suffix}`}
            className={({ isActive }) =>
              isActive ? "sidebar-nav-link is-active" : "sidebar-nav-link"
            }
          >
            {item.label}
          </NavLink>
        ))}
      </nav>

      <section className="sidebar-group" aria-labelledby="sidebar-heading-filters">
        <div className="sidebar-group-header">
          <h2 id="sidebar-heading-filters" className="sidebar-heading">
            Filters
          </h2>
          {hasActiveFilters && (
            <button
              type="button"
              className="sidebar-clear-btn"
              onClick={resetFilters}
            >
              Reset
            </button>
          )}
        </div>

        <label className="sidebar-field">
          <span className="sidebar-label">Category</span>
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

        {/* TODO(change-12): add "Reviewed" option once the decisions store arrives in change 12. */}
        <label className="sidebar-field">
          <span className="sidebar-label">Show</span>
          <select
            aria-label="Show"
            value={show}
            onChange={(e) => setShow(e.target.value as ShowFilter)}
          >
            <option value="all">All</option>
            <option value="needs_closer_look">Needs a closer look</option>
          </select>
        </label>
      </section>

      <section className="sidebar-group" aria-labelledby="sidebar-heading-product">
        <h2 id="sidebar-heading-product" className="sidebar-heading">
          Product
        </h2>

        <label className="sidebar-field">
          <span className="sidebar-label">Search SKU or name</span>
          <input
            type="search"
            aria-label="Product search"
            list="sidebar-product-names"
            placeholder="Name or SKU-..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <datalist id="sidebar-product-names">
            {allRows.map((row) => (
              <option key={row.sku_id} value={row.sku_name}>
                {row.sku_id}
              </option>
            ))}
          </datalist>
        </label>
      </section>

      <section className="sidebar-group" aria-labelledby="sidebar-heading-costs">
        <h2 id="sidebar-heading-costs" className="sidebar-heading">
          Costs
        </h2>

        <div className="sidebar-cost-grid">
          <label className="sidebar-field">
            <span className="sidebar-label">Stockout (Cu)</span>
            <input
              type="number"
              aria-label="Stockout cost weight"
              min={0}
              step={1}
              value={cu}
              onChange={(e) => {
                const next = Number(e.target.value);
                if (Number.isFinite(next) && next >= 0) setCu(next);
              }}
            />
          </label>

          <label className="sidebar-field">
            <span className="sidebar-label">Leftover (Co)</span>
            <input
              type="number"
              aria-label="Leftover cost weight"
              min={0}
              step={1}
              value={co}
              onChange={(e) => {
                const next = Number(e.target.value);
                if (Number.isFinite(next) && next >= 0) setCo(next);
              }}
            />
          </label>
        </div>

        <p className="sidebar-source">
          Data: static R4 predictions &amp; FULL_CODE artifacts
        </p>
      </section>
    </aside>
  );
}
