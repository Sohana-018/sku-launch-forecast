import { Link } from "react-router-dom";
import { useFilters, type ProductSummaryRow } from "../lib/filters";

interface CategoryStats {
  category: string;
  p50Total: number;
  buyQty: number;
  lowConf: number;
}

function summarizeCategories(rows: readonly ProductSummaryRow[]): CategoryStats[] {
  const map = new Map<string, CategoryStats>();
  for (const row of rows) {
    const existing = map.get(row.category);
    if (existing) {
      existing.p50Total += row.p50_total;
      existing.buyQty += row.buy_qty;
      existing.lowConf += row.is_low_conf ? 1 : 0;
    } else {
      map.set(row.category, {
        category: row.category,
        p50Total: row.p50_total,
        buyQty: row.buy_qty,
        lowConf: row.is_low_conf ? 1 : 0,
      });
    }
  }
  return Array.from(map.values()).sort((a, b) => a.category.localeCompare(b.category));
}

export default function Overview({
  filteredRows,
}: {
  filteredRows: readonly ProductSummaryRow[];
}) {
  const { totalCount } = useFilters();

  let totalP50 = 0;
  let totalBuy = 0;
  let lowConfCount = 0;
  for (const row of filteredRows) {
    totalP50 += row.p50_total;
    totalBuy += row.buy_qty;
    if (row.is_low_conf) lowConfCount += 1;
  }

  const categoryRows = summarizeCategories(filteredRows);

  return (
    <section className="page-section">
      <header className="page-header">
        <h1>Overview</h1>
        <p className="page-subtitle" data-testid="overview-count">
          {filteredRows.length} of {totalCount} products in current view
        </p>
      </header>

      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Products</span>
          <strong className="kpi-value">{filteredRows.length.toLocaleString()}</strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Expected 8-week units</span>
          <strong className="kpi-value">{Math.round(totalP50).toLocaleString()}</strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Recommended buy</span>
          <strong className="kpi-value">{Math.round(totalBuy).toLocaleString()}</strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Needs a closer look</span>
          <strong className="kpi-value">{lowConfCount.toLocaleString()}</strong>
        </div>
      </div>

      <div className="panel">
        <h2>Category breakdown</h2>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Category</th>
                <th className="num">Expected 8-wk (P50)</th>
                <th className="num">Recommended buy</th>
                <th className="num">Needs closer look</th>
              </tr>
            </thead>
            <tbody>
              {categoryRows.map((cat) => (
                <tr key={cat.category}>
                  <td>{cat.category}</td>
                  <td className="num">{Math.round(cat.p50Total).toLocaleString()}</td>
                  <td className="num">{Math.round(cat.buyQty).toLocaleString()}</td>
                  <td className="num">{cat.lowConf}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="panel">
        <h2>Products</h2>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>SKU</th>
                <th>Product</th>
                <th>Category</th>
                <th>Sub-category</th>
                <th className="num">Expected (P50)</th>
                <th className="num">Buy qty</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {filteredRows.map((row) => (
                <tr key={row.sku_id}>
                  <td>
                    <Link to={`/product/${encodeURIComponent(row.sku_id)}`}>{row.sku_id}</Link>
                  </td>
                  <td>{row.sku_name}</td>
                  <td>{row.category}</td>
                  <td>{row.sub_category}</td>
                  <td className="num">{Math.round(row.p50_total).toLocaleString()}</td>
                  <td className="num">{row.buy_qty.toLocaleString()}</td>
                  <td>
                    <span className={row.is_low_conf ? "badge badge-warn" : "badge badge-ok"}>
                      {row.is_low_conf ? "Needs closer look" : "Standard"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
