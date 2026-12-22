import { Link } from "react-router-dom";
import { useFilters, type ProductSummaryRow } from "../lib/filters";

// Changes 4 and 12 both land in src/routes/BuyPlan.tsx.
export default function BuyPlan({
  filteredRows,
}: {
  filteredRows: readonly ProductSummaryRow[];
}) {
  const { totalCount, cu, co } = useFilters();

  let totalBuy = 0;
  let totalExpected = 0;
  for (const row of filteredRows) {
    totalBuy += row.buy_qty;
    totalExpected += row.p50_total;
  }

  return (
    <section className="page-section">
      <header className="page-header">
        <h1>Buy plan</h1>
        <p className="page-subtitle" data-testid="buy-count">
          {filteredRows.length} of {totalCount} products &middot; Cu {cu} / Co {co}
        </p>
      </header>

      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Products in plan</span>
          <strong className="kpi-value">{filteredRows.length.toLocaleString()}</strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Expected 8-week units</span>
          <strong className="kpi-value">{Math.round(totalExpected).toLocaleString()}</strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Recommended buy units</span>
          <strong className="kpi-value">{Math.round(totalBuy).toLocaleString()}</strong>
        </div>
      </div>

      <div className="panel">
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>SKU</th>
                <th>Product</th>
                <th>Category</th>
                <th className="num">P10</th>
                <th className="num">P50</th>
                <th className="num">P90</th>
                <th className="num">Buy qty</th>
                <th className="num">Ratio</th>
                <th>Flag</th>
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
                  <td className="num">{Math.round(row.p10_total).toLocaleString()}</td>
                  <td className="num">{Math.round(row.p50_total).toLocaleString()}</td>
                  <td className="num">{Math.round(row.p90_total).toLocaleString()}</td>
                  <td className="num">{row.buy_qty.toLocaleString()}</td>
                  <td className="num">{row.ratio_used.toFixed(2)}</td>
                  <td>
                    <span className={row.is_low_conf ? "badge badge-warn" : "badge badge-ok"}>
                      {row.is_low_conf ? "Needs closer look" : "Ready"}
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
