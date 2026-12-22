import { Link } from "react-router-dom";
import { type ProductSummaryRow } from "../lib/filters";
import { formatUnits } from "../lib/format";

// Changes 4 and 12 both land in src/routes/BuyPlan.tsx.
export default function BuyPlan({
  filteredRows,
}: {
  filteredRows: readonly ProductSummaryRow[];
}) {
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
      </header>

      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Products in plan</span>
          <strong className="kpi-value">{formatUnits(filteredRows.length)}</strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Expected 8-week units</span>
          <strong className="kpi-value">{formatUnits(totalExpected)}</strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Recommended buy units</span>
          <strong className="kpi-value">{formatUnits(totalBuy)}</strong>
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
                  <td className="num">{formatUnits(row.p10_total)}</td>
                  <td className="num">{formatUnits(row.p50_total)}</td>
                  <td className="num">{formatUnits(row.p90_total)}</td>
                  <td className="num">{formatUnits(row.buy_qty)}</td>
                  <td className="num">{formatUnits(row.ratio_used, { decimals: 2 })}</td>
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
