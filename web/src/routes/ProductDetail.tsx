import { Link, useParams } from "react-router-dom";
import { useArtifacts } from "../lib/ArtifactsContext";
import { useFilters, type ProductSummaryRow } from "../lib/filters";

export default function ProductDetail() {
  const { sku } = useParams();
  const { data } = useArtifacts();
  const { allRows, filteredRows } = useFilters();

  let row: ProductSummaryRow | undefined;
  for (const candidate of allRows) {
    if (candidate.sku_id === sku) {
      row = candidate;
      break;
    }
  }

  let inFiltered = false;
  for (const candidate of filteredRows) {
    if (candidate.sku_id === sku) {
      inFiltered = true;
      break;
    }
  }

  let explanationText = "";
  if (data && sku) {
    for (const item of data.explanations) {
      if (item.sku_id === sku) {
        explanationText = item.plain_statement;
        break;
      }
    }
  }

  return (
    <section className="page-section">
      <header className="page-header">
        <h1>Product: {sku}</h1>
      </header>

      {row ? (
        <div className="panel">
          <h2>{row.sku_name}</h2>
          <p className="detail-meta">
            {row.category} &middot; {row.sub_category} &middot; Launch {row.launch_date}
          </p>
          {!inFiltered && (
            <p className="detail-meta">Hidden by the current sidebar filters.</p>
          )}
          {explanationText && <p>{explanationText}</p>}
          <div className="kpi-grid">
            <div className="kpi-card">
              <span className="kpi-label">P10 &ndash; P90</span>
              <strong className="kpi-value">
                {Math.round(row.p10_total).toLocaleString()} &ndash;{" "}
                {Math.round(row.p90_total).toLocaleString()}
              </strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Expected (P50)</span>
              <strong className="kpi-value">{Math.round(row.p50_total).toLocaleString()}</strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Recommended buy</span>
              <strong className="kpi-value">{row.buy_qty.toLocaleString()}</strong>
            </div>
          </div>
          <p>
            <Link to="/overview">Back to Overview</Link>
          </p>
        </div>
      ) : (
        <div className="panel">
          <p>Unknown SKU: {sku}.</p>
          <p>
            <Link to="/overview">Back to Overview</Link>
          </p>
        </div>
      )}
    </section>
  );
}
