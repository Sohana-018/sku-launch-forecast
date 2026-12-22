import { useArtifacts } from "../lib/ArtifactsContext";
import { useFilters, type ProductSummaryRow } from "../lib/filters";

export default function Accuracy({
  filteredRows,
}: {
  filteredRows: readonly ProductSummaryRow[];
}) {
  const { data } = useArtifacts();
  const { totalCount } = useFilters();

  return (
    <section className="page-section">
      <header className="page-header">
        <h1>Accuracy</h1>
        <p className="page-subtitle">
          {filteredRows.length} of {totalCount} products in active filter scope
        </p>
      </header>

      <div className="panel">
        {data ? (
          <div className="kpi-grid">
            <div className="kpi-card">
              <span className="kpi-label">Dev holdout WAPE</span>
              <strong className="kpi-value">
                {(data.metricsFinal.dev_holdout.holdout_after.wape * 100).toFixed(2)}%
              </strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Interval coverage</span>
              <strong className="kpi-value">
                {(data.metricsFinal.dev_holdout.holdout_after.coverage * 100).toFixed(2)}%
              </strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Primary score</span>
              <strong className="kpi-value">
                {data.metricsFinal.dev_holdout.holdout_after.primary_score.toFixed(4)}
              </strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Holdout SKUs</span>
              <strong className="kpi-value">{data.metricsFinal.dev_holdout.n_dev_skus}</strong>
            </div>
          </div>
        ) : (
          <p>Loading metrics...</p>
        )}
        <p className="cost-caption">Cost weights are set in the sidebar.</p>
      </div>
    </section>
  );
}
