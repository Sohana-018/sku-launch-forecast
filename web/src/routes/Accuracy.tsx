import { useArtifacts } from "../lib/ArtifactsContext";
import { formatPercent, formatUnits } from "../lib/format";

export default function Accuracy() {
  const { data } = useArtifacts();

  return (
    <section className="page-section">
      <header className="page-header">
        <h1>Accuracy</h1>
      </header>

      <div className="panel">
        {data ? (
          <div className="kpi-grid">
            <div className="kpi-card">
              <span className="kpi-label">Dev holdout WAPE</span>
              <strong className="kpi-value">
                {formatPercent(data.metricsFinal.dev_holdout.holdout_after.wape, 2)}
              </strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Interval coverage</span>
              <strong className="kpi-value">
                {formatPercent(data.metricsFinal.dev_holdout.holdout_after.coverage, 2)}
              </strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Primary score</span>
              <strong className="kpi-value">
                {formatUnits(data.metricsFinal.dev_holdout.holdout_after.primary_score, { decimals: 4 })}
              </strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Holdout SKUs</span>
              <strong className="kpi-value">{formatUnits(data.metricsFinal.dev_holdout.n_dev_skus)}</strong>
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
