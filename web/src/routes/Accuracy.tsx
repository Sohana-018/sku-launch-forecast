import { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useArtifacts } from "../lib/ArtifactsContext";
import { formatPercent, formatUnits } from "../lib/format";
import type { BootstrapInterval, OriginHoldoutEntry } from "../lib/types";

function formatSignedFixed(n: number, decimals = 4): string {
  const safe = Number.isFinite(n) ? n : 0;
  const formatted = formatUnits(Math.abs(safe), { decimals });
  if (safe > 0) return `+${formatted}`;
  if (safe < 0) return `−${formatted}`;
  return formatted;
}

function formatCi(interval: BootstrapInterval, decimals = 4): string {
  return `[${formatSignedFixed(interval.ci_low, decimals)}, ${formatSignedFixed(interval.ci_high, decimals)}]`;
}

export default function Accuracy() {
  const { data } = useArtifacts();

  const origins = useMemo(() => {
    const byOrigin = data?.metricsFinal.dev_holdout_by_origin;
    if (!byOrigin) return [];
    return Object.entries(byOrigin)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([cutoff, entry]: [string, OriginHoldoutEntry]) => ({
        cutoff,
        ...entry,
      }));
  }, [data]);

  const originMeans = useMemo(() => {
    if (origins.length === 0) return null;
    const sum = origins.reduce(
      (acc, row) => ({
        wape: acc.wape + row.holdout_after.wape,
        coverage: acc.coverage + row.holdout_after.coverage,
        primary: acc.primary + row.holdout_after.primary_score,
        baselinePrimary: acc.baselinePrimary + (row.baseline_holdout?.primary_score ?? 0),
        hasBaseline: acc.hasBaseline && Boolean(row.baseline_holdout),
      }),
      { wape: 0, coverage: 0, primary: 0, baselinePrimary: 0, hasBaseline: true },
    );
    const n = origins.length;
    return {
      wape: sum.wape / n,
      coverage: sum.coverage / n,
      primary: sum.primary / n,
      baselinePrimary: sum.hasBaseline ? sum.baselinePrimary / n : null,
    };
  }, [origins]);

  if (!data) {
    return (
      <section className="page-section">
        <header className="page-header">
          <h1>Accuracy</h1>
        </header>
        <div className="panel">
          <p>Loading metrics...</p>
        </div>
      </section>
    );
  }

  const { dev_holdout, organizers_baseline_dev, train_oof, bootstrap } = data.metricsFinal;
  const o1DeltaPrimary =
    dev_holdout.holdout_after.primary_score - organizers_baseline_dev.metrics.primary_score;

  const originChartData = origins.map((row) => ({
    label: row.origin,
    ours: Number(row.holdout_after.primary_score.toFixed(4)),
    baseline: row.baseline_holdout
      ? Number(row.baseline_holdout.primary_score.toFixed(4))
      : undefined,
  }));

  const originLabelMap = new Map(origins.map((o) => [o.cutoff, o.origin]));

  return (
    <section className="page-section">
      <header className="hero">
        <span className="hero-kicker">Holdout evaluation</span>
        <h1>Accuracy</h1>
        <p>
          Holdout evaluation across the initial dev split (O1) and four rolling launch cutoffs.
        </p>
      </header>

      <div className="metric-bar" aria-label="Primary holdout metrics">
        <div className="metric-cell">
          <span className="metric-label">Dev holdout WAPE</span>
          <strong className="metric-value">
            {formatPercent(dev_holdout.holdout_after.wape, 2)}
          </strong>
          <span className="metric-sub">O1 ({formatUnits(dev_holdout.n_dev_skus)} SKUs)</span>
        </div>
        <div className="metric-cell">
          <span className="metric-label">Interval coverage</span>
          <strong className="metric-value">
            {formatPercent(dev_holdout.holdout_after.coverage, 2)}
          </strong>
          <span className="metric-sub">target 80.00%</span>
        </div>
        <div className="metric-cell">
          <span className="metric-label">Primary score</span>
          <strong className="metric-value">
            {formatUnits(dev_holdout.holdout_after.primary_score, { decimals: 4 })}
          </strong>
          <span className="metric-sub">
            {formatSignedFixed(o1DeltaPrimary)} vs baseline
          </span>
        </div>
        <div className="metric-cell">
          <span className="metric-label">Holdout SKUs</span>
          <strong className="metric-value">{formatUnits(dev_holdout.n_dev_skus)}</strong>
          <span className="metric-sub">cutoff {dev_holdout.train_cutoff}</span>
        </div>
      </div>

      <section className="panel" aria-labelledby="baseline-comparison-heading">
        <div className="panel-header">
          <h2 id="baseline-comparison-heading">
            Model vs baseline and calibration (O1, {formatUnits(dev_holdout.n_dev_skus)} SKUs)
          </h2>
          <p className="panel-caption">
            Conformal offset q = {formatUnits(dev_holdout.q, { decimals: 4 })} (O1 holdout) ·{" "}
            {formatUnits(train_oof.q, { decimals: 4 })} (train OOF)
          </p>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col" className="num">WAPE</th>
                <th scope="col" className="num">Coverage</th>
                <th scope="col" className="num">Coverage err.</th>
                <th scope="col" className="num">Scaled interval score</th>
                <th scope="col" className="num">Primary score</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Organisers&apos; baseline</td>
                <td className="num">{formatPercent(organizers_baseline_dev.metrics.wape, 2)}</td>
                <td className="num">{formatPercent(organizers_baseline_dev.metrics.coverage, 2)}</td>
                <td className="num">{formatPercent(organizers_baseline_dev.metrics.coverage_error, 2)}</td>
                <td className="num">
                  {formatUnits(organizers_baseline_dev.metrics.scaled_interval_score, { decimals: 4 })}
                </td>
                <td className="num">
                  {formatUnits(organizers_baseline_dev.metrics.primary_score, { decimals: 4 })}
                </td>
              </tr>
              <tr>
                <td>Before calibration</td>
                <td className="num">{formatPercent(dev_holdout.holdout_before.wape, 2)}</td>
                <td className="num">{formatPercent(dev_holdout.holdout_before.coverage, 2)}</td>
                <td className="num">{formatPercent(dev_holdout.holdout_before.coverage_error, 2)}</td>
                <td className="num">
                  {formatUnits(dev_holdout.holdout_before.scaled_interval_score, { decimals: 4 })}
                </td>
                <td className="num">
                  {formatUnits(dev_holdout.holdout_before.primary_score, { decimals: 4 })}
                </td>
              </tr>
              <tr className="is-highlight-row">
                <td>
                  <strong>After calibration (shipped)</strong>
                </td>
                <td className="num">{formatPercent(dev_holdout.holdout_after.wape, 2)}</td>
                <td className="num">{formatPercent(dev_holdout.holdout_after.coverage, 2)}</td>
                <td className="num">{formatPercent(dev_holdout.holdout_after.coverage_error, 2)}</td>
                <td className="num">
                  {formatUnits(dev_holdout.holdout_after.scaled_interval_score, { decimals: 4 })}
                </td>
                <td className="num">
                  <strong>
                    {formatUnits(dev_holdout.holdout_after.primary_score, { decimals: 4 })}
                  </strong>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="cost-caption">Cost weights can be adjusted from the top bar.</p>
      </section>

      {origins.length > 0 && (
        <div className="accuracy-grid">
          <section className="panel" aria-labelledby="rolling-origins-heading">
            <div className="panel-header">
              <h2 id="rolling-origins-heading">Four rolling origins</h2>
              <p className="panel-caption">Each origin trains only on launches before its cutoff</p>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Origin</th>
                    <th scope="col">Cutoff</th>
                    <th scope="col" className="num">Train</th>
                    <th scope="col" className="num">Dev</th>
                    <th scope="col" className="num">WAPE</th>
                    <th scope="col" className="num">Coverage</th>
                    <th scope="col" className="num">Primary</th>
                    <th scope="col" className="num">Baseline</th>
                  </tr>
                </thead>
                <tbody>
                  {origins.map((row) => (
                    <tr key={row.cutoff}>
                      <td>{row.origin}</td>
                      <td>{row.cutoff}</td>
                      <td className="num">{formatUnits(row.n_train_skus)}</td>
                      <td className="num">{formatUnits(row.n_dev_skus)}</td>
                      <td className="num">{formatPercent(row.holdout_after.wape, 2)}</td>
                      <td className="num">{formatPercent(row.holdout_after.coverage, 2)}</td>
                      <td className="num">
                        {formatUnits(row.holdout_after.primary_score, { decimals: 4 })}
                      </td>
                      <td className="num">
                        {row.baseline_holdout
                          ? formatUnits(row.baseline_holdout.primary_score, { decimals: 4 })
                          : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
                {originMeans && (
                  <tfoot>
                    <tr>
                      <td colSpan={4}>Mean</td>
                      <td className="num">{formatPercent(originMeans.wape, 2)}</td>
                      <td className="num">{formatPercent(originMeans.coverage, 2)}</td>
                      <td className="num">{formatUnits(originMeans.primary, { decimals: 4 })}</td>
                      <td className="num">
                        {originMeans.baselinePrimary !== null
                          ? formatUnits(originMeans.baselinePrimary, { decimals: 4 })
                          : "—"}
                      </td>
                    </tr>
                  </tfoot>
                )}
              </table>
            </div>
          </section>

          <section className="panel" aria-labelledby="origin-chart-heading">
            <div className="panel-header">
              <h2 id="origin-chart-heading">Primary score by origin</h2>
              <p className="panel-caption">Higher is better (0.0 to 0.8 scale)</p>
            </div>
            <div className="chart-panel-body" style={{ height: 240 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={originChartData}
                  margin={{ top: 18, right: 12, left: 0, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="2 2" vertical={false} stroke="var(--grid-line)" />
                  <XAxis
                    dataKey="label"
                    tick={{ fontSize: 12, fill: "var(--text)" }}
                    axisLine={{ stroke: "var(--border-strong)" }}
                    tickLine={false}
                  />
                  <YAxis
                    domain={[0, 0.8]}
                    tick={{ fontSize: 11, fill: "var(--text-subtle)" }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    cursor={{ fill: "var(--surface-hover)" }}
                    contentStyle={{
                      backgroundColor: "var(--card-elevated)",
                      border: "1px solid var(--border-strong)",
                      borderRadius: 6,
                      fontSize: 12,
                      color: "var(--text)",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="ours" name="Shipped model" fill="var(--accent)" radius={[3, 3, 0, 0]}>
                    <LabelList
                      dataKey="ours"
                      position="top"
                      formatter={(v) => formatUnits(Number(v ?? 0), { decimals: 3 })}
                      style={{ fontSize: 10, fill: "var(--text)" }}
                    />
                  </Bar>
                  <Bar dataKey="baseline" name="Baseline" fill="var(--bar-muted)" radius={[3, 3, 0, 0]}>
                    <LabelList
                      dataKey="baseline"
                      position="top"
                      formatter={(v) => formatUnits(Number(v ?? 0), { decimals: 3 })}
                      style={{ fontSize: 10, fill: "var(--text-muted)" }}
                    />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>
        </div>
      )}

      {bootstrap && (
        <div className="accuracy-grid">
          <section className="panel" aria-labelledby="bootstrap-baseline-heading">
            <div className="panel-header">
              <h2 id="bootstrap-baseline-heading">Paired bootstrap: ours vs baseline</h2>
              <p className="panel-caption">Per-SKU primary score difference (&gt; 0 favors ours)</p>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Origin</th>
                    <th scope="col" className="num">SKUs</th>
                    <th scope="col" className="num">Diff</th>
                    <th scope="col" className="num">95% CI</th>
                    <th scope="col" className="num">Win rate</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(bootstrap.ours_vs_baseline.per_origin)
                    .sort(([a], [b]) => a.localeCompare(b))
                    .map(([cutoff, interval]) => (
                      <tr key={cutoff}>
                        <td>{originLabelMap.get(cutoff) ?? cutoff}</td>
                        <td className="num">{formatUnits(interval.n_skus)}</td>
                        <td
                          className={`num ${
                            interval.point_diff > 0 ? "delta-pos" : "delta-neg"
                          }`}
                        >
                          {formatSignedFixed(interval.point_diff, 4)}
                        </td>
                        <td className="num">{formatCi(interval, 4)}</td>
                        <td className="num">{formatPercent(interval.share_a_beats_b, 1)}</td>
                      </tr>
                    ))}
                </tbody>
                <tfoot>
                  <tr>
                    <td>Pooled</td>
                    <td className="num">{formatUnits(bootstrap.ours_vs_baseline.pooled.n_skus)}</td>
                    <td
                      className={`num ${
                        bootstrap.ours_vs_baseline.pooled.point_diff > 0
                          ? "delta-pos"
                          : "delta-neg"
                      }`}
                    >
                      {formatSignedFixed(bootstrap.ours_vs_baseline.pooled.point_diff, 4)}
                    </td>
                    <td className="num">{formatCi(bootstrap.ours_vs_baseline.pooled, 4)}</td>
                    <td className="num">
                      {formatPercent(bootstrap.ours_vs_baseline.pooled.share_a_beats_b, 1)}
                    </td>
                  </tr>
                </tfoot>
              </table>
            </div>
          </section>

          <section className="panel" aria-labelledby="bootstrap-cal-heading">
            <div className="panel-header">
              <h2 id="bootstrap-cal-heading">Paired bootstrap: calibrated vs uncalibrated</h2>
              <p className="panel-caption">
                Per-SKU interval score difference (&lt; 0 favors calibrated)
              </p>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th scope="col">Origin</th>
                    <th scope="col" className="num">SKUs</th>
                    <th scope="col" className="num">Diff</th>
                    <th scope="col" className="num">95% CI</th>
                    <th scope="col" className="num">Win rate</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(bootstrap.calibrated_vs_uncalibrated.per_origin)
                    .sort(([a], [b]) => a.localeCompare(b))
                    .map(([cutoff, interval]) => (
                      <tr key={cutoff}>
                        <td>{originLabelMap.get(cutoff) ?? cutoff}</td>
                        <td className="num">{formatUnits(interval.n_skus)}</td>
                        <td
                          className={`num ${
                            interval.point_diff < 0 ? "delta-pos" : "delta-neg"
                          }`}
                        >
                          {formatSignedFixed(interval.point_diff, 2)}
                        </td>
                        <td className="num">{formatCi(interval, 2)}</td>
                        <td className="num">{formatPercent(interval.share_a_beats_b, 1)}</td>
                      </tr>
                    ))}
                </tbody>
                <tfoot>
                  <tr>
                    <td>Pooled</td>
                    <td className="num">
                      {formatUnits(bootstrap.calibrated_vs_uncalibrated.pooled.n_skus)}
                    </td>
                    <td
                      className={`num ${
                        bootstrap.calibrated_vs_uncalibrated.pooled.point_diff < 0
                          ? "delta-pos"
                          : "delta-neg"
                      }`}
                    >
                      {formatSignedFixed(bootstrap.calibrated_vs_uncalibrated.pooled.point_diff, 2)}
                    </td>
                    <td className="num">
                      {formatCi(bootstrap.calibrated_vs_uncalibrated.pooled, 2)}
                    </td>
                    <td className="num">
                      {formatPercent(bootstrap.calibrated_vs_uncalibrated.pooled.share_a_beats_b, 1)}
                    </td>
                  </tr>
                </tfoot>
              </table>
            </div>
          </section>
        </div>
      )}

      {bootstrap?.baseline_verification && (
        <p className="panel-caption">{bootstrap.baseline_verification}</p>
      )}
    </section>
  );
}
