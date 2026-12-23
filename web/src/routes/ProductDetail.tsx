import { Link, useParams, useSearchParams } from "react-router-dom";
import Breakdown from "../components/Breakdown";
import WeeklyChart from "../components/WeeklyChart";
import { useArtifacts } from "../lib/ArtifactsContext";
import { useFilters, type ProductSummaryRow } from "../lib/filters";
import { formatUnits } from "../lib/format";
import { leftoverRisk } from "../lib/leftover";
import { plainLabel } from "../lib/plain";
import type { ExplanationRow } from "../lib/types";

export default function ProductDetail() {
  const { sku } = useParams();
  const [searchParams, setSearchParams] = useSearchParams();
  const { data } = useArtifacts();
  const { allRows, filteredRows, co } = useFilters();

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

  let explanationRow: ExplanationRow | undefined;
  if (data && sku) {
    for (const item of data.explanations) {
      if (item.sku_id === sku) {
        explanationRow = item;
        break;
      }
    }
  }

  const breakdownOpen = searchParams.get("breakdown") === "1";
  const risk = row ? leftoverRisk(row, co) : null;

  function toggleBreakdown() {
    const next = new URLSearchParams(searchParams);
    if (breakdownOpen) {
      next.delete("breakdown");
    } else {
      next.set("breakdown", "1");
    }
    setSearchParams(next, { replace: true });
  }

  return (
    <section className="page-section">
      <header className="hero">
        <nav className="breadcrumb" aria-label="Breadcrumb">
          <Link to="/overview">← Overview</Link>
          <span aria-hidden="true">/</span>
          <span>{sku}</span>
        </nav>
        <h1>{row ? row.sku_name : `Product: ${sku}`}</h1>
        {row && (
          <p>
            {row.sku_id} &middot; {row.category} &middot; {row.sub_category} &middot; Launch{" "}
            {row.launch_date}
          </p>
        )}
      </header>

      {row ? (
        <>
          <div className="panel">
            {!inFiltered && (
              <p className="detail-meta">Hidden by the current filters.</p>
            )}
            {explanationRow?.plain_statement && <p>{explanationRow.plain_statement}</p>}
            <div className="metric-bar">
              <div className="metric-cell">
                <span className="metric-label">{plainLabel("P10 \u2013 P90")}</span>
                <strong className="metric-value">
                  {formatUnits(row.p10_total)} &ndash; {formatUnits(row.p90_total)}
                </strong>
                <span className="metric-sub">8-week likely range</span>
              </div>
              <div className="metric-cell">
                <span className="metric-label">{plainLabel("Expected (P50)")}</span>
                <strong className="metric-value">{formatUnits(row.p50_total)}</strong>
                <span className="metric-sub">8-week middle estimate</span>
              </div>
              <div className="metric-cell">
                <span className="metric-label">{plainLabel("Recommended buy")}</span>
                <strong className="metric-value">{formatUnits(row.buy_qty)}</strong>
                <span className="metric-sub">cost-aware order</span>
              </div>
              <div className="metric-cell">
                <span className="metric-label">{plainLabel("Unsure score")}</span>
                <strong className="metric-value" data-testid="unsure-score">
                  {formatUnits(row.unsure_score, { decimals: 1 })}
                </strong>
                <span className="metric-sub">0–100 uncertainty scale</span>
              </div>
            </div>
            {risk && (risk.level !== "none" || risk.shortfallUnits > 0) && (
              <p className="cost-caption" data-testid="leftover-risk-sentence">
                {risk.level !== "none" && (
                  <>
                    If demand lands at the low end you would sell about{" "}
                    {formatUnits(row.p10_total)} of the {formatUnits(row.buy_qty)} you order,
                    leaving about {formatUnits(risk.leftoverUnits)} units, roughly Rs{" "}
                    {formatUnits(risk.leftoverCost)} to mark down.
                  </>
                )}
                {risk.level !== "none" && risk.shortfallUnits > 0 ? " " : ""}
                {risk.shortfallUnits > 0 && (
                  <>
                    At the high end you would run short by about{" "}
                    {formatUnits(risk.shortfallUnits)} units.
                  </>
                )}
              </p>
            )}
            <p>
              <Link to="/overview">Back to Overview</Link>
            </p>
          </div>

          {data && (
            <WeeklyChart
              skuId={row.sku_id}
              launchDate={row.launch_date}
              weeklyRows={data.weekly}
              holidayWeeks={data.holidayWeeks}
            />
          )}

          {explanationRow && (
            <section className="panel">
              <button
                type="button"
                className="breakdown-toggle"
                aria-expanded={breakdownOpen}
                onClick={toggleBreakdown}
              >
                <span>How the expected units add up</span>
                <span aria-hidden="true">{breakdownOpen ? "▲" : "▼"}</span>
              </button>
              {breakdownOpen && <Breakdown explanation={explanationRow} expectedTotal={row.p50_total} />}
            </section>
          )}
        </>
      ) : (
        <div className="panel">
          <p>No product with that SKU</p>
          <p>
            <Link to="/overview">Back to Overview</Link>
          </p>
        </div>
      )}
    </section>
  );
}
