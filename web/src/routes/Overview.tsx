import { useMemo } from "react";
import { useNavigate } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import FilterBar from "../components/FilterBar";
import HeroBand from "../components/HeroBand";
import ProductTable from "../components/ProductTable";
import ReviewQueue from "../components/ReviewQueue";
import { useArtifacts } from "../lib/ArtifactsContext";
import { useDecisions } from "../lib/decisions";
import { useFilters, type ProductSummaryRow } from "../lib/filters";
import { formatPercent, formatUnits, roundUnits } from "../lib/format";
import { leftoverRisk } from "../lib/leftover";
import { buildReviewQueueRows } from "../lib/reviewQueue";

function formatCategoryLabel(raw: string): string {
  return raw
    .split("_")
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

interface CategoryComparison {
  rawCategory: string;
  category: string;
  expected: number;
  buy: number;
  bufferUnits: number;
  count: number;
}

export default function Overview({
  filteredRows,
}: {
  filteredRows: readonly ProductSummaryRow[];
}) {
  const navigate = useNavigate();
  const { totalCount, category: activeCategory, setCategory, co } = useFilters();
  const { data } = useArtifacts();
  const [decisions] = useDecisions();

  const reviewRows = useMemo(
    () => (data ? buildReviewQueueRows(data.leastConfident, data.products, data.summary) : []),
    [data],
  );

  const reviewedQueueCount = useMemo(() => {
    let count = 0;
    for (const row of reviewRows) {
      if (Object.prototype.hasOwnProperty.call(decisions, row.sku_id)) {
        count += 1;
      }
    }
    return count;
  }, [reviewRows, decisions]);

  const summaryStats = useMemo(() => {
    let expectedTotal = 0;
    let buyTotal = 0;
    let lowConfCount = 0;
    let topRow: ProductSummaryRow | undefined;
    for (const row of filteredRows) {
      expectedTotal += row.p50_total;
      buyTotal += row.buy_qty;
      if (row.is_low_conf) lowConfCount += 1;
      if (!topRow || row.p50_total > topRow.p50_total) {
        topRow = row;
      }
    }
    const expectedRounded = roundUnits(expectedTotal);
    const buyRounded = roundUnits(buyTotal);
    const buyLift =
      expectedRounded > 0 ? (buyRounded - expectedRounded) / expectedRounded : 0;
    const lowConfShare =
      filteredRows.length > 0 ? lowConfCount / filteredRows.length : 0;
    return {
      expectedTotal: expectedRounded,
      buyTotal: buyRounded,
      buyLift,
      lowConfCount,
      lowConfShare,
      topRow,
    };
  }, [filteredRows]);

  const previewWeekly = useMemo(() => {
    if (!data || !summaryStats.topRow) return [];
    const targetSku = summaryStats.topRow.sku_id;
    return data.weekly.filter((w) => w.sku_id === targetSku);
  }, [data, summaryStats.topRow]);

  const categoryComparison = useMemo<CategoryComparison[]>(() => {
    const map = new Map<string, { expected: number; buy: number; count: number }>();
    for (const row of filteredRows) {
      const existing = map.get(row.category);
      if (existing) {
        existing.expected += row.p50_total;
        existing.buy += row.buy_qty;
        existing.count += 1;
      } else {
        map.set(row.category, { expected: row.p50_total, buy: row.buy_qty, count: 1 });
      }
    }
    return Array.from(map.entries())
      .map(([rawCategory, vals]) => {
        const expected = roundUnits(vals.expected);
        const buy = roundUnits(vals.buy);
        return {
          rawCategory,
          category: formatCategoryLabel(rawCategory),
          expected,
          buy,
          bufferUnits: buy - expected,
          count: vals.count,
        };
      })
      .sort((a, b) => b.buy - a.buy);
  }, [filteredRows]);

  const largestLaunches = useMemo(
    () =>
      filteredRows
        .slice()
        .sort((a, b) => b.buy_qty - a.buy_qty)
        .slice(0, 6),
    [filteredRows],
  );

  const pendingReview = Math.max(0, reviewRows.length - reviewedQueueCount);
  const highLeftoverCount = useMemo(() => {
    let count = 0;
    for (const row of filteredRows) {
      if (leftoverRisk(row, co).level === "high") {
        count += 1;
      }
    }
    return count;
  }, [filteredRows, co]);
  const chartHeight = Math.max(220, categoryComparison.length * 48 + 44);

  function scrollToId(id: string) {
    document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  return (
    <section className="page-section">
      <HeroBand
        previewRow={summaryStats.topRow}
        previewWeekly={previewWeekly}
        totalProducts={filteredRows.length}
        onScrollToReview={() => scrollToId("review-queue")}
        onScrollToCatalogue={() => scrollToId("catalogue")}
      />

      <div className="metric-bar" aria-label="Portfolio summary">
        <div className="metric-cell">
          <span className="metric-label">Expected demand</span>
          <strong className="metric-value">{formatUnits(summaryStats.expectedTotal)}</strong>
          <span className="metric-sub">8-week total units</span>
        </div>
        <div className="metric-cell">
          <span className="metric-label">Recommended buy</span>
          <strong className="metric-value">{formatUnits(summaryStats.buyTotal)}</strong>
          <span className="metric-sub">
            {summaryStats.buyLift >= 0 ? "+" : ""}
            {formatPercent(summaryStats.buyLift, 1)} vs expected
          </span>
        </div>
        <div className="metric-cell">
          <span className="metric-label">Low confidence</span>
          <strong className="metric-value">{formatUnits(summaryStats.lowConfCount)}</strong>
          <span className="metric-sub">
            {formatPercent(summaryStats.lowConfShare, 1)} of selection
          </span>
        </div>
        <div className="metric-cell">
          <span className="metric-label">Pending review</span>
          <strong className="metric-value">
            {formatUnits(pendingReview)} of {formatUnits(reviewRows.length)}
          </strong>
          <span className="metric-sub">widest forecast ranges</span>
        </div>
      </div>

      <p className="panel-caption" data-testid="overview-leftover-line">
        {formatUnits(highLeftoverCount)} of {formatUnits(filteredRows.length)} orders would leave
        more than a fifth of their units unsold if demand lands at the low end.
      </p>

      <FilterBar />

      {categoryComparison.length > 0 && (
        <div className="overview-grid overview-grid-balanced">
          <section className="panel" aria-labelledby="demand-buy-heading">
            <div className="panel-header">
              <div>
                <h2 id="demand-buy-heading">Expected demand vs recommended buy</h2>
                <p className="panel-caption">
                  Where safety stock sits across categories · click a bar to filter
                </p>
              </div>
              {activeCategory && (
                <button
                  type="button"
                  className="filter-clear-btn"
                  onClick={() => setCategory("")}
                >
                  Clear {formatCategoryLabel(activeCategory)}
                </button>
              )}
            </div>
            <div className="chart-panel-body" style={{ height: chartHeight }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={categoryComparison}
                  layout="vertical"
                  margin={{ top: 6, right: 20, left: 10, bottom: 0 }}
                  onClick={(state) => {
                    const clickedLabel = state?.activeLabel;
                    if (!clickedLabel) return;
                    const match = categoryComparison.find((c) => c.category === clickedLabel);
                    if (!match) return;
                    setCategory(activeCategory === match.rawCategory ? "" : match.rawCategory);
                  }}
                >
                  <CartesianGrid strokeDasharray="2 2" horizontal={false} stroke="var(--grid-line)" />
                  <XAxis
                    type="number"
                    tickFormatter={(v: number) => formatUnits(v)}
                    tick={{ fontSize: 11, fill: "var(--text-subtle)" }}
                    axisLine={{ stroke: "var(--border)" }}
                    tickLine={false}
                  />
                  <YAxis
                    type="category"
                    dataKey="category"
                    width={118}
                    tick={{ fontSize: 12, fill: "var(--text)" }}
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
                    formatter={(value, name) => [
                      formatUnits(Number(value ?? 0)),
                      name === "expected" ? "Expected demand" : "Recommended buy",
                    ]}
                  />
                  <Legend
                    wrapperStyle={{ fontSize: 12, color: "var(--text-muted)" }}
                    formatter={(value) =>
                      value === "expected" ? "Expected demand" : "Recommended buy"
                    }
                  />
                  <Bar
                    dataKey="expected"
                    fill="var(--bar-muted)"
                    radius={[0, 3, 3, 0]}
                    barSize={12}
                    cursor="pointer"
                    isAnimationActive
                    animationDuration={450}
                  />
                  <Bar
                    dataKey="buy"
                    fill="var(--accent)"
                    radius={[0, 3, 3, 0]}
                    barSize={12}
                    cursor="pointer"
                    isAnimationActive
                    animationDuration={520}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="panel" aria-labelledby="largest-launches-heading">
            <div className="panel-header">
              <div>
                <h2 id="largest-launches-heading">Largest orders in selection</h2>
                <p className="panel-caption">Top 6 SKUs ranked by recommended buy units</p>
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table compact-rank-table">
                <thead>
                  <tr>
                    <th scope="col">Product</th>
                    <th scope="col" className="num">Expected</th>
                    <th scope="col" className="num">Buy</th>
                    <th scope="col" className="num">Buffer</th>
                  </tr>
                </thead>
                <tbody>
                  {largestLaunches.map((row) => {
                    const lift =
                      row.p50_total > 0 ? (row.buy_qty - row.p50_total) / row.p50_total : 0;
                    return (
                      <tr
                        key={row.sku_id}
                        className="clickable-row"
                        tabIndex={0}
                        onClick={() => navigate(`/product/${encodeURIComponent(row.sku_id)}`)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            navigate(`/product/${encodeURIComponent(row.sku_id)}`);
                          }
                        }}
                      >
                        <td className="rank-name-cell">
                          <div className="rank-name">{row.sku_name}</div>
                          <div className="rank-meta">
                            {formatCategoryLabel(row.category)} · {row.sku_id}
                          </div>
                        </td>
                        <td className="num">{formatUnits(row.p50_total)}</td>
                        <td className="num">
                          <strong>{formatUnits(row.buy_qty)}</strong>
                        </td>
                        <td className="num">
                          <span className={row.is_low_conf ? "badge badge-warn" : "rank-lift"}>
                            +{formatPercent(lift, 0)}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      <div id="review-queue" className="scroll-anchor">
        <ReviewQueue rows={reviewRows} />
      </div>
      <div id="catalogue" className="scroll-anchor">
        <ProductTable filteredRows={filteredRows} totalCount={totalCount} />
      </div>
    </section>
  );
}
