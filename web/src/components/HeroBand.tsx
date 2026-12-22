import { Link } from "react-router-dom";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ProductSummaryRow } from "../lib/filters";
import { formatUnits, roundUnits } from "../lib/format";
import type { WeeklyRow } from "../lib/types";

interface HeroBandProps {
  previewRow?: ProductSummaryRow;
  previewWeekly: WeeklyRow[];
  totalProducts: number;
  onScrollToReview: () => void;
  onScrollToCatalogue: () => void;
}

export default function HeroBand({
  previewRow,
  previewWeekly,
  totalProducts,
  onScrollToReview,
  onScrollToCatalogue,
}: HeroBandProps) {
  const chartData = previewWeekly
    .slice()
    .sort((a, b) => a.week_number - b.week_number)
    .map((w) => ({
      week: `W${w.week_number}`,
      p10: roundUnits(w.p10),
      p50: roundUnits(w.p50),
      p90: roundUnits(w.p90),
      band: [roundUnits(w.p10), roundUnits(w.p90)] as [number, number],
    }));

  return (
    <header className="hero-editorial">
      <div className="hero-editorial-copy">
        <span className="hero-kicker">R4 Launch Planning · {formatUnits(totalProducts)} SKUs</span>
        <h1>
          Plan stock before <em>day one</em> sales arrive.
        </h1>
        <p>
          Eight-week demand bands and cost-aware order targets for products with no prior sales
          history. Built from look-alike launches and conformal calibration.
        </p>
        <div className="hero-actions">
          <button type="button" className="btn-primary" onClick={onScrollToCatalogue}>
            Explore catalogue →
          </button>
          <button type="button" className="btn-secondary" onClick={onScrollToReview}>
            Review priority queue
          </button>
        </div>
      </div>

      {previewRow && chartData.length > 0 && (
        <div className="hero-preview-card" data-testid="hero-preview-card">
          <div className="hero-preview-kicker">
            <span>Eight-week demand preview</span>
            <span className="hero-preview-sku">{previewRow.sku_id}</span>
          </div>
          <p className="hero-preview-name">{previewRow.sku_name}</p>
          <div className="hero-preview-metric">
            <strong>{formatUnits(previewRow.p50_total)}</strong>
            <span>units · expected total</span>
          </div>
          <div className="hero-preview-chart">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData} margin={{ top: 6, right: 8, left: -16, bottom: 0 }}>
                <CartesianGrid strokeDasharray="2 2" vertical={false} stroke="var(--grid-line)" />
                <XAxis
                  dataKey="week"
                  tick={{ fontSize: 11, fill: "var(--text-subtle)" }}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  tickFormatter={(v: number) => formatUnits(v)}
                  tick={{ fontSize: 10, fill: "var(--text-subtle)" }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "var(--card-elevated)",
                    border: "1px solid var(--border-strong)",
                    borderRadius: 6,
                    fontSize: 12,
                    color: "var(--text)",
                  }}
                  formatter={(value, name) => {
                    if (Array.isArray(value)) {
                      return [
                        `${formatUnits(Number(value[0]))}–${formatUnits(Number(value[1]))}`,
                        "Likely range",
                      ];
                    }
                    return [
                      formatUnits(Number(value ?? 0)),
                      name === "p50" ? "Expected" : String(name),
                    ];
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="band"
                  stroke="none"
                  fill="var(--series-band)"
                  isAnimationActive
                  animationDuration={500}
                />
                <Area
                  type="monotone"
                  dataKey="p50"
                  stroke="var(--accent)"
                  strokeWidth={2}
                  fill="none"
                  dot={{ r: 3, fill: "var(--accent)", strokeWidth: 0 }}
                  activeDot={{ r: 5 }}
                  isAnimationActive
                  animationDuration={550}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
          <div className="hero-preview-footer">
            <span>
              Range: {formatUnits(previewRow.p10_total)}–{formatUnits(previewRow.p90_total)} units
            </span>
            <Link
              to={`/product/${encodeURIComponent(previewRow.sku_id)}`}
              className="hero-preview-link"
            >
              Inspect SKU →
            </Link>
          </div>
        </div>
      )}
    </header>
  );
}
