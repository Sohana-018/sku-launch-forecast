import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useArtifacts } from "../lib/ArtifactsContext";
import { formatUnits } from "../lib/format";
import type { HolidayFlagRow, HolidaySubcategoryRow } from "../lib/types";

function formatSubCategory(raw: string): string {
  return raw
    .split("_")
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

function formatLiftPercent(ratio: number): string {
  const pct = (ratio - 1) * 100;
  const rounded = Math.round(pct * 10) / 10;
  const sign = rounded > 0 ? "+" : rounded < 0 ? "−" : "";
  return `${sign}${Math.abs(rounded).toFixed(1)}%`;
}

function buildBuyerSentence(flag: HolidayFlagRow, subRows: readonly HolidaySubcategoryRow[]): string {
  const pct = Math.round((flag.lift - 1) * 100);
  const direction = pct >= 0 ? "above" : "below";
  const absPct = Math.abs(pct);
  const base =
    absPct === 0
      ? `${flag.label} weeks sell roughly in line with normal weeks`
      : `${flag.label} weeks sell about ${absPct}% ${direction} normal`;

  if (subRows.length === 0) return `${base}.`;
  const sorted = [...subRows].sort((a, b) => b.lift - a.lift);
  const strongest = sorted[0];
  const weakest = sorted[sorted.length - 1];
  const strongestClause = `${base}, strongest in ${formatSubCategory(strongest.sub_category).toLowerCase()}`;
  if (weakest.lift < 1) {
    const dropPct = Math.round((1 - weakest.lift) * 100);
    return `${strongestClause}, though ${formatSubCategory(weakest.sub_category).toLowerCase()} sell about ${dropPct}% less.`;
  }
  return `${strongestClause}.`;
}

export default function Holidays() {
  const { data } = useArtifacts();
  const holidayLift = data?.holidayLift ?? null;
  const [selectedFlag, setSelectedFlag] = useState<string>("");

  const flags = useMemo(() => holidayLift?.flags ?? [], [holidayLift]);

  const activeFlag = useMemo(() => {
    if (flags.length === 0) return null;
    return flags.find((f) => f.flag === selectedFlag) ?? flags[0];
  }, [flags, selectedFlag]);

  const activeSubRows = useMemo(() => {
    if (!holidayLift || !activeFlag) return [];
    const rows = holidayLift.by_subcategory[activeFlag.flag] ?? [];
    return [...rows]
      .sort((a, b) => b.lift - a.lift)
      .map((row) => ({
        ...row,
        name: formatSubCategory(row.sub_category),
        deltaPct: Math.round((row.lift - 1) * 1000) / 10,
      }));
  }, [holidayLift, activeFlag]);

  if (!holidayLift || flags.length === 0) {
    return (
      <section className="page-section">
        <header className="page-header">
          <h1>Holiday impact</h1>
        </header>
        <section className="panel empty-state" role="status">
          <p>Holiday lift data is not available in this build yet.</p>
        </section>
      </section>
    );
  }

  const chartHeight = Math.max(260, activeSubRows.length * 32 + 44);

  return (
    <section className="page-section">
      <header className="hero">
        <span className="hero-kicker">Historical seasonality</span>
        <h1>Holiday impact</h1>
        <p>
          Average demand lift in flagged calendar weeks compared with unflagged weeks for the same
          sub-category.
        </p>
      </header>

      <section className="panel" aria-labelledby="holiday-flags-heading">
        <div className="panel-header">
          <div>
            <h2 id="holiday-flags-heading">Lift by holiday window</h2>
            <p className="panel-caption">Select a row to inspect sub-category effects below</p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th scope="col">Holiday window</th>
                <th scope="col" className="num">Avg lift</th>
                <th scope="col" className="num">Range (min–max)</th>
                <th scope="col" className="num">Flagged weeks</th>
                <th scope="col" className="num">Sub-categories</th>
              </tr>
            </thead>
            <tbody>
              {flags.map((flag) => {
                const subRows = holidayLift.by_subcategory[flag.flag] ?? [];
                const isSelected = activeFlag?.flag === flag.flag;
                const sentence = buildBuyerSentence(flag, subRows);
                return (
                  <tr
                    key={flag.flag}
                    tabIndex={0}
                    className={
                      isSelected ? "clickable-row is-selected-row" : "clickable-row"
                    }
                    onClick={() => setSelectedFlag(flag.flag)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        setSelectedFlag(flag.flag);
                      }
                    }}
                  >
                    <td>
                      <div className="product-name-main">{flag.label}</div>
                      <div className="product-sku-sub">{sentence}</div>
                    </td>
                    <td
                      className={`num ${
                        flag.lift >= 1 ? "delta-pos" : "delta-neg"
                      }`}
                    >
                      {formatLiftPercent(flag.lift)}
                    </td>
                    <td className="num">
                      {formatLiftPercent(flag.min_lift)} to {formatLiftPercent(flag.max_lift)}
                    </td>
                    <td className="num">{formatUnits(flag.n_flagged_weeks)}</td>
                    <td className="num">{formatUnits(flag.n_subcategories)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {activeFlag && (
        <section className="panel" aria-labelledby="holiday-subcat-heading">
          <div className="panel-header">
            <div>
              <h2 id="holiday-subcat-heading">
                {activeFlag.label} lift by sub-category
              </h2>
              <p className="panel-caption">
                {buildBuyerSentence(
                  activeFlag,
                  holidayLift.by_subcategory[activeFlag.flag] ?? [],
                )}
              </p>
            </div>
            <div className="segmented-toggle" role="group" aria-label="Select holiday window">
              {flags.map((flag) => (
                <button
                  key={flag.flag}
                  type="button"
                  className={
                    activeFlag.flag === flag.flag ? "seg-btn is-active" : "seg-btn"
                  }
                  onClick={() => setSelectedFlag(flag.flag)}
                >
                  {flag.label}
                </button>
              ))}
            </div>
          </div>

          <div className="chart-panel-body" style={{ height: chartHeight }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={activeSubRows}
                layout="vertical"
                margin={{ top: 8, right: 64, left: 12, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="2 2" horizontal={false} stroke="var(--grid-line)" />
                <XAxis
                  type="number"
                  tickFormatter={(v: number) => `${v > 0 ? "+" : ""}${v}%`}
                  tick={{ fontSize: 11, fill: "var(--text-subtle)" }}
                  axisLine={{ stroke: "var(--border)" }}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={150}
                  tick={{ fontSize: 12, fill: "var(--text)" }}
                  axisLine={false}
                  tickLine={false}
                />
                <ReferenceLine x={0} stroke="var(--border-strong)" />
                <Tooltip
                  cursor={{ fill: "var(--surface-hover)" }}
                  contentStyle={{
                    backgroundColor: "var(--card-elevated)",
                    border: "1px solid var(--border-strong)",
                    borderRadius: 6,
                    fontSize: 12,
                    color: "var(--text)",
                  }}
                  formatter={(value) => {
                    const num = Number(value ?? 0);
                    return [`${num > 0 ? "+" : ""}${num.toFixed(1)}%`, "Lift vs normal"];
                  }}
                />
                <Bar
                  dataKey="deltaPct"
                  radius={[0, 3, 3, 0]}
                  barSize={18}
                  isAnimationActive
                  animationDuration={450}
                >
                  {activeSubRows.map((entry) => (
                    <Cell
                      key={entry.sub_category}
                      fill={entry.deltaPct >= 0 ? "var(--accent)" : "var(--bar-muted)"}
                    />
                  ))}
                  <LabelList
                    dataKey="deltaPct"
                    position="right"
                    formatter={(v) => {
                      const num = Number(v ?? 0);
                      return `${num > 0 ? "+" : ""}${num.toFixed(1)}%`;
                    }}
                    style={{ fontSize: 11, fontWeight: 600, fill: "var(--text)" }}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}
    </section>
  );
}
