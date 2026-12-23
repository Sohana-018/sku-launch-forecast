import { useEffect, useMemo, useRef, useState } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatUnits, roundUnits } from "../lib/format";
import { plainLabel } from "../lib/plain";
import {
  buildHolidayLegendLine,
  buildWeeklyChartData,
  shouldNumberHolidayRuns,
  type HolidayRun,
} from "../lib/productDetail";
import { sumWeekly } from "../lib/totals";
import type { HolidayWeekRow, WeeklyRow } from "../lib/types";

function HolidayRunLabel({
  viewBox,
  run,
  displayText,
}: {
  viewBox?: { x?: number; y?: number; width?: number; height?: number };
  run: HolidayRun;
  displayText: string;
}) {
  const x = viewBox?.x ?? 0;
  const y = viewBox?.y ?? 0;
  const width = viewBox?.width ?? 0;
  const rightAligned = run.startWeek >= 6 && width > 0;
  const textX = rightAligned ? x + width - 4 : x + 4;
  // Offset odd runs onto a second row cleanly inside the 15% headroom above max(p90).
  const textY = y + (run.row === 1 ? 26 : 10);
  return (
    <text
      x={textX}
      y={textY}
      fill="var(--series-secondary)"
      fontSize={11}
      fontWeight={600}
      textAnchor={rightAligned ? "end" : "start"}
    >
      {displayText}
    </text>
  );
}

export default function WeeklyChart({
  skuId,
  launchDate,
  weeklyRows,
  holidayWeeks,
}: {
  skuId: string;
  launchDate: string;
  weeklyRows: readonly WeeklyRow[];
  holidayWeeks: readonly HolidayWeekRow[];
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [plotWidthPx, setPlotWidthPx] = useState<number>(800);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const update = () => {
      const w = el.getBoundingClientRect().width;
      if (w > 0) {
        // Subtract YAxis width (60) + horizontal margins (24) to approximate SVG plot area width.
        setPlotWidthPx(Math.max(120, w - 84));
      }
    };
    update();
    const obs = new ResizeObserver(update);
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  const { points, runs, yMax } = useMemo(
    () => buildWeeklyChartData(weeklyRows, skuId, launchDate, holidayWeeks),
    [weeklyRows, skuId, launchDate, holidayWeeks],
  );

  const numbered = useMemo(
    () => shouldNumberHolidayRuns(runs, plotWidthPx),
    [runs, plotWidthPx],
  );

  const legendLine = useMemo(
    () => buildHolidayLegendLine(points, runs, numbered),
    [points, runs, numbered],
  );

  const weeklyExpectedTotal = useMemo(() => roundUnits(sumWeekly(points)), [points]);

  if (points.length === 0) {
    return (
      <div className="panel">
        <p className="detail-meta">No weekly forecast rows for {skuId}.</p>
      </div>
    );
  }

  return (
    <section className="panel weekly-chart-panel" aria-label="Weekly forecast chart">
      <div className="panel-header">
        <h2>8-week forecast</h2>
        <span className="panel-caption" data-testid="weekly-expected-total">
          8-week expected total: <strong>{formatUnits(weeklyExpectedTotal)} units</strong>
        </span>
      </div>
      <div className="chart-container" data-testid="weekly-chart" ref={containerRef}>
        <ResponsiveContainer width="100%" height={330}>
          <ComposedChart
            data={points}
            margin={{ top: 18, right: 16, bottom: 8, left: 8 }}
          >
            <CartesianGrid strokeDasharray="2 2" stroke="var(--grid-line)" vertical={false} />
            <XAxis
              dataKey="week_number"
              type="number"
              domain={[0.5, 8.5]}
              ticks={[1, 2, 3, 4, 5, 6, 7, 8]}
              tickFormatter={(w: number) => `Week ${w}`}
              tick={{ fontSize: 12, fill: "var(--text-subtle)" }}
              axisLine={{ stroke: "var(--border)" }}
              tickLine={false}
            />
            <YAxis
              domain={[0, yMax]}
              tickFormatter={(v: number) => formatUnits(v)}
              tick={{ fontSize: 12, fill: "var(--text-subtle)" }}
              axisLine={false}
              tickLine={false}
              width={60}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "var(--card-elevated)",
                border: "1px solid var(--border-strong)",
                borderRadius: 6,
                fontSize: 12,
                color: "var(--text)",
              }}
              formatter={(value: unknown, name: unknown) => {
                if (Array.isArray(value) && value.length === 2) {
                  return [
                    `${formatUnits(Number(value[0]))} – ${formatUnits(Number(value[1]))}`,
                    plainLabel("P10 \u2013 P90"),
                  ];
                }
                if (name === "p50") {
                  return [formatUnits(Number(value)), plainLabel("Expected (P50)")];
                }
                return [String(value), String(name)];
              }}
              labelFormatter={(w: unknown) => {
                const pt = points.find((p) => p.week_number === Number(w));
                if (!pt) return `Week ${w}`;
                const tags: string[] = [];
                if (pt.isHoliday) tags.push(pt.holidayLabel);
                for (const p of pt.periodLabels) {
                  if (!tags.includes(p)) tags.push(p);
                }
                const datePart = pt.week_start ? ` (${pt.week_start})` : "";
                const tagPart = tags.length > 0 ? ` · ${tags.join(", ")}` : "";
                return `${pt.weekLabel}${datePart}${tagPart}`;
              }}
            />

            {runs.map((run) => (
              <ReferenceArea
                key={`${run.startWeek}-${run.endWeek}`}
                x1={run.x1}
                x2={run.x2}
                y1={0}
                y2={yMax}
                fill="var(--series-secondary)"
                fillOpacity={0.14}
                ifOverflow="extendDomain"
                label={
                  <HolidayRunLabel
                    run={run}
                    displayText={numbered ? `(${run.index + 1})` : run.label}
                  />
                }
              />
            ))}

            {runs.map((run) => (
              <ReferenceLine
                key={`line-${run.startWeek}`}
                x={run.startWeek}
                stroke="var(--series-secondary)"
                strokeOpacity={0.45}
                strokeDasharray="2 2"
              />
            ))}

            <Area
              type="monotone"
              dataKey="bandRange"
              stroke="none"
              fill="var(--series-band)"
              fillOpacity={0.6}
              isAnimationActive
              animationDuration={450}
            />
            <Line
              type="monotone"
              dataKey="p50"
              stroke="var(--accent)"
              strokeWidth={2.5}
              dot={{ r: 3.5, fill: "var(--accent)", strokeWidth: 0 }}
              activeDot={{ r: 5 }}
              isAnimationActive
              animationDuration={500}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <p className="chart-legend-line" data-testid="holiday-legend">
        {legendLine}
      </p>
      <p className="panel-caption" data-testid="weekly-rounding-caption">
        Weekly figures are rounded for display; the 8-week total is summed before rounding.
      </p>
    </section>
  );
}
