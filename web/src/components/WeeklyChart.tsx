import { useMemo } from "react";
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
import { formatUnits } from "../lib/format";
import { buildWeeklyChartData, type HolidayRun } from "../lib/productDetail";
import type { HolidayWeekRow, WeeklyRow } from "../lib/types";

function HolidayRunLabel({
  viewBox,
  run,
}: {
  viewBox?: { x?: number; y?: number; width?: number; height?: number };
  run: HolidayRun;
}) {
  const x = viewBox?.x ?? 0;
  const y = viewBox?.y ?? 0;
  const width = viewBox?.width ?? 0;
  const rightAligned = run.startWeek >= 6 && width > 0;
  const textX = rightAligned ? x + width - 4 : x + 4;
  return (
    <text
      x={textX}
      y={y + 13}
      fill="#f59e0b"
      fontSize={11}
      fontWeight={600}
      textAnchor={rightAligned ? "end" : "start"}
    >
      {run.label}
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
  const { points, runs, yMax, legendLine } = useMemo(
    () => buildWeeklyChartData(weeklyRows, skuId, launchDate, holidayWeeks),
    [weeklyRows, skuId, launchDate, holidayWeeks],
  );

  if (points.length === 0) {
    return (
      <div className="panel">
        <p className="detail-meta">No weekly forecast rows for {skuId}.</p>
      </div>
    );
  }

  return (
    <section className="panel weekly-chart-panel" aria-label="Weekly forecast chart">
      <h2>8-week forecast</h2>
      <div className="chart-container" data-testid="weekly-chart">
        <ResponsiveContainer width="100%" height={330}>
          <ComposedChart
            data={points}
            margin={{ top: 18, right: 16, bottom: 8, left: 8 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" vertical={false} />
            <XAxis
              dataKey="week_number"
              type="number"
              domain={[0.5, 8.5]}
              ticks={[1, 2, 3, 4, 5, 6, 7, 8]}
              tickFormatter={(w: number) => `Week ${w}`}
              tick={{ fontSize: 12, fill: "#4b5563" }}
            />
            <YAxis
              domain={[0, yMax]}
              tickFormatter={(v: number) => formatUnits(v)}
              tick={{ fontSize: 12, fill: "#4b5563" }}
              width={60}
            />
            <Tooltip
              formatter={(value: unknown, name: unknown) => {
                if (Array.isArray(value) && value.length === 2) {
                  return [`${formatUnits(Number(value[0]))} – ${formatUnits(Number(value[1]))}`, "P10–P90"];
                }
                if (name === "p50") {
                  return [formatUnits(Number(value)), "Expected (P50)"];
                }
                return [String(value), String(name)];
              }}
              labelFormatter={(w: unknown) => {
                const pt = points.find((p) => p.week_number === Number(w));
                if (!pt) return `Week ${w}`;
                return pt.week_start ? `${pt.weekLabel} (${pt.week_start})` : pt.weekLabel;
              }}
            />

            {runs.map((run) => (
              <ReferenceArea
                key={`${run.startWeek}-${run.endWeek}`}
                x1={run.x1}
                x2={run.x2}
                y1={0}
                y2={yMax}
                fill="#f59e0b"
                fillOpacity={0.18}
                ifOverflow="extendDomain"
                label={<HolidayRunLabel run={run} />}
              />
            ))}

            {runs.map((run) => (
              <ReferenceLine
                key={`line-${run.startWeek}`}
                x={run.startWeek}
                stroke="#f59e0b"
                strokeOpacity={0.35}
                strokeDasharray="2 2"
              />
            ))}

            <Area
              type="monotone"
              dataKey="bandRange"
              stroke="none"
              fill="#1d4ed8"
              fillOpacity={0.18}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="p50"
              stroke="#1d4ed8"
              strokeWidth={2.5}
              dot={{ r: 3.5, fill: "#1d4ed8" }}
              activeDot={{ r: 5 }}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <p className="chart-legend-line" data-testid="holiday-legend">
        {legendLine}
      </p>
    </section>
  );
}
