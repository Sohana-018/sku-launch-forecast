import { useMemo } from "react";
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
import { formatSignedUnits, formatUnits, roundUnits } from "../lib/format";
import { buildBreakdownData } from "../lib/productDetail";
import { sumParts } from "../lib/totals";
import type { ExplanationRow } from "../lib/types";

interface LabelRenderProps {
  x?: number | string;
  y?: number | string;
  width?: number | string;
  height?: number | string;
  value?: string | number | boolean | null;
}

function renderBarEndLabel(props: LabelRenderProps) {
  const x = Number(props.x ?? 0);
  const y = Number(props.y ?? 0);
  const width = Number(props.width ?? 0);
  const height = Number(props.height ?? 0);
  const numVal = Number(props.value ?? 0);
  const label = formatSignedUnits(numVal);

  // In Recharts vertical BarChart, negative bars may report negative width starting from zero-line,
  // or positive width ending at the zero-line. Compute the outer tip cleanly in both cases.
  const leftEdge = Math.min(x, x + width);
  const rightEdge = Math.max(x, x + width);
  const isNeg = numVal < 0;
  const textX = isNeg ? leftEdge - 6 : rightEdge + 6;
  const textAnchor = isNeg ? "end" : "start";

  return (
    <text
      x={textX}
      y={y + height / 2 + 4}
      fill="#111827"
      fontSize={12}
      fontWeight={500}
      textAnchor={textAnchor}
    >
      {label}
    </text>
  );
}

export default function Breakdown({
  explanation,
  expectedTotal,
}: {
  explanation: ExplanationRow;
  expectedTotal?: number;
}) {
  const { parts, biggestSentence, xDomain } = useMemo(
    () => buildBreakdownData(explanation),
    [explanation],
  );
  const height = Math.max(300, 30 * parts.length);
  const targetExpected = expectedTotal ?? explanation.p50_total;
  const partsTotalRaw = sumParts(explanation);
  const partsTotalRounded = roundUnits(partsTotalRaw);
  const expectedRounded = roundUnits(targetExpected);
  const hasRoundingGap = Math.abs(partsTotalRaw - targetExpected) >= 0.5;

  return (
    <div className="breakdown-body" data-testid="breakdown-panel">
      <p className="breakdown-sentence" data-testid="breakdown-sentence">
        {biggestSentence}
      </p>
      <p className="panel-caption" data-testid="breakdown-parts-total">
        Total across all 8 parts: <strong>{formatUnits(partsTotalRounded)} units</strong>
      </p>
      {hasRoundingGap && (
        <p className="panel-caption" data-testid="breakdown-gap-disclosure">
          The parts add up to {formatUnits(partsTotalRounded)} units and the expected total is{" "}
          {formatUnits(expectedRounded)}; the gap is rounding.
        </p>
      )}
      <div className="breakdown-chart-wrap">
        <ResponsiveContainer width="100%" height={height}>
          <BarChart
            layout="vertical"
            data={parts}
            margin={{ top: 10, right: 64, bottom: 10, left: 16 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" horizontal={false} />
            <XAxis
              type="number"
              domain={xDomain}
              tickFormatter={(v: number) => formatUnits(v)}
              tick={{ fontSize: 12, fill: "#4b5563" }}
            />
            <YAxis
              type="category"
              dataKey="label"
              width={255}
              tick={{ fontSize: 12, fill: "#111827" }}
            />
            <Tooltip
              formatter={(value: unknown) => [formatSignedUnits(Number(value)), "Units"]}
            />
            <ReferenceLine x={0} stroke="#6b7280" strokeWidth={1.5} />
            <Bar dataKey="units" isAnimationActive={false} radius={[3, 3, 3, 3]}>
              {parts.map((entry) => (
                <Cell key={entry.key} fill={entry.units >= 0 ? "#10b981" : "#ef4444"} />
              ))}
              <LabelList dataKey="units" content={renderBarEndLabel} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
