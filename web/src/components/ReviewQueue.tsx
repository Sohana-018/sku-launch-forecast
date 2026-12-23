import { useMemo, useState } from "react";
import { nextUnreviewedSku, useDecisions, type DecisionKind } from "../lib/decisions";
import { formatSignedUnits, formatUnits, roundUnits } from "../lib/format";
import { plainLabel } from "../lib/plain";
import type { ReviewQueueRow } from "../lib/reviewQueue";

export default function ReviewQueue({ rows }: { rows: readonly ReviewQueueRow[] }) {
  const [decisions, setDecision] = useDecisions();
  const [selectedSku, setSelectedSku] = useState<string>(() => rows[0]?.sku_id ?? "");
  const [note, setNote] = useState<string>("");

  const orderedSkus = useMemo(() => rows.map((r) => r.sku_id), [rows]);

  if (rows.length === 0) {
    return null;
  }

  let currentRow = rows[0];
  for (const row of rows) {
    if (row.sku_id === selectedSku) {
      currentRow = row;
      break;
    }
  }

  let reviewedCount = 0;
  for (const row of rows) {
    if (Object.prototype.hasOwnProperty.call(decisions, row.sku_id)) {
      reviewedCount += 1;
    }
  }

  const allReviewed = reviewedCount === rows.length;
  const currentDecision = decisions[currentRow.sku_id];
  const expectedRounded = roundUnits(currentRow.p50_total);
  const gapToExpected = currentRow.buy_qty - expectedRounded;

  function handleSelectSku(skuId: string) {
    setSelectedSku(skuId);
    setNote("");
  }

  function handleDecision(kind: DecisionKind) {
    const entry = {
      decision: kind,
      note: note.trim(),
      at: new Date().toISOString(),
    };
    const nextDecisions = {
      ...decisions,
      [currentRow.sku_id]: entry,
    };
    setDecision(currentRow.sku_id, entry);
    setNote("");
    const nextSku = nextUnreviewedSku(orderedSkus, currentRow.sku_id, nextDecisions);
    setSelectedSku(nextSku);
  }

  return (
    <section className="panel review-queue" aria-label="Review queue" data-testid="review-queue">
      <div className="review-layout">
        <aside className="review-rail" aria-label="Products to review">
          <div className="review-rail-header" data-testid="review-count">
            {formatUnits(reviewedCount)} of {formatUnits(rows.length)} reviewed
          </div>
          <ul className="review-rail-list">
            {rows.map((row) => {
              const isSelected = row.sku_id === currentRow.sku_id;
              const decided = Object.prototype.hasOwnProperty.call(decisions, row.sku_id);
              return (
                <li key={row.sku_id}>
                  <button
                    type="button"
                    className={isSelected ? "review-rail-item is-selected" : "review-rail-item"}
                    aria-current={isSelected ? "true" : undefined}
                    onClick={() => handleSelectSku(row.sku_id)}
                  >
                    <span className="review-rail-name">{row.sku_name}</span>
                    <span className="review-rail-meta">
                      <span className="review-rail-score">
                        {formatUnits(row.unsure_score, { decimals: 1 })}
                      </span>
                      {decided && (
                        <span className="review-tick" aria-label="Reviewed">
                          ✓
                        </span>
                      )}
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        </aside>

        <div className="review-card">
          <div className="review-card-header">
            <div>
              <h2>{currentRow.sku_name}</h2>
              <p className="detail-meta">{currentRow.sku_id}</p>
            </div>
            {currentDecision && (
              <span className="badge badge-ok" data-testid="review-saved-badge">
                {currentDecision.decision}
                {currentDecision.note ? `: ${currentDecision.note}` : ""}
              </span>
            )}
          </div>

          <div className="review-metrics-cols">
            <div className="review-metric-box">
              <span className="kpi-label">{plainLabel("Expected (P50)")}</span>
              <strong className="review-metric-value">{formatUnits(currentRow.p50_total)}</strong>
              <span className="review-metric-sub">
                {formatUnits(currentRow.p10_total)} to {formatUnits(currentRow.p90_total)} range
              </span>
            </div>
            <div className="review-metric-box">
              <span className="kpi-label">{plainLabel("Recommended buy")}</span>
              <strong className="review-metric-value">{formatUnits(currentRow.buy_qty)}</strong>
              <span className="review-metric-sub">
                {formatSignedUnits(gapToExpected)} vs expected
              </span>
            </div>
          </div>

          <div className="review-reasons">
            <p>{currentRow.reason_1}</p>
            <p>{currentRow.reason_2}</p>
          </div>

          <div className="review-decision-row">
            <input
              type="text"
              aria-label="Review note"
              placeholder="Optional note"
              value={note}
              onChange={(e) => setNote(e.target.value)}
            />
            <div className="review-actions">
              <button type="button" className="btn-primary" onClick={() => handleDecision("accept")}>
                Accept
              </button>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => handleDecision("override")}
              >
                Override
              </button>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => handleDecision("review")}
              >
                Needs review
              </button>
            </div>
          </div>

          {allReviewed && (
            <p className="review-complete-msg" role="status" data-testid="review-complete">
              All 10 reviewed. Decisions are in the Buy plan.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}
