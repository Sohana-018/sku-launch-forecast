import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import FilterBar from "../components/FilterBar";
import {
  BUY_EXPORT_FILENAME,
  buildBuyPlanCsv,
  computeBudgetOverage,
  computePlacedOrder,
  describeCostTradeoff,
  sanitizeMinOrder,
  sanitizePackSize,
  sanitizeQty,
  type OverrideRecord,
} from "../lib/buyPlan";
import { costAtQuantity } from "../lib/cost";
import { useDecisions } from "../lib/decisions";
import { useFilters, type ProductSummaryRow } from "../lib/filters";
import {
  formatCost,
  formatSignedCost,
  formatSignedUnits,
  formatUnits,
  roundUnits,
} from "../lib/format";
import { plainLabel } from "../lib/plain";
import { sumBuy, sumExpected } from "../lib/totals";

// Changes 4 and 12 both land in src/routes/BuyPlan.tsx.
interface DraftInputs {
  skuId: string;
  yourQty: number;
  packSize: number;
  minOrder: number;
  budget: number;
  note: string;
}

export default function BuyPlan({
  filteredRows,
}: {
  filteredRows: readonly ProductSummaryRow[];
}) {
  const { cu, co } = useFilters();
  const [decisions, setDecision] = useDecisions();
  const [overrideHistory, setOverrideHistory] = useState<OverrideRecord[]>([]);
  const [saveMessage, setSaveMessage] = useState<string>("");
  const [draft, setDraft] = useState<DraftInputs | null>(null);

  const overridesBySku = useMemo(() => {
    const map = new Map<string, OverrideRecord>();
    for (const item of overrideHistory) {
      map.set(item.sku_id, item);
    }
    return map;
  }, [overrideHistory]);

  const selectedRow = useMemo(() => {
    if (draft) {
      for (const candidate of filteredRows) {
        if (candidate.sku_id === draft.skuId) return candidate;
      }
    }
    for (const candidate of filteredRows) {
      if (decisions[candidate.sku_id]?.decision === "override") {
        return candidate;
      }
    }
    return filteredRows[0];
  }, [filteredRows, draft, decisions]);

  const activeDraft: DraftInputs = useMemo(() => {
    if (draft && selectedRow && draft.skuId === selectedRow.sku_id) {
      return draft;
    }
    const saved = selectedRow ? overridesBySku.get(selectedRow.sku_id) : undefined;
    const storedDecision = selectedRow ? decisions[selectedRow.sku_id] : undefined;
    return {
      skuId: selectedRow?.sku_id ?? "",
      yourQty: saved ? saved.your_qty : selectedRow?.buy_qty ?? 0,
      packSize: saved ? saved.pack_size : sanitizePackSize(selectedRow?.pack_size ?? 1),
      minOrder: saved ? saved.min_order : sanitizeMinOrder(selectedRow?.min_order ?? 0),
      budget: 0,
      note: saved?.note ?? storedDecision?.note ?? "",
    };
  }, [draft, selectedRow, overridesBySku, decisions]);

  function selectSku(row: ProductSummaryRow) {
    const saved = overridesBySku.get(row.sku_id);
    const storedDecision = decisions[row.sku_id];
    setDraft({
      skuId: row.sku_id,
      yourQty: saved ? saved.your_qty : row.buy_qty,
      packSize: saved ? saved.pack_size : sanitizePackSize(row.pack_size),
      minOrder: saved ? saved.min_order : sanitizeMinOrder(row.min_order),
      budget: activeDraft.budget,
      note: saved?.note ?? storedDecision?.note ?? "",
    });
    setSaveMessage("");
  }

  const totalExpected = roundUnits(sumExpected(filteredRows));
  const totalBuy = roundUnits(
    sumBuy(
      filteredRows.map((row) => {
        const saved = overridesBySku.get(row.sku_id);
        return { buy_qty: saved ? saved.ordered : row.buy_qty };
      }),
    ),
  );

  const yourQty = sanitizeQty(activeDraft.yourQty);
  const packSize = sanitizePackSize(activeDraft.packSize);
  const minOrder = sanitizeMinOrder(activeDraft.minOrder);
  const budget = sanitizeMinOrder(activeDraft.budget);
  const orderedQty = computePlacedOrder(yourQty, packSize, minOrder);
  const roundingChanged = orderedQty !== yourQty;

  const recommended = selectedRow ? selectedRow.buy_qty : 0;
  const recommendedOrdered = selectedRow ? computePlacedOrder(recommended, packSize, minOrder) : 0;
  const costAtOrdered = selectedRow
    ? costAtQuantity(orderedQty, selectedRow.p10_total, selectedRow.p50_total, selectedRow.p90_total, cu, co)
    : costAtQuantity(0, 0, 0, 0, cu, co);
  const costAtRecommended = selectedRow
    ? costAtQuantity(
        recommendedOrdered,
        selectedRow.p10_total,
        selectedRow.p50_total,
        selectedRow.p90_total,
        cu,
        co,
      )
    : costAtQuantity(0, 0, 0, 0, cu, co);
  const costDiff = costAtOrdered.expected_cost - costAtRecommended.expected_cost;

  const tradeoffSentence = describeCostTradeoff(
    orderedQty,
    recommendedOrdered,
    costAtOrdered,
    costAtRecommended,
  );
  const budgetOverage = selectedRow
    ? computeBudgetOverage(orderedQty, budget, selectedRow.unit_price)
    : null;

  function handleSaveOverride() {
    if (!selectedRow) return;
    const trimmedNote = activeDraft.note.trim();
    const record: OverrideRecord = {
      sku_id: selectedRow.sku_id,
      recommended,
      your_qty: yourQty,
      difference: yourQty - recommended,
      ordered: orderedQty,
      pack_size: packSize,
      min_order: minOrder,
      cost_at_your_qty: costAtOrdered.expected_cost,
      cost_at_recommended: costAtRecommended.expected_cost,
      note: trimmedNote,
    };
    setOverrideHistory((prev) => [...prev, record]);
    setDecision(selectedRow.sku_id, {
      decision: "override",
      note: trimmedNote,
      at: new Date().toISOString(),
    });
    setSaveMessage(`Override saved for ${selectedRow.sku_id}: ${formatUnits(orderedQty)} units ordered.`);
  }

  function handleDownloadCsv() {
    const csv = buildBuyPlanCsv(filteredRows, overridesBySku, cu, co, decisions);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = BUY_EXPORT_FILENAME;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  const recentOverrides = overrideHistory.slice(-10).reverse();

  return (
    <section className="page-section">
      <header className="hero">
        <span className="hero-kicker">Purchasing workbench</span>
        <h1>Order plan</h1>
        <p>
          Adjust quantities, pack rounding, and unit-price budgets before exporting.
        </p>
      </header>

      <FilterBar />

      <div className="metric-bar">
        <div className="metric-cell">
          <span className="metric-label">Products in plan</span>
          <strong className="metric-value">{formatUnits(filteredRows.length)}</strong>
          <span className="metric-sub">matching current filters</span>
        </div>
        <div className="metric-cell">
          <span className="metric-label">Expected 8-week units</span>
          <strong className="metric-value">{formatUnits(totalExpected)}</strong>
          <span className="metric-sub">summed before rounding</span>
        </div>
        <div className="metric-cell">
          <span className="metric-label">Recommended buy units</span>
          <strong className="metric-value">{formatUnits(totalBuy)}</strong>
          <span className="metric-sub">cost-aware order total</span>
        </div>
      </div>

      {selectedRow && (
        <section className="panel buy-override-panel" aria-labelledby="override-heading">
          <div className="override-header">
            <div>
              <h2 id="override-heading">{selectedRow.sku_name}</h2>
              <p className="detail-meta">
                {selectedRow.sku_id} &middot; {selectedRow.category} &middot; {selectedRow.sub_category}
              </p>
            </div>
            <button
              type="button"
              className="btn-secondary"
              onClick={handleDownloadCsv}
            >
              Download buy plan (CSV)
            </button>
          </div>

          <div className="kpi-grid">
            <div className="kpi-card">
              <span className="kpi-label">Recommended buy for this product</span>
              <strong className="kpi-value">{formatUnits(recommended, { suffix: " units" })}</strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Expected units for this product</span>
              <strong className="kpi-value">
                {formatUnits(selectedRow.p50_total, { suffix: " units" })}
              </strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Extra cover added</span>
              <strong className="kpi-value">{selectedRow.is_low_conf ? "Yes" : "No"}</strong>
            </div>
          </div>

          <div className="override-form-grid">
            <label className="form-field">
              <span className="filter-label">Your purchase quantity</span>
              <input
                type="number"
                aria-label="Your purchase quantity"
                min={0}
                step={1}
                value={yourQty}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  setDraft({
                    ...activeDraft,
                    yourQty: Number.isFinite(val) && val >= 0 ? sanitizeQty(val) : 0,
                  });
                  setSaveMessage("");
                }}
              />
            </label>

            <label className="form-field">
              <span className="filter-label">Supplier pack size</span>
              <input
                type="number"
                aria-label="Supplier pack size"
                min={1}
                step={1}
                value={packSize}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  setDraft({
                    ...activeDraft,
                    packSize: Number.isFinite(val) && val >= 1 ? sanitizePackSize(val) : 1,
                  });
                  setSaveMessage("");
                }}
              />
            </label>

            <label className="form-field">
              <span className="filter-label">Minimum order</span>
              <input
                type="number"
                aria-label="Minimum order"
                min={0}
                step={1}
                value={minOrder}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  setDraft({
                    ...activeDraft,
                    minOrder: Number.isFinite(val) && val >= 0 ? sanitizeMinOrder(val) : 0,
                  });
                  setSaveMessage("");
                }}
              />
            </label>

            <label className="form-field">
              <span className="filter-label">Order budget in rupees (0 = no cap)</span>
              <input
                type="number"
                aria-label="Order budget"
                min={0}
                step={1}
                value={budget}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  setDraft({
                    ...activeDraft,
                    budget: Number.isFinite(val) && val >= 0 ? sanitizeMinOrder(val) : 0,
                  });
                }}
              />
            </label>
          </div>

          <div className="override-placed-summary">
            <span>
              Order placed: <strong>{formatUnits(orderedQty, { suffix: " units" })}</strong>
              {recommendedOrdered !== recommended && (
                <>
                  {" "}
                  &middot; Placed recommendation:{" "}
                  <strong>{formatUnits(recommendedOrdered, { suffix: " units" })}</strong>
                </>
              )}
            </span>
            {roundingChanged && (
              <p className="rounding-note" data-testid="rounding-note">
                Adjusted from {formatUnits(yourQty)} to {formatUnits(orderedQty)} units for supplier pack size (
                {formatUnits(packSize)}) and minimum order ({formatUnits(minOrder)}).
              </p>
            )}
          </div>

          {budgetOverage && (
            <div className="budget-warning" role="alert" data-testid="budget-warning">
              {budgetOverage.message}
            </div>
          )}

          <div className="kpi-grid" data-testid="override-cost-metrics">
            <div className="kpi-card">
              <span className="kpi-label">Cost at this quantity</span>
              <strong className="kpi-value" data-testid="cost-at-qty">
                {formatCost(costAtOrdered.expected_cost)}
              </strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Cost at recommended</span>
              <strong className="kpi-value" data-testid="cost-at-rec">
                {formatCost(costAtRecommended.expected_cost)}
              </strong>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Difference</span>
              <strong className="kpi-value" data-testid="cost-diff">
                {formatSignedCost(costDiff)}
              </strong>
            </div>
          </div>

          <p className="tradeoff-sentence" data-testid="tradeoff-sentence">
            {tradeoffSentence}
          </p>

          <div className="override-save-row">
            <label className="form-field override-note-field">
              <span className="filter-label">Note</span>
              <input
                type="text"
                aria-label="Override note"
                placeholder="Reason for adjustment (optional)"
                value={activeDraft.note}
                onChange={(e) => setDraft({ ...activeDraft, note: e.target.value })}
              />
            </label>

            <button
              type="button"
              className="btn-primary"
              onClick={handleSaveOverride}
            >
              Save quantity override
            </button>
          </div>

          {saveMessage && (
            <p className="save-success" role="status">
              {saveMessage}
            </p>
          )}
        </section>
      )}

      <section className="panel">
        <h2>Recent overrides</h2>
        {recentOverrides.length > 0 ? (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>SKU</th>
                  <th className="num">Recommended</th>
                  <th className="num">Your quantity</th>
                  <th className="num">Difference</th>
                  <th className="num">Ordered</th>
                  <th className="num">Pack size</th>
                  <th className="num">Min order</th>
                  <th className="num">Cost at your quantity</th>
                  <th className="num">Cost at recommended</th>
                  <th>Note</th>
                </tr>
              </thead>
              <tbody>
                {recentOverrides.map((ov, idx) => (
                  <tr key={`${ov.sku_id}-${idx}`}>
                    <td>{ov.sku_id}</td>
                    <td className="num">{formatUnits(ov.recommended)}</td>
                    <td className="num">{formatUnits(ov.your_qty)}</td>
                    <td className="num">{formatSignedUnits(ov.difference)}</td>
                    <td className="num">{formatUnits(ov.ordered)}</td>
                    <td className="num">{formatUnits(ov.pack_size)}</td>
                    <td className="num">{formatUnits(ov.min_order)}</td>
                    <td className="num">{formatCost(ov.cost_at_your_qty)}</td>
                    <td className="num">{formatCost(ov.cost_at_recommended)}</td>
                    <td>{ov.note || "\u2014"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="detail-meta">No overrides saved in this session.</p>
        )}
      </section>

      <div className="panel">
        <h2>Products</h2>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>SKU</th>
                <th>Product</th>
                <th>Category</th>
                <th className="num">{plainLabel("P10")}</th>
                <th className="num">{plainLabel("P50")}</th>
                <th className="num">{plainLabel("P90")}</th>
                <th className="num">{plainLabel("Buy qty")}</th>
                <th className="num">{plainLabel("Ratio")}</th>
                <th>{plainLabel("Flag")}</th>
              </tr>
            </thead>
            <tbody>
              {filteredRows.map((row) => {
                const isSelected = selectedRow?.sku_id === row.sku_id;
                const saved = overridesBySku.get(row.sku_id);
                return (
                  <tr
                    key={row.sku_id}
                    className={isSelected ? "clickable-row is-selected-row" : "clickable-row"}
                    onClick={() => selectSku(row)}
                  >
                    <td>
                      <Link
                        to={`/product/${encodeURIComponent(row.sku_id)}`}
                        onClick={(e) => e.stopPropagation()}
                      >
                        {row.sku_id}
                      </Link>
                    </td>
                    <td>{row.sku_name}</td>
                    <td>{row.category}</td>
                    <td className="num">{formatUnits(row.p10_total)}</td>
                    <td className="num">{formatUnits(row.p50_total)}</td>
                    <td className="num">{formatUnits(row.p90_total)}</td>
                    <td className="num">{formatUnits(saved ? saved.ordered : row.buy_qty)}</td>
                    <td className="num">{formatUnits(row.ratio_used, { decimals: 2 })}</td>
                    <td>
                      <span className={row.is_low_conf ? "badge badge-warn" : "badge badge-ok"}>
                        {row.is_low_conf ? "Needs closer look" : "Ready"}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="panel-caption" data-testid="safety-margin-caption">
          Safety margin is the buffer that covers demand above the forecast.
        </p>
      </div>
    </section>
  );
}
