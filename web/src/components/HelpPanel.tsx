import { useEffect, useMemo, useRef, useState } from "react";
import { useLocation } from "react-router-dom";
import { useArtifacts } from "../lib/ArtifactsContext";
import { useFilters } from "../lib/filters";
import { helpContextForPath, helpLines, type HelpContext, type HelpProductRow } from "../lib/help";

const CONTEXT_TITLES: Readonly<Record<HelpContext, string>> = {
  overview: "Overview & order plan",
  product: "Product details",
  new: "New product forecast",
};

export default function HelpPanel() {
  const location = useLocation();
  const { allRows } = useFilters();
  const { data } = useArtifacts();
  const [openPath, setOpenPath] = useState<string | null>(null);
  const open = openPath === location.pathname;

  const buttonRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const wasOpenRef = useRef(false);

  const context = helpContextForPath(location.pathname);

  const activeRow = useMemo<HelpProductRow | undefined>(() => {
    if (context !== "product") return undefined;
    const rawSku = location.pathname.slice("/product/".length);
    const skuId = decodeURIComponent(rawSku);
    const match = allRows.find((r) => r.sku_id === skuId);
    if (!match) return undefined;
    const lcMatch = data?.leastConfident.find((r) => r.sku_id === skuId);
    return {
      sku_name: match.sku_name,
      p10_total: match.p10_total,
      p50_total: match.p50_total,
      p90_total: match.p90_total,
      buy_qty: match.buy_qty,
      unsure_score: match.unsure_score,
      is_low_conf: match.is_low_conf,
      reason: lcMatch?.reason_1,
    };
  }, [context, location.pathname, allRows, data]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      if (!dialog.open) {
        if (typeof dialog.showModal === "function") {
          dialog.showModal();
        } else {
          dialog.setAttribute("open", "");
        }
      }
      closeButtonRef.current?.focus();
    } else {
      if (dialog.open && typeof dialog.close === "function") {
        dialog.close();
      } else {
        dialog.removeAttribute("open");
      }
      if (wasOpenRef.current) {
        buttonRef.current?.focus();
      }
    }

    wasOpenRef.current = open;
  }, [open]);

  if (!context) {
    return null;
  }

  const lines = helpLines(context, activeRow);

  return (
    <div className="help-panel-bar">
      <button
        ref={buttonRef}
        type="button"
        className="btn-secondary btn-sm help-trigger-btn"
        aria-expanded={open}
        aria-controls="page-help-dialog"
        data-testid="help-trigger"
        onClick={() => setOpenPath(location.pathname)}
      >
        How to read this page
      </button>

      <dialog
        ref={dialogRef}
        id="page-help-dialog"
        className="help-dialog"
        aria-labelledby="page-help-title"
        data-testid="help-dialog"
        onCancel={(e) => {
          e.preventDefault();
          setOpenPath(null);
        }}
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            e.preventDefault();
            setOpenPath(null);
          }
        }}
        onClick={(e) => {
          if (e.target === dialogRef.current) {
            setOpenPath(null);
          }
        }}
      >
        <div className="help-dialog-inner">
          <div className="help-dialog-header">
            <div>
              <h2 id="page-help-title">How to read this page</h2>
              <p className="panel-caption">{CONTEXT_TITLES[context]}</p>
            </div>
            <button
              ref={closeButtonRef}
              type="button"
              className="btn-secondary btn-sm"
              data-testid="help-close"
              onClick={() => setOpenPath(null)}
            >
              Close
            </button>
          </div>
          <ul className="help-lines-list" data-testid="help-lines">
            {lines.map((line, index) => (
              <li key={index}>{line}</li>
            ))}
          </ul>
        </div>
      </dialog>
    </div>
  );
}
