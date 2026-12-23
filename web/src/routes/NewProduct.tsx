import { useEffect, useMemo, useState, type FormEvent } from "react";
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
import { useArtifacts } from "../lib/ArtifactsContext";
import { formatUnits, roundUnits } from "../lib/format";
import { plainLabel } from "../lib/plain";
import type { ProductRow } from "../lib/types";
import { parseLocalIsoDate, snapToLaunchMonday, validateLaunchDate } from "../lib/validate";

const API_BASE = String(import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "");

interface ApiOptionsResponse {
  options: Record<
    string,
    Record<
      string,
      {
        colours: string[];
        materials: string[];
        price: { min: number; typical_low: number; typical_high: number; max: number };
      }
    >
  >;
  launch_window: { first: string | null; last: string | null };
}

interface PredictOneWeek {
  week: number;
  week_start: string;
  p10: number;
  p50: number;
  p90: number;
  holidays: string[];
  holiday_units: number;
}

interface PredictOneResult {
  sku_id: string;
  sku_name: string;
  product: Record<string, unknown>;
  weeks: PredictOneWeek[];
  total: { p10: number; p50: number; p90: number };
  buy: { buy_qty?: number; ratio_used?: number } | number;
  neighbours: { sku_id: string; sku_name: string; distance: number; units_8wk: number }[];
  confidence: { score: number; level: string; reasons: string[]; rank?: number };
  warnings: string[];
}

interface SelectionState {
  category: string;
  subCategory: string;
  colour: string;
  material: string;
  priceBand: string;
  launchMonth: string;
  campaign: string;
}

const EMPTY_SELECTION: SelectionState = {
  category: "",
  subCategory: "",
  colour: "",
  material: "",
  priceBand: "",
  launchMonth: "",
  campaign: "",
};

const MONTH_NAMES = [
  "January",
  "February",
  "March",
  "April",
  "May",
  "June",
  "July",
  "August",
  "September",
  "October",
  "November",
  "December",
];

function formatLabel(raw: string): string {
  return raw
    .split("_")
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

function getLaunchMonthKey(launchDate: string): string {
  return launchDate.length >= 7 ? launchDate.slice(0, 7) : "";
}

function formatLaunchMonth(key: string): string {
  const [year, monthStr] = key.split("-");
  const monthIdx = Number(monthStr) - 1;
  if (!year || !Number.isInteger(monthIdx) || monthIdx < 0 || monthIdx > 11) {
    return key;
  }
  return `${MONTH_NAMES[monthIdx]} ${year}`;
}

function uniqueSorted(values: string[]): string[] {
  return Array.from(new Set(values.filter(Boolean))).sort((a, b) => a.localeCompare(b));
}

function extractBuyQty(buy: PredictOneResult["buy"]): number {
  if (typeof buy === "number") return buy;
  return Number(buy?.buy_qty ?? 0);
}

export default function NewProduct() {
  const { data } = useArtifacts();
  const [mode, setMode] = useState<"create" | "browse">("create");

  // Live API state
  const [apiStatus, setApiStatus] = useState<"checking" | "online" | "offline">("checking");
  const [apiOptions, setApiOptions] = useState<ApiOptionsResponse["options"]>({});
  const [launchWindow, setLaunchWindow] = useState<{ first: string | null; last: string | null }>({
    first: null,
    last: null,
  });

  // Free-entry form state
  const [skuName, setSkuName] = useState("");
  const [category, setCategory] = useState("");
  const [subCategory, setSubCategory] = useState("");
  const [colour, setColour] = useState("");
  const [material, setMaterial] = useState("");
  const [priceInr, setPriceInr] = useState("999");
  const [brandTier, setBrandTier] = useState("national_brand");
  const [launchDate, setLaunchDate] = useState("2026-07-06");
  const [snappedToMonday, setSnappedToMonday] = useState<string | null>(null);
  const [dateError, setDateError] = useState<string | null>(null);
  const [campaignFlag, setCampaignFlag] = useState("0");
  const [submitting, setSubmitting] = useState(false);
  const [wakingModel, setWakingModel] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [liveResult, setLiveResult] = useState<PredictOneResult | null>(null);
  const [offlinePayload, setOfflinePayload] = useState<Record<string, unknown> | null>(null);
  const [copiedJson, setCopiedJson] = useState(false);
  const [createdHistory, setCreatedHistory] = useState<PredictOneResult[]>([]);

  // Existing 150-SKU lookup state
  const [sel, setSel] = useState<SelectionState>(EMPTY_SELECTION);

  useEffect(() => {
    let active = true;
    async function probe() {
      try {
        const res = await fetch(`${API_BASE}/api/options`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const json = (await res.json()) as ApiOptionsResponse;
        if (!active) return;
        setApiOptions(json.options ?? {});
        setLaunchWindow(json.launch_window ?? { first: null, last: null });
        setApiStatus("online");
        const cats = Object.keys(json.options ?? {}).sort();
        if (cats.length > 0) {
          setCategory((prev) => prev || cats[0]);
          const firstSubs = Object.keys(json.options[cats[0]] ?? {}).sort();
          if (firstSubs.length > 0) {
            setSubCategory((prev) => prev || firstSubs[0]);
          }
        }
        if (json.launch_window?.first) {
          setLaunchDate((prev) => prev || json.launch_window.first || "2026-07-06");
        }
      } catch {
        if (active) setApiStatus("offline");
      }
    }
    void probe();
    return () => {
      active = false;
    };
  }, []);

  const products = useMemo(() => data?.products ?? [], [data]);
  const summaryBySku = useMemo(() => {
    const map = new Map<
      string,
      { p10_total: number; p50_total: number; p90_total: number; buy_qty: number; unsure_score: number }
    >();
    for (const row of data?.summary ?? []) {
      map.set(row.sku_id, row);
    }
    return map;
  }, [data]);

  // Options for Create mode (prefers live API options, falls back to products.csv values).
  const createCategories = useMemo(() => {
    const keys = Object.keys(apiOptions);
    return keys.length > 0 ? keys.sort() : uniqueSorted(products.map((p) => p.category));
  }, [apiOptions, products]);

  const createSubCategories = useMemo(() => {
    if (category && apiOptions[category]) {
      return Object.keys(apiOptions[category]).sort();
    }
    const pool = category ? products.filter((p) => p.category === category) : products;
    return uniqueSorted(pool.map((p) => p.sub_category));
  }, [apiOptions, category, products]);

  const selectedMeta = category && subCategory ? apiOptions[category]?.[subCategory] : undefined;
  const colourSuggestions = useMemo(
    () => selectedMeta?.colours ?? uniqueSorted(products.map((p) => p.colour)),
    [selectedMeta, products],
  );
  const materialSuggestions = useMemo(
    () => selectedMeta?.materials ?? uniqueSorted(products.map((p) => p.material)),
    [selectedMeta, products],
  );

  // Cascading lookup options (Browse mode).
  const categoryOptions = useMemo(() => uniqueSorted(products.map((p) => p.category)), [products]);
  const afterCategory = useMemo(
    () => (sel.category ? products.filter((p) => p.category === sel.category) : products),
    [products, sel.category],
  );
  const subCategoryOptions = useMemo(
    () => uniqueSorted(afterCategory.map((p) => p.sub_category)),
    [afterCategory],
  );
  const afterSubCategory = useMemo(
    () =>
      sel.subCategory
        ? afterCategory.filter((p) => p.sub_category === sel.subCategory)
        : afterCategory,
    [afterCategory, sel.subCategory],
  );
  const colourOptions = useMemo(
    () => uniqueSorted(afterSubCategory.map((p) => p.colour)),
    [afterSubCategory],
  );
  const afterColour = useMemo(
    () =>
      sel.colour ? afterSubCategory.filter((p) => p.colour === sel.colour) : afterSubCategory,
    [afterSubCategory, sel.colour],
  );
  const materialOptions = useMemo(
    () => uniqueSorted(afterColour.map((p) => p.material)),
    [afterColour],
  );
  const afterMaterial = useMemo(
    () => (sel.material ? afterColour.filter((p) => p.material === sel.material) : afterColour),
    [afterColour, sel.material],
  );
  const priceBandOptions = useMemo(
    () => uniqueSorted(afterMaterial.map((p) => p.price_band)),
    [afterMaterial],
  );
  const afterPriceBand = useMemo(
    () =>
      sel.priceBand
        ? afterMaterial.filter((p) => p.price_band === sel.priceBand)
        : afterMaterial,
    [afterMaterial, sel.priceBand],
  );
  const launchMonthOptions = useMemo(
    () => uniqueSorted(afterPriceBand.map((p) => getLaunchMonthKey(p.launch_date))),
    [afterPriceBand],
  );
  const afterLaunchMonth = useMemo(
    () =>
      sel.launchMonth
        ? afterPriceBand.filter((p) => getLaunchMonthKey(p.launch_date) === sel.launchMonth)
        : afterPriceBand,
    [afterPriceBand, sel.launchMonth],
  );
  const campaignOptions = useMemo(
    () => uniqueSorted(afterLaunchMonth.map((r: ProductRow) => (r.marketing_spend_flag === 1 ? "1" : "0"))),
    [afterLaunchMonth],
  );
  const matches = useMemo(
    () =>
      sel.campaign
        ? afterLaunchMonth.filter((p) => (p.marketing_spend_flag === 1 ? "1" : "0") === sel.campaign)
        : afterLaunchMonth,
    [afterLaunchMonth, sel.campaign],
  );

  const exactMatch = matches.length === 1 ? matches[0] : null;
  const exactSummary = exactMatch ? summaryBySku.get(exactMatch.sku_id) : undefined;
  const hasAnySelection = Object.values(sel).some(Boolean);

  const effectiveWindow = useMemo(() => {
    const dates = uniqueSorted(products.map((p) => p.launch_date));
    return {
      first: launchWindow.first ?? dates[0] ?? "2026-07-06",
      last: launchWindow.last ?? dates[dates.length - 1] ?? "2026-09-28",
    };
  }, [launchWindow, products]);

  function handleLaunchDateChange(rawValue: string) {
    setDateError(null);
    setCopiedJson(false);
    if (!rawValue) {
      setLaunchDate("");
      setSnappedToMonday(null);
      return;
    }
    const { snapped, moved } = snapToLaunchMonday(
      rawValue,
      effectiveWindow.first,
      effectiveWindow.last,
    );
    setLaunchDate(snapped);
    setSnappedToMonday(moved ? snapped : null);
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setSubmitError(null);
    setCopiedJson(false);

    const validationError = validateLaunchDate(
      launchDate,
      effectiveWindow.first,
      effectiveWindow.last,
    );
    setDateError(validationError);
    if (validationError) {
      return;
    }

    const parsedDate = parseLocalIsoDate(launchDate);
    const resolvedCategory = category || createCategories[0] || "";
    const resolvedSubCategory = subCategory || createSubCategories[0] || "";
    const payload: Record<string, unknown> = {
      sku_name: skuName.trim(),
      category: resolvedCategory,
      sub_category: resolvedSubCategory,
      colour: colour.trim() || "Black",
      material: material.trim() || "Cotton",
      price_inr: Number(priceInr),
      brand_tier: brandTier,
      launch_date: launchDate,
      launch_month: parsedDate ? parsedDate.getMonth() + 1 : undefined,
      marketing_spend_flag: Number(campaignFlag),
    };

    if (apiStatus !== "online") {
      setLiveResult(null);
      setOfflinePayload(payload);
      return;
    }

    setOfflinePayload(null);
    setSubmitting(true);
    setWakingModel(false);
    setElapsedSeconds(0);
    const startedAt = Date.now();
    const wakeTimer = window.setTimeout(() => {
      setWakingModel(true);
    }, 3000);
    const elapsedTimer = window.setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - startedAt) / 1000));
    }, 1000);
    try {
      const res = await fetch(`${API_BASE}/api/predict-one`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const json = (await res.json()) as PredictOneResult & { error?: string };
      if (!res.ok) {
        throw new Error(json.error ?? `Request failed (HTTP ${res.status})`);
      }
      setLiveResult(json);
      setCreatedHistory((prev) => [json, ...prev]);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : String(err));
    } finally {
      window.clearTimeout(wakeTimer);
      window.clearInterval(elapsedTimer);
      setWakingModel(false);
      setElapsedSeconds(0);
      setSubmitting(false);
    }
  }

  async function handleCopyOfflineJson() {
    if (!offlinePayload) return;
    const text = JSON.stringify(offlinePayload, null, 2);
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(text);
        setCopiedJson(true);
      }
    } catch {
      setCopiedJson(false);
    }
  }

  const liveChartData = (liveResult?.weeks ?? []).map((w) => ({
    week: `W${w.week}`,
    p50: roundUnits(w.p50),
    band: [roundUnits(w.p10), roundUnits(w.p90)] as [number, number],
  }));

  return (
    <section className="page-section">
      <header className="hero">
        <span className="hero-kicker">Single-SKU forecasting</span>
        <h1>Add new product</h1>
        <p>
          {mode === "create"
            ? "Enter attributes for a brand-new product to generate a unique SKU ID and live 8-week forecast."
            : `These are the ${formatUnits(products.length)} incoming products with precomputed forecasts, so the form selects among them rather than inventing a product.`}
        </p>
      </header>

      <div className="panel-header">
        <div className="segmented-toggle" role="group" aria-label="New product mode">
          <button
            type="button"
            className={mode === "create" ? "seg-btn is-active" : "seg-btn"}
            onClick={() => setMode("create")}
          >
            Create new product
          </button>
          <button
            type="button"
            className={mode === "browse" ? "seg-btn is-active" : "seg-btn"}
            onClick={() => setMode("browse")}
          >
            Browse existing ({formatUnits(products.length)})
          </button>
        </div>

        <span
          className={
            apiStatus === "online"
              ? "badge badge-ok"
              : apiStatus === "offline"
                ? "badge badge-warn"
                : "panel-caption"
          }
        >
          {apiStatus === "online"
            ? "Live model API connected"
            : apiStatus === "offline"
              ? "Live API offline"
              : "Checking API..."}
        </span>
      </div>

      {mode === "create" && (
        <>
          {apiStatus === "offline" && (
            <section className="panel empty-state" role="status">
              <p>
                To run live forecasts for a brand-new product, start the local Python API in a
                terminal: <code>.venv\Scripts\python.exe FULL_CODE\api.py</code>
              </p>
              <button
                type="button"
                className="btn-secondary btn-sm"
                onClick={() => setMode("browse")}
              >
                Browse the {formatUnits(products.length)} precomputed SKUs instead
              </button>
            </section>
          )}

          {submitting && wakingModel && (
            <section className="wake-card" role="status" aria-live="polite">
              <div className="wake-card-top">
                <div className="wake-card-title-row">
                  <span className="wake-spinner" aria-hidden="true" />
                  <strong className="wake-card-title">
                    The server is waking up, this can take up to a minute
                  </strong>
                </div>
                <span className="wake-elapsed-chip">{elapsedSeconds}s elapsed</span>
              </div>
              <p className="wake-card-sub">
                Live forecasting runs on a cloud container that cold-starts when idle. This form
                activates automatically as soon as it responds.
              </p>
              <div className="wake-progress-track" aria-hidden="true">
                <div className="wake-progress-fill" />
              </div>
            </section>
          )}

          <form className="panel" onSubmit={handleSubmit} noValidate>
            <div className="panel-header">
              <div>
                <h2>Product details</h2>
                <p className="panel-caption">
                  A unique SKU ID (SKU-XXXXXXXX) is generated automatically on submit.
                </p>
              </div>
              <button
                type="submit"
                className="btn-primary"
                disabled={submitting}
              >
                {submitting ? "Forecasting..." : "Generate forecast"}
              </button>
            </div>

            <div className="selector-grid">
              <label className="filter-field">
                <span className="filter-label">Product name</span>
                <input
                  type="text"
                  placeholder="e.g. Cotton Block Print Kurta - Maroon"
                  value={skuName}
                  onChange={(e) => setSkuName(e.target.value)}
                />
              </label>

              <label className="filter-field">
                <span className="filter-label">Category</span>
                <select
                  value={category}
                  onChange={(e) => {
                    const nextCat = e.target.value;
                    setCategory(nextCat);
                    const nextSubs = apiOptions[nextCat] ? Object.keys(apiOptions[nextCat]).sort() : [];
                    setSubCategory(nextSubs[0] ?? "");
                  }}
                >
                  {createCategories.map((c) => (
                    <option key={c} value={c}>
                      {formatLabel(c)}
                    </option>
                  ))}
                </select>
              </label>

              <label className="filter-field">
                <span className="filter-label">Sub-category</span>
                <select value={subCategory} onChange={(e) => setSubCategory(e.target.value)}>
                  {createSubCategories.map((s) => (
                    <option key={s} value={s}>
                      {formatLabel(s)}
                    </option>
                  ))}
                </select>
              </label>

              <label className="filter-field">
                <span className="filter-label">Colour</span>
                <input
                  type="text"
                  list="new-product-colours"
                  placeholder="e.g. Maroon"
                  value={colour}
                  onChange={(e) => setColour(e.target.value)}
                />
                <datalist id="new-product-colours">
                  {colourSuggestions.map((c) => (
                    <option key={c} value={c} />
                  ))}
                </datalist>
              </label>

              <label className="filter-field">
                <span className="filter-label">Material</span>
                <input
                  type="text"
                  list="new-product-materials"
                  placeholder="e.g. Cotton"
                  value={material}
                  onChange={(e) => setMaterial(e.target.value)}
                />
                <datalist id="new-product-materials">
                  {materialSuggestions.map((m) => (
                    <option key={m} value={m} />
                  ))}
                </datalist>
              </label>

              <label className="filter-field">
                <span className="filter-label">Price (₹)</span>
                <input
                  type="number"
                  min={1}
                  step={1}
                  required
                  value={priceInr}
                  onChange={(e) => setPriceInr(e.target.value)}
                />
                {selectedMeta?.price && selectedMeta.price.max > 0 && (
                  <span className="panel-caption">
                    Typical ₹{formatUnits(selectedMeta.price.typical_low)}–₹
                    {formatUnits(selectedMeta.price.typical_high)}
                  </span>
                )}
              </label>

              <label className="filter-field">
                <span className="filter-label">Brand tier</span>
                <select value={brandTier} onChange={(e) => setBrandTier(e.target.value)}>
                  <option value="private_label">Private label</option>
                  <option value="national_brand">National brand</option>
                  <option value="premium_brand">Premium brand</option>
                </select>
              </label>

              <label className="filter-field">
                <span className="filter-label">Launch date</span>
                <input
                  type="date"
                  aria-label="Launch date"
                  required
                  min={effectiveWindow.first}
                  max={effectiveWindow.last}
                  value={launchDate}
                  onChange={(e) => handleLaunchDateChange(e.target.value)}
                />
                <span className="panel-caption" data-testid="launch-window-caption">
                  Launch weeks run from {effectiveWindow.first} to {effectiveWindow.last}.
                </span>
                {snappedToMonday && (
                  <span className="panel-caption" data-testid="snap-caption">
                    Using Monday {snappedToMonday} for that week.
                  </span>
                )}
                {dateError && (
                  <span className="field-error" role="alert" data-testid="date-error">
                    {dateError}
                  </span>
                )}
              </label>

              <label className="filter-field">
                <span className="filter-label">Launch campaign</span>
                <select value={campaignFlag} onChange={(e) => setCampaignFlag(e.target.value)}>
                  <option value="0">No (organic launch)</option>
                  <option value="1">Yes (launch campaign)</option>
                </select>
              </label>
            </div>

            {submitError && (
              <p className="budget-warning" role="alert" style={{ marginTop: 12 }}>
                {submitError}
              </p>
            )}
          </form>

          {offlinePayload && (
            <section className="panel" aria-labelledby="offline-payload-heading" data-testid="offline-json-panel">
              <div className="panel-header">
                <div>
                  <h2 id="offline-payload-heading">Product attributes JSON</h2>
                  <p className="panel-caption">
                    Run this through the pipeline, or paste it into app.py, to get the forecast.
                  </p>
                </div>
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  onClick={handleCopyOfflineJson}
                >
                  {copiedJson ? "Copied" : "Copy JSON"}
                </button>
              </div>
              <pre className="json-preview" data-testid="offline-json-pre">
                {JSON.stringify(offlinePayload, null, 2)}
              </pre>
            </section>
          )}

          {liveResult && (
            <section className="panel" aria-labelledby="live-result-heading">
              <div className="panel-header">
                <div>
                  <h2 id="live-result-heading">{liveResult.sku_name}</h2>
                  <p className="panel-caption">
                    Generated ID: <strong>{liveResult.sku_id}</strong> · Confidence:{" "}
                    {liveResult.confidence.level} ({formatUnits(liveResult.confidence.score, { decimals: 1 })})
                  </p>
                </div>
              </div>

              <div className="metric-bar" style={{ marginBottom: 14 }}>
                <div className="metric-cell">
                  <span className="metric-label">{plainLabel("P10")}</span>
                  <strong className="metric-value">{formatUnits(liveResult.total.p10)}</strong>
                  <span className="metric-sub">8-week units</span>
                </div>
                <div className="metric-cell">
                  <span className="metric-label">{plainLabel("P50")}</span>
                  <strong className="metric-value">{formatUnits(liveResult.total.p50)}</strong>
                  <span className="metric-sub">middle estimate</span>
                </div>
                <div className="metric-cell">
                  <span className="metric-label">{plainLabel("P90")}</span>
                  <strong className="metric-value">{formatUnits(liveResult.total.p90)}</strong>
                  <span className="metric-sub">8-week units</span>
                </div>
                <div className="metric-cell">
                  <span className="metric-label">{plainLabel("Recommended buy")}</span>
                  <strong className="metric-value">{formatUnits(extractBuyQty(liveResult.buy))}</strong>
                  <span className="metric-sub">cost-aware order</span>
                </div>
              </div>

              {liveResult.warnings.length > 0 && (
                <div className="budget-warning" style={{ marginBottom: 12 }}>
                  {liveResult.warnings.join(" · ")}
                </div>
              )}

              <div className="chart-panel-body" style={{ height: 220 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={liveChartData} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="2 2" vertical={false} stroke="var(--grid-line)" />
                    <XAxis dataKey="week" tick={{ fontSize: 12, fill: "var(--text-subtle)" }} />
                    <YAxis
                      tickFormatter={(v: number) => formatUnits(v)}
                      tick={{ fontSize: 11, fill: "var(--text-subtle)" }}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--card-elevated)",
                        border: "1px solid var(--border-strong)",
                        borderRadius: 6,
                        fontSize: 12,
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="band"
                      stroke="none"
                      fill="var(--series-band)"
                      isAnimationActive
                      animationDuration={450}
                    />
                    <Area
                      type="monotone"
                      dataKey="p50"
                      stroke="var(--accent)"
                      strokeWidth={2}
                      fill="none"
                      dot={{ r: 3, fill: "var(--accent)", strokeWidth: 0 }}
                      isAnimationActive
                      animationDuration={500}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </section>
          )}

          {createdHistory.length > 0 && (
            <section className="panel" aria-labelledby="created-history-heading">
              <div className="panel-header">
                <h2 id="created-history-heading">
                  Created this session ({createdHistory.length})
                </h2>
              </div>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">SKU ID</th>
                      <th scope="col">Product name</th>
                      <th scope="col" className="num">Expected</th>
                      <th scope="col" className="num">Buy</th>
                      <th scope="col">Confidence</th>
                    </tr>
                  </thead>
                  <tbody>
                    {createdHistory.map((item) => (
                      <tr key={item.sku_id}>
                        <td><strong>{item.sku_id}</strong></td>
                        <td>{item.sku_name}</td>
                        <td className="num">{formatUnits(item.total.p50)}</td>
                        <td className="num">{formatUnits(extractBuyQty(item.buy))}</td>
                        <td>{item.confidence.level}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      )}

      {mode === "browse" && (
        <>
          <section className="panel" aria-labelledby="new-product-form-heading">
            <div className="panel-header">
              <div>
                <h2 id="new-product-form-heading">Filter by product attributes</h2>
                <p className="panel-caption">
                  {formatUnits(matches.length)}{" "}
                  {matches.length === 1 ? "matching product" : "matching products"} remaining
                </p>
              </div>
              {hasAnySelection && (
                <button
                  type="button"
                  className="btn-secondary btn-sm"
                  onClick={() => setSel(EMPTY_SELECTION)}
                >
                  Reset
                </button>
              )}
            </div>

            <div className="selector-grid">
              <label className="filter-field">
                <span className="filter-label">Category</span>
                <select
                  value={sel.category}
                  onChange={(e) => setSel((p) => ({ ...p, category: e.target.value }))}
                >
                  <option value="">Any category</option>
                  {categoryOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {formatLabel(opt)}
                    </option>
                  ))}
                </select>
              </label>

              <label className="filter-field">
                <span className="filter-label">Sub-category</span>
                <select
                  value={sel.subCategory}
                  onChange={(e) => setSel((p) => ({ ...p, subCategory: e.target.value }))}
                >
                  <option value="">Any sub-category</option>
                  {subCategoryOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {formatLabel(opt)}
                    </option>
                  ))}
                </select>
              </label>

              <label className="filter-field">
                <span className="filter-label">Colour</span>
                <select
                  value={sel.colour}
                  onChange={(e) => setSel((p) => ({ ...p, colour: e.target.value }))}
                >
                  <option value="">Any colour</option>
                  {colourOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </label>

              <label className="filter-field">
                <span className="filter-label">Material</span>
                <select
                  value={sel.material}
                  onChange={(e) => setSel((p) => ({ ...p, material: e.target.value }))}
                >
                  <option value="">Any material</option>
                  {materialOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </label>

              <label className="filter-field">
                <span className="filter-label">Price band</span>
                <select
                  value={sel.priceBand}
                  onChange={(e) => setSel((p) => ({ ...p, priceBand: e.target.value }))}
                >
                  <option value="">Any price band</option>
                  {priceBandOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {formatLabel(opt)}
                    </option>
                  ))}
                </select>
              </label>

              <label className="filter-field">
                <span className="filter-label">Launch month</span>
                <select
                  value={sel.launchMonth}
                  onChange={(e) => setSel((p) => ({ ...p, launchMonth: e.target.value }))}
                >
                  <option value="">Any launch month</option>
                  {launchMonthOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {formatLaunchMonth(opt)}
                    </option>
                  ))}
                </select>
              </label>

              <label className="filter-field">
                <span className="filter-label">Launch campaign</span>
                <select
                  value={sel.campaign}
                  onChange={(e) => setSel((p) => ({ ...p, campaign: e.target.value }))}
                >
                  <option value="">Either</option>
                  {campaignOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt === "1" ? "Yes (launch campaign)" : "No (organic launch)"}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </section>

          {matches.length === 0 && (
            <section className="panel empty-state" role="status">
              <h2>No matching product</h2>
              <p>No incoming SKU matches that combination of attributes.</p>
              <button
                type="button"
                className="btn-primary"
                onClick={() => setSel(EMPTY_SELECTION)}
              >
                Reset
              </button>
            </section>
          )}

          {exactMatch && exactSummary && (
            <section className="panel" aria-labelledby="exact-match-heading">
              <div className="panel-header">
                <div>
                  <h2 id="exact-match-heading">{exactMatch.sku_name}</h2>
                  <p className="panel-caption">
                    {exactMatch.sku_id} · Launch date: {exactMatch.launch_date}
                  </p>
                </div>
                <Link
                  to={`/product/${encodeURIComponent(exactMatch.sku_id)}`}
                  className="btn-primary"
                >
                  Open product page →
                </Link>
              </div>

              <div className="metric-bar">
                <div className="metric-cell">
                  <span className="metric-label">{plainLabel("P10")}</span>
                  <strong className="metric-value">{formatUnits(exactSummary.p10_total)}</strong>
                  <span className="metric-sub">8-week units</span>
                </div>
                <div className="metric-cell">
                  <span className="metric-label">{plainLabel("P50")}</span>
                  <strong className="metric-value">{formatUnits(exactSummary.p50_total)}</strong>
                  <span className="metric-sub">middle estimate</span>
                </div>
                <div className="metric-cell">
                  <span className="metric-label">{plainLabel("P90")}</span>
                  <strong className="metric-value">{formatUnits(exactSummary.p90_total)}</strong>
                  <span className="metric-sub">8-week units</span>
                </div>
                <div className="metric-cell">
                  <span className="metric-label">Order quantity</span>
                  <strong className="metric-value">{formatUnits(exactSummary.buy_qty)}</strong>
                  <span className="metric-sub">
                    {plainLabel("Unsure score")}{" "}
                    {formatUnits(exactSummary.unsure_score, { decimals: 1 })}
                  </span>
                </div>
              </div>
            </section>
          )}
        </>
      )}
    </section>
  );
}
