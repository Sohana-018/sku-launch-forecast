import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useArtifacts } from "../lib/ArtifactsContext";
import { formatUnits } from "../lib/format";
import type { ProductRow } from "../lib/types";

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

function campaignValue(row: ProductRow): string {
  return row.marketing_spend_flag === 1 ? "1" : "0";
}

function formatCampaign(val: string): string {
  return val === "1" ? "Yes (launch campaign)" : "No (organic launch)";
}

function uniqueSorted(values: string[]): string[] {
  return Array.from(new Set(values.filter(Boolean))).sort((a, b) => a.localeCompare(b));
}

export default function NewProduct() {
  const { data } = useArtifacts();
  const [sel, setSel] = useState<SelectionState>(EMPTY_SELECTION);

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

  // Narrow option lists sequentially from top to bottom on every render.
  const categoryOptions = useMemo(
    () => uniqueSorted(products.map((p) => p.category)),
    [products],
  );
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
    () => uniqueSorted(afterLaunchMonth.map(campaignValue)),
    [afterLaunchMonth],
  );
  const matches = useMemo(
    () =>
      sel.campaign
        ? afterLaunchMonth.filter((p) => campaignValue(p) === sel.campaign)
        : afterLaunchMonth,
    [afterLaunchMonth, sel.campaign],
  );

  const hasAnySelection = Object.values(sel).some(Boolean);
  const exactMatch = matches.length === 1 ? matches[0] : null;
  const exactSummary = exactMatch ? summaryBySku.get(exactMatch.sku_id) : undefined;

  function updateField<K extends keyof SelectionState>(key: K, value: SelectionState[K]) {
    setSel((prev) => ({ ...prev, [key]: value }));
  }

  return (
    <section className="page-section">
      <header className="hero">
        <span className="hero-kicker">Catalogue lookup</span>
        <h1>New launch</h1>
        <p>
          These are the {formatUnits(products.length)} incoming products with precomputed
          forecasts, so the form selects among them rather than inventing a product.
        </p>
      </header>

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
              onChange={(e) => updateField("category", e.target.value)}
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
              onChange={(e) => updateField("subCategory", e.target.value)}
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
              onChange={(e) => updateField("colour", e.target.value)}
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
              onChange={(e) => updateField("material", e.target.value)}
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
              onChange={(e) => updateField("priceBand", e.target.value)}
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
              onChange={(e) => updateField("launchMonth", e.target.value)}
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
              onChange={(e) => updateField("campaign", e.target.value)}
            >
              <option value="">Either</option>
              {campaignOptions.map((opt) => (
                <option key={opt} value={opt}>
                  {formatCampaign(opt)}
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

          <div className="metric-bar" aria-label="Selected SKU forecast">
            <div className="metric-cell">
              <span className="metric-label">Low (P10)</span>
              <strong className="metric-value">{formatUnits(exactSummary.p10_total)}</strong>
              <span className="metric-sub">8-week units</span>
            </div>
            <div className="metric-cell">
              <span className="metric-label">Expected (P50)</span>
              <strong className="metric-value">{formatUnits(exactSummary.p50_total)}</strong>
              <span className="metric-sub">middle estimate</span>
            </div>
            <div className="metric-cell">
              <span className="metric-label">High (P90)</span>
              <strong className="metric-value">{formatUnits(exactSummary.p90_total)}</strong>
              <span className="metric-sub">8-week units</span>
            </div>
            <div className="metric-cell">
              <span className="metric-label">Order quantity</span>
              <strong className="metric-value">{formatUnits(exactSummary.buy_qty)}</strong>
              <span className="metric-sub">
                Unsure score {formatUnits(exactSummary.unsure_score, { decimals: 1 })}
              </span>
            </div>
          </div>
        </section>
      )}

      {matches.length > 1 && (
        <section className="panel" aria-labelledby="matching-list-heading">
          <div className="panel-header">
            <div>
              <h2 id="matching-list-heading">
                Keep narrowing ({formatUnits(matches.length)} matches)
              </h2>
              <p className="panel-caption">
                Choose more attributes above until one SKU remains, or open one directly.
              </p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Product</th>
                  <th scope="col">Sub-category</th>
                  <th scope="col">Colour</th>
                  <th scope="col">Material</th>
                  <th scope="col">Price band</th>
                  <th scope="col">Launch date</th>
                </tr>
              </thead>
              <tbody>
                {matches.slice(0, 10).map((row) => (
                  <tr key={row.sku_id}>
                    <td>
                      <Link to={`/product/${encodeURIComponent(row.sku_id)}`}>
                        {row.sku_name}
                      </Link>
                    </td>
                    <td>{formatLabel(row.sub_category)}</td>
                    <td>{row.colour}</td>
                    <td>{row.material}</td>
                    <td>{formatLabel(row.price_band)}</td>
                    <td>{row.launch_date}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </section>
  );
}
