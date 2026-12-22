import { formatUnits } from "../lib/format";

export default function HeroBand({ n }: { n: number }) {
  return (
    <header className="hero">
      <div className="hero-inner">
        <div className="hero-copy">
          <h1>New SKU Launch Demand Forecast</h1>
          <p>
            How many units each new product will sell in its first 8 weeks, and how many to buy.
          </p>
        </div>
        <div className="hero-card" data-testid="hero-card">
          <strong className="hero-count">{formatUnits(n)}</strong>
          <span className="hero-label">products selected</span>
          <span className="hero-caption">from the forecast set</span>
        </div>
      </div>
    </header>
  );
}
