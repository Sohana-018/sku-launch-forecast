import { useEffect, useMemo, type ReactNode } from "react";
import { Navigate, Route, Routes, useLocation } from "react-router-dom";
import HelpPanel from "./components/HelpPanel";
import TopNav from "./components/TopNav";
import { useArtifacts } from "./lib/ArtifactsContext";
import { useDecisions } from "./lib/decisions";
import { buildProductRows, FiltersProvider, useFilters } from "./lib/filters";
import Accuracy from "./routes/Accuracy";
import BuyPlan from "./routes/BuyPlan";
import Holidays from "./routes/Holidays";
import NewProduct from "./routes/NewProduct";
import NotFound from "./routes/NotFound";
import Overview from "./routes/Overview";
import ProductDetail from "./routes/ProductDetail";
import "./theme.css";
import "./App.css";

function EmptyFilterState() {
  const { resetFilters } = useFilters();
  return (
    <section className="panel empty-state" role="status">
      <h1>No matching products</h1>
      <p>No products match the current filters.</p>
      <button type="button" className="btn-primary" onClick={resetFilters}>
        Clear filters
      </button>
    </section>
  );
}

function ArtifactsReady({ children }: { children: ReactNode }) {
  const { loading, error, data } = useArtifacts();

  if (loading) {
    return (
      <section className="panel">
        <p>Loading forecast artifacts...</p>
      </section>
    );
  }

  if (error || !data) {
    return (
      <section className="panel">
        <h1>Failed to load artifacts</h1>
        <p>{error ?? "No artifact data available."}</p>
      </section>
    );
  }

  return <>{children}</>;
}

function FilteredView({
  render,
}: {
  render: (rows: ReturnType<typeof useFilters>["filteredRows"]) => ReactNode;
}) {
  const { filteredRows } = useFilters();

  if (filteredRows.length === 0) {
    return <EmptyFilterState />;
  }

  return <>{render(filteredRows)}</>;
}

function AppShell() {
  const location = useLocation();
  return (
    <div className="app-shell">
      <TopNav />
      <main className="app-main">
        <div key={location.pathname} className="app-container page-enter">
          <HelpPanel />
          <Routes>
            <Route path="/" element={<Navigate to="/overview" replace />} />
            <Route
              path="/overview"
              element={
                <ArtifactsReady>
                  <FilteredView render={(rows) => <Overview filteredRows={rows} />} />
                </ArtifactsReady>
              }
            />
            <Route
              path="/buy"
              element={
                <ArtifactsReady>
                  <FilteredView render={(rows) => <BuyPlan filteredRows={rows} />} />
                </ArtifactsReady>
              }
            />
            <Route
              path="/product/:sku"
              element={
                <ArtifactsReady>
                  <ProductDetail />
                </ArtifactsReady>
              }
            />
            <Route
              path="/new"
              element={
                <ArtifactsReady>
                  <NewProduct />
                </ArtifactsReady>
              }
            />
            <Route
              path="/holidays"
              element={
                <ArtifactsReady>
                  <Holidays />
                </ArtifactsReady>
              }
            />
            <Route
              path="/accuracy"
              element={
                <ArtifactsReady>
                  <Accuracy />
                </ArtifactsReady>
              }
            />
            <Route path="*" element={<NotFound />} />
          </Routes>
        </div>
      </main>
    </div>
  );
}

export default function App() {
  const { data } = useArtifacts();
  const [decisions] = useDecisions();

  useEffect(() => {
    const apiUrl = String(import.meta.env.VITE_API_URL ?? "").trim().replace(/\/$/, "");
    if (!apiUrl) return;
    fetch(`${apiUrl}/api/health`).catch(() => {
      // ignore wake-up errors; never block rendering
    });
  }, []);

  const allRows = useMemo(
    () => (data ? buildProductRows(data.products, data.summary, data.buy) : []),
    [data],
  );

  const reviewedSkuIds = useMemo<ReadonlySet<string>>(
    () => new Set(Object.keys(decisions)),
    [decisions],
  );

  return (
    <FiltersProvider rows={allRows} reviewedSkuIds={reviewedSkuIds}>
      <AppShell />
    </FiltersProvider>
  );
}
