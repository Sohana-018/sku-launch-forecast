import { Navigate, Route, Routes, useParams } from "react-router-dom";
import { useArtifacts } from "./lib/ArtifactsContext";

function OverviewPage() {
  const { data, loading, error } = useArtifacts();
  if (loading) return <h1>Overview</h1>;
  if (error || !data) return <h1>Overview — Error: {error ?? "no data"}</h1>;
  return (
    <main>
      <h1>Overview</h1>
      <p>
        Loaded {data.buy.length} buy rows, {data.leastConfident.length} least-confident rows, and{" "}
        {data.weekly.length} weekly rows.
      </p>
    </main>
  );
}

function ProductPage() {
  const { sku } = useParams<{ sku: string }>();
  const { data, loading, error } = useArtifacts();
  if (loading) return <h1>Product {sku}</h1>;
  if (error || !data) return <h1>Product {sku} — Error: {error ?? "no data"}</h1>;
  const weeklyCount = data.weekly.filter((r) => r.sku_id === sku).length;
  const explanationCount = data.explanations.filter((r) => r.sku_id === sku).length;
  return (
    <main>
      <h1>Product {sku}</h1>
      <p>
        Loaded {weeklyCount} weekly rows and {explanationCount} explanation rows.
      </p>
    </main>
  );
}

function NewProductPage() {
  const { data, loading, error } = useArtifacts();
  if (loading) return <h1>New product</h1>;
  if (error || !data) return <h1>New product — Error: {error ?? "no data"}</h1>;
  return (
    <main>
      <h1>New product</h1>
      <p>Loaded {data.buy.length} reference product rows.</p>
    </main>
  );
}

function AccuracyPage() {
  const { data, loading, error } = useArtifacts();
  if (loading) return <h1>Accuracy</h1>;
  if (error || !data) return <h1>Accuracy — Error: {error ?? "no data"}</h1>;
  return (
    <main>
      <h1>Accuracy</h1>
      <p>
        Loaded {data.devPredictions.length} dev prediction rows and{" "}
        {data.metricsFinal.five_worst_dev_skus.length} worst-dev SKU rows.
      </p>
    </main>
  );
}

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Navigate to="/overview" replace />} />
      <Route path="/overview" element={<OverviewPage />} />
      <Route path="/product/:sku" element={<ProductPage />} />
      <Route path="/new" element={<NewProductPage />} />
      <Route path="/accuracy" element={<AccuracyPage />} />
    </Routes>
  );
}
