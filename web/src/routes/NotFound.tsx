import { Link } from "react-router-dom";

export default function NotFound() {
  return (
    <section className="page-section">
      <header className="page-header">
        <h1>Page not found</h1>
        <p className="page-subtitle">The route you opened does not exist.</p>
      </header>
      <div className="panel">
        <p>
          <Link to="/overview">Back to Overview</Link>
        </p>
      </div>
    </section>
  );
}
