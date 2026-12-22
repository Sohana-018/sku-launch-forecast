import { useFilters, type ProductSummaryRow } from "../lib/filters";

export default function NewProduct({
  filteredRows,
}: {
  filteredRows: readonly ProductSummaryRow[];
}) {
  const { totalCount } = useFilters();

  return (
    <section className="page-section">
      <header className="page-header">
        <h1>New product</h1>
        <p className="page-subtitle">
          {filteredRows.length} of {totalCount} catalog products match active filters
        </p>
      </header>
      <div className="panel">
        <p>Client-side launch calculator will be wired in an upcoming change.</p>
      </div>
    </section>
  );
}
