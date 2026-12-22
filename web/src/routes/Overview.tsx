import HeroBand from "../components/HeroBand";
import ProductTable from "../components/ProductTable";
import { useFilters, type ProductSummaryRow } from "../lib/filters";

export default function Overview({
  filteredRows,
}: {
  filteredRows: readonly ProductSummaryRow[];
}) {
  const { totalCount } = useFilters();

  return (
    <section className="page-section">
      <HeroBand n={filteredRows.length} />
      <ProductTable filteredRows={filteredRows} totalCount={totalCount} />
    </section>
  );
}
