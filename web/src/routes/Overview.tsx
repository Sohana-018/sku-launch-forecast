import { useMemo } from "react";
import HeroBand from "../components/HeroBand";
import ProductTable from "../components/ProductTable";
import ReviewQueue from "../components/ReviewQueue";
import { useArtifacts } from "../lib/ArtifactsContext";
import { useFilters, type ProductSummaryRow } from "../lib/filters";
import { buildReviewQueueRows } from "../lib/reviewQueue";

export default function Overview({
  filteredRows,
}: {
  filteredRows: readonly ProductSummaryRow[];
}) {
  const { totalCount } = useFilters();
  const { data } = useArtifacts();

  const reviewRows = useMemo(
    () => (data ? buildReviewQueueRows(data.leastConfident, data.products, data.summary) : []),
    [data],
  );

  return (
    <section className="page-section">
      <HeroBand n={filteredRows.length} />
      <ReviewQueue rows={reviewRows} />
      <ProductTable filteredRows={filteredRows} totalCount={totalCount} />
    </section>
  );
}
