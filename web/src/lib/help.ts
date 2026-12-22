import type { ProductSummaryRow } from "./filters.ts";
import { formatUnits, roundUnits } from "./format.ts";
import { plainLabel } from "./plain.ts";

export type HelpContext = "overview" | "product" | "new";

export interface HelpProductRow
  extends Pick<
    ProductSummaryRow,
    "sku_name" | "p10_total" | "p50_total" | "p90_total" | "buy_qty" | "unsure_score" | "is_low_conf"
  > {
  reason?: string;
}

export function helpContextForPath(pathname: string): HelpContext | null {
  if (pathname === "/" || pathname === "/overview" || pathname === "/buy") {
    return "overview";
  }
  if (pathname.startsWith("/product/")) {
    return "product";
  }
  if (pathname === "/new") {
    return "new";
  }
  return null;
}

export function helpLines(context: HelpContext, row?: HelpProductRow): string[] {
  if (context === "overview") {
    return [
      "The table lists every new product launching with no prior sales history, sorted by its 8-week forecast.",
      `Across the selection, "${plainLabel("Expected (P50)")}" shows the ${plainLabel("P50")} 8-week demand and "${plainLabel("P10 \u2013 P90")}" gives the ${plainLabel("P10")} and ${plainLabel("P90")} ends of the range.`,
      `Use "${plainLabel("Recommended buy")}" (${plainLabel("Buy qty")} in the order table) to add a ${plainLabel("Ratio")} above the forecast so stock stays covered if sales beat expectations.`,
      `Products marked "${plainLabel("Low confidence")}" have a high "${plainLabel("Uncertainty score")}" score because their range is wide or past look-alikes sold differently.`,
      "When you disagree with an order, use the Override button in the priority queue or on the Order plan to save your own quantity.",
    ];
  }

  if (context === "product") {
    if (!row) {
      return [
        `${plainLabel("Expected (P50)")} is our middle forecast for total units sold over the first 8 weeks.`,
        `${plainLabel("P10 \u2013 P90")} shows the ${plainLabel("P10")} to ${plainLabel("P90")} range around that forecast.`,
        `Any product flagged ${plainLabel("Low confidence")} has an elevated ${plainLabel("Uncertainty score")} and needs a closer look.`,
        `We recommend you ${plainLabel("Recommended buy")} (${plainLabel("Buy qty")}), which builds in a ${plainLabel("Ratio")} above the forecast.`,
        `Open "How the expected units add up" below the chart to inspect ${plainLabel("SHAP")} for this product.`,
      ];
    }

    const unsureText = formatUnits(row.unsure_score, { decimals: 1 });
    const flagLine = row.is_low_conf
      ? row.reason
        ? `This product is flagged ${plainLabel("Low confidence")} (${plainLabel("Unsure score")} ${unsureText}): ${row.reason}`
        : `This product is flagged ${plainLabel("Low confidence")} (${plainLabel("Unsure score")} ${unsureText}) because its range is wide or past look-alikes disagreed.`
      : `Not flagged ${plainLabel("Low confidence")}: ${plainLabel("Unsure score")} is ${unsureText}, within the normal range.`;

    return [
      `For ${row.sku_name}, "${plainLabel("Expected (P50)")}" is ${formatUnits(roundUnits(row.p50_total))} units in its first 8 weeks.`,
      `Its "${plainLabel("P10 \u2013 P90")}" range runs from ${formatUnits(roundUnits(row.p10_total))} to ${formatUnits(roundUnits(row.p90_total))} units (${plainLabel("P10")} to ${plainLabel("P90")}).`,
      flagLine,
      `Look at "${plainLabel("Recommended buy")}": ${formatUnits(roundUnits(row.buy_qty))} units (${plainLabel("Buy qty")} after adding the ${plainLabel("Ratio")}).`,
      `Open "How the expected units add up" below the weekly chart to see ${plainLabel("SHAP")} from similar products and product details.`,
    ];
  }

  return [
    "Pick a launch date inside the shown launch window so weekly forecasts match real calendar weeks.",
    "Mid-week dates snap back to that week's Monday because weekly forecasts always run Monday to Sunday.",
    `Each forecast combines product attributes and similar past launches to estimate "${plainLabel("Expected (P50)")}" and a "${plainLabel("P10 \u2013 P90")}" range.`,
    `The suggested "${plainLabel("Recommended buy")}" (${plainLabel("Buy qty")}) applies a ${plainLabel("Ratio")} above the ${plainLabel("P50")} forecast to guard against stockouts.`,
    `It also checks "${plainLabel("Unsure score")}" so unfamiliar colours, materials or wide bands alert you when items "${plainLabel("Low confidence")}".`,
  ];
}
