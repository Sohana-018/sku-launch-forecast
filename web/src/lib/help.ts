import type { ProductSummaryRow } from "./filters.ts";
import { formatUnits, roundUnits } from "./format.ts";
import { plainLabel } from "./plain.ts";

export type HelpContext = "overview" | "product" | "new";

export type HelpProductRow = Pick<
  ProductSummaryRow,
  "sku_name" | "p10_total" | "p50_total" | "p90_total" | "buy_qty" | "unsure_score" | "is_low_conf"
>;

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
      `Across the selection, "${plainLabel("Expected (P50)")}" shows the expected 8-week demand, and "${plainLabel("P10 \u2013 P90")}" gives the ends of the range.`,
      `Use "${plainLabel("Recommended buy")}" to add a safety margin above the forecast, so stock stays covered if sales beat expectations.`,
      `Products marked "${plainLabel("Low confidence")}" have a higher "${plainLabel("Uncertainty score")}" score, because their range is wide or similar launches sold differently.`,
      "When you disagree with an order, use Override in the priority queue or the order plan to save your own quantity.",
    ];
  }

  if (context === "product") {
    if (!row) {
      return [
        `"${plainLabel("Expected (P50)")}" is the middle 8-week unit forecast.`,
        `The "${plainLabel("P10 \u2013 P90")}" range shows the ends of the 8-week forecast.`,
        `Products marked "${plainLabel("Low confidence")}" have a higher "${plainLabel("Unsure score")}" score because their range is wide or similar launches differed.`,
        `"${plainLabel("Recommended buy")}" already includes a safety margin over the forecast.`,
        'Open "How the expected units add up" below the weekly chart to see what moved the number.',
      ];
    }

    const unsureText = formatUnits(row.unsure_score, { decimals: 1 });
    const statusWord = row.is_low_conf ? "" : "not ";
    const rangeWord = row.is_low_conf ? "wide" : "normal";

    return [
      `For ${row.sku_name}, "${plainLabel("Expected (P50)")}" is ${formatUnits(roundUnits(row.p50_total))} units in its first 8 weeks.`,
      `The "${plainLabel("P10 \u2013 P90")}" range is ${formatUnits(roundUnits(row.p10_total))} to ${formatUnits(roundUnits(row.p90_total))} units.`,
      `This product is ${statusWord}marked "${plainLabel("Low confidence")}": "${plainLabel("Unsure score")}" is ${unsureText}, which is ${rangeWord}.`,
      `"${plainLabel("Recommended buy")}" is ${formatUnits(roundUnits(row.buy_qty))} units, which already includes a safety margin over the forecast.`,
      'Open "How the expected units add up" below the weekly chart to see what moved the number.',
    ];
  }

  return [
    'Pick a launch date inside the shown "launch window" so the forecast lines up with real calendar weeks.',
    'Mid-week dates trigger the "Monday snap" back to that week\'s Monday, because weekly forecasts always run Monday to Sunday.',
    `The result estimates "${plainLabel("Expected (P50)")}" and a "${plainLabel("P10 \u2013 P90")}" range from the product's attributes and similar past launches.`,
    `"${plainLabel("Recommended buy")}" already includes a safety margin over the forecast to help prevent stockouts.`,
    `It also shows "${plainLabel("Unsure score")}", flagging "${plainLabel("Low confidence")}" when colours, materials, or ranges look unusual.`,
  ];
}
