export const PLAIN_LABELS: Readonly<Record<string, string>> = {
  P10: "low",
  P50: "expected",
  P90: "high",
  "P10 \u2013 P90": "low to high",
  "Expected (P50)": "we expect to sell",
  "Expected units": "we expect to sell",
  "Expected demand": "we expect to sell",
  "Recommended buy": "order this many",
  "Uncertainty score": "how unsure we are",
  "Unsure score": "how unsure we are",
  "Low confidence": "need a closer look",
  SHAP: "what moved the number",
  "Buy qty": "order qty",
  Ratio: "safety margin",
  Flag: "needs a look",
};

export function plainLabel(term: string): string {
  if (Object.prototype.hasOwnProperty.call(PLAIN_LABELS, term)) {
    return PLAIN_LABELS[term];
  }
  return term;
}
