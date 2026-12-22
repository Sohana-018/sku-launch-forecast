// Change 15 owns the final rounding/totals rule and will extend this module with totals.ts.

export interface FormatUnitsOptions {
  decimals?: number;
  suffix?: string;
}

export function roundUnits(n: number): number {
  if (!Number.isFinite(n)) return 0;
  const rounded = Math.round(n);
  return Object.is(rounded, -0) ? 0 : rounded;
}

export function formatUnits(n: number, opts?: FormatUnitsOptions): string {
  const safe = Number.isFinite(n) ? n : 0;
  const decimals = opts?.decimals;
  let formatted: string;

  if (typeof decimals === "number" && Number.isInteger(decimals) && decimals >= 0) {
    formatted = new Intl.NumberFormat("en-US", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    }).format(Object.is(safe, -0) ? 0 : safe);
  } else {
    formatted = new Intl.NumberFormat("en-US", {
      maximumFractionDigits: 0,
    }).format(roundUnits(safe));
  }

  return opts?.suffix ? `${formatted}${opts.suffix}` : formatted;
}

export function formatPercent(fraction: number, decimals = 2): string {
  const safe = Number.isFinite(fraction) ? fraction : 0;
  return new Intl.NumberFormat("en-US", {
    style: "percent",
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(safe);
}

export function roundCost(n: number): number {
  return roundUnits(n);
}

export function formatCost(n: number): string {
  return formatUnits(n);
}

export function formatSignedUnits(n: number): string {
  const rounded = roundUnits(n);
  if (rounded > 0) return `+${formatUnits(rounded)}`;
  return formatUnits(rounded);
}

export function formatSignedCost(n: number): string {
  return formatSignedUnits(n);
}
