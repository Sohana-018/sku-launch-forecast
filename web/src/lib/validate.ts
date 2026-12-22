export interface SnapResult {
  snapped: string;
  moved: boolean;
}

export function parseLocalIsoDate(value: string): Date | null {
  const trimmed = value.trim();
  if (!/^\d{4}-\d{2}-\d{2}$/.test(trimmed)) return null;
  const [yStr, mStr, dStr] = trimmed.split("-");
  const year = Number(yStr);
  const month = Number(mStr);
  const day = Number(dStr);
  const d = new Date(year, month - 1, day);
  if (
    Number.isNaN(d.getTime()) ||
    d.getFullYear() !== year ||
    d.getMonth() !== month - 1 ||
    d.getDate() !== day
  ) {
    return null;
  }
  return d;
}

export function formatLocalIsoDate(d: Date): string {
  const year = String(d.getFullYear()).padStart(4, "0");
  const month = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

export function snapToLaunchMonday(
  value: string,
  first?: string | null,
  last?: string | null,
): SnapResult {
  const picked = parseLocalIsoDate(value);
  if (!picked) {
    return { snapped: value, moved: false };
  }

  const mondayOffset = (picked.getDay() + 6) % 7;
  const monday = new Date(picked.getFullYear(), picked.getMonth(), picked.getDate() - mondayOffset);
  let snapped = formatLocalIsoDate(monday);

  const firstDate = first ? parseLocalIsoDate(first) : null;
  const lastDate = last ? parseLocalIsoDate(last) : null;
  const firstStr = firstDate ? formatLocalIsoDate(firstDate) : null;
  const lastStr = lastDate ? formatLocalIsoDate(lastDate) : null;

  if (firstStr && snapped < firstStr) {
    snapped = firstStr;
  }
  if (lastStr && snapped > lastStr) {
    snapped = lastStr;
  }

  return {
    snapped,
    moved: snapped !== value.trim(),
  };
}

export function validateLaunchDate(
  value: string,
  first?: string | null,
  last?: string | null,
): string | null {
  const parsed = parseLocalIsoDate(value);
  if (!parsed) {
    return "That date is not a Monday. Launch weeks start on Mondays.";
  }

  const firstDate = first ? parseLocalIsoDate(first) : null;
  const lastDate = last ? parseLocalIsoDate(last) : null;
  const firstStr = firstDate ? formatLocalIsoDate(firstDate) : null;
  const lastStr = lastDate ? formatLocalIsoDate(lastDate) : null;

  if ((firstStr && value.trim() < firstStr) || (lastStr && value.trim() > lastStr)) {
    return "That date is outside the launch window.";
  }

  if (parsed.getDay() !== 1) {
    return "That date is not a Monday. Launch weeks start on Mondays.";
  }

  return null;
}
