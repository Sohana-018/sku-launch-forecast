import { useCallback, useSyncExternalStore } from "react";

export type DecisionKind = "accept" | "override" | "review";

export interface Decision {
  decision: DecisionKind;
  note: string;
  at: string;
}

export type DecisionInput = {
  decision: DecisionKind;
  note?: string;
  at?: string;
};

export type DecisionsMap = Record<string, Decision>;

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export const KEY = "zenith.decisions.v1";

const VALID_KINDS = new Set<string>(["accept", "override", "review"]);
const EMPTY_DECISIONS: DecisionsMap = Object.freeze({});

const listeners = new Set<() => void>();
let cachedRaw: string | null | undefined;
let cachedSnapshot: DecisionsMap = EMPTY_DECISIONS;
let storageListenerAttached = false;

function resolveStorage(storage?: StorageLike | null): StorageLike | null {
  if (storage !== undefined) return storage;
  try {
    if (typeof globalThis !== "undefined" && "localStorage" in globalThis && globalThis.localStorage) {
      return globalThis.localStorage;
    }
  } catch {
    return null;
  }
  return null;
}

function isValidDecision(value: unknown): value is Decision {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const candidate = value as Record<string, unknown>;
  return (
    typeof candidate.decision === "string" &&
    VALID_KINDS.has(candidate.decision) &&
    typeof candidate.note === "string" &&
    typeof candidate.at === "string"
  );
}

export function parseDecisionsPayload(raw: string | null): DecisionsMap {
  if (!raw) return {};
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return {};
    }
    const clean: DecisionsMap = {};
    for (const [sku, entry] of Object.entries(parsed as Record<string, unknown>)) {
      const trimmedSku = sku.trim();
      if (trimmedSku && isValidDecision(entry)) {
        clean[trimmedSku] = {
          decision: entry.decision,
          note: entry.note,
          at: entry.at,
        };
      }
    }
    return clean;
  } catch {
    return {};
  }
}

export function readDecisions(storage?: StorageLike | null): DecisionsMap {
  const store = resolveStorage(storage);
  if (!store) return {};
  try {
    return parseDecisionsPayload(store.getItem(KEY));
  } catch {
    return {};
  }
}

function emitChange(): void {
  for (const listener of listeners) {
    listener();
  }
}

export function writeDecision(
  sku: string,
  input: DecisionInput,
  storage?: StorageLike | null,
): DecisionsMap {
  const trimmedSku = sku.trim();
  const current = readDecisions(storage);
  if (!trimmedSku) return current;

  const entry: Decision = {
    decision: input.decision,
    note: typeof input.note === "string" ? input.note : "",
    at: typeof input.at === "string" && input.at.length > 0 ? input.at : new Date().toISOString(),
  };

  const next: DecisionsMap = {
    ...current,
    [trimmedSku]: entry,
  };
  const serialized = JSON.stringify(next);
  const store = resolveStorage(storage);
  if (store) {
    store.setItem(KEY, serialized);
  }
  if (storage === undefined) {
    cachedRaw = serialized;
    cachedSnapshot = next;
    emitChange();
  }
  return next;
}

function getSnapshot(): DecisionsMap {
  const store = resolveStorage();
  if (!store) return EMPTY_DECISIONS;
  let raw: string | null = null;
  try {
    raw = store.getItem(KEY);
  } catch {
    return EMPTY_DECISIONS;
  }
  if (raw === cachedRaw) {
    return cachedSnapshot;
  }
  cachedRaw = raw;
  cachedSnapshot = parseDecisionsPayload(raw);
  return cachedSnapshot;
}

function getServerSnapshot(): DecisionsMap {
  return EMPTY_DECISIONS;
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  if (typeof window !== "undefined" && !storageListenerAttached) {
    storageListenerAttached = true;
    window.addEventListener("storage", (ev: StorageEvent) => {
      if (ev.key === KEY || ev.key === null) {
        cachedRaw = undefined;
        emitChange();
      }
    });
  }
  return () => {
    listeners.delete(listener);
  };
}

export function useDecisions(): readonly [DecisionsMap, (sku: string, decision: DecisionInput) => void] {
  const decisions = useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);
  const setDecision = useCallback((sku: string, decision: DecisionInput) => {
    writeDecision(sku, decision);
  }, []);
  return [decisions, setDecision] as const;
}

export function nextUnreviewedSku(
  orderedSkus: readonly string[],
  currentSku: string,
  decisions: DecisionsMap,
): string {
  if (orderedSkus.length === 0) return currentSku;
  const startIdx = orderedSkus.indexOf(currentSku);
  const baseIdx = startIdx >= 0 ? startIdx : 0;
  for (let offset = 1; offset < orderedSkus.length; offset += 1) {
    const candidate = orderedSkus[(baseIdx + offset) % orderedSkus.length];
    if (!Object.prototype.hasOwnProperty.call(decisions, candidate)) {
      return candidate;
    }
  }
  if (!Object.prototype.hasOwnProperty.call(decisions, orderedSkus[baseIdx])) {
    return orderedSkus[baseIdx];
  }
  return currentSku;
}
