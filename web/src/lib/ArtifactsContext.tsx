import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { loadAll, type LoadedArtifacts } from "./artifacts";

interface ArtifactsContextValue {
  data: LoadedArtifacts | null;
  loading: boolean;
  error: string | null;
}

const ArtifactsContext = createContext<ArtifactsContextValue | undefined>(undefined);

let cachedPromise: Promise<LoadedArtifacts> | null = null;

function loadAllOnce(): Promise<LoadedArtifacts> {
  if (!cachedPromise) {
    cachedPromise = loadAll();
  }
  return cachedPromise;
}

export function ArtifactsProvider({ children }: { children: ReactNode }) {
  const [data, setData] = useState<LoadedArtifacts | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    loadAllOnce()
      .then((loaded) => {
        if (active) {
          setData(loaded);
          setLoading(false);
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setError(err instanceof Error ? err.message : String(err));
          setLoading(false);
        }
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <ArtifactsContext.Provider value={{ data, loading, error }}>
      {children}
    </ArtifactsContext.Provider>
  );
}

// oxlint-disable-next-line react/only-export-components
export function useArtifacts(): ArtifactsContextValue {
  const ctx = useContext(ArtifactsContext);
  if (!ctx) {
    throw new Error("useArtifacts must be used inside ArtifactsProvider");
  }
  return ctx;
}
