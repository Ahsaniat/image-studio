import { useCallback, useEffect, useState } from "react";

export interface ModelStatus {
  repo: string;
  model_dir: string;
  installed: boolean;
  downloading: boolean;
  cancelled?: boolean;
  error?: string | null;
  current_file?: string | null;
  files_done?: number;
  files_total?: number;
  downloaded_bytes?: number;
  total_bytes?: number;
  percent?: number;
}

export function useModelStatus() {
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [busy, setBusy] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const response = await fetch("/api/model", { cache: "no-store" });
      if (!response.ok) {
        setStatus(null);
        return;
      }
      setStatus((await response.json()) as ModelStatus);
    } catch {
      setStatus(null);
    } finally {
      setLoaded(true);
    }
  }, []);

  useEffect(() => {
    let alive = true;
    const load = async () => {
      try {
        const response = await fetch("/api/model", { cache: "no-store" });
        if (!alive) return;
        if (response.ok) {
          setStatus((await response.json()) as ModelStatus);
        }
      } catch {
        // Backend may still be starting; keep the previous status.
      } finally {
        if (alive) setLoaded(true);
      }
    };
    void load();
    const interval = window.setInterval(load, 2000);
    return () => {
      alive = false;
      window.clearInterval(interval);
    };
  }, []);

  const startDownload = useCallback(async () => {
    setBusy(true);
    try {
      const response = await fetch("/api/model/download", { method: "POST" });
      if (response.ok) setStatus((await response.json()) as ModelStatus);
    } catch {
      // Polling will pick up the state/error once the backend answers.
    } finally {
      setBusy(false);
    }
  }, []);

  const cancelDownload = useCallback(async () => {
    setBusy(true);
    try {
      const response = await fetch("/api/model/cancel", { method: "POST" });
      if (response.ok) setStatus((await response.json()) as ModelStatus);
    } catch {
      // Ignore; polling will reconcile.
    } finally {
      setBusy(false);
    }
  }, []);

  return { status, loaded, busy, refresh, startDownload, cancelDownload };
}
