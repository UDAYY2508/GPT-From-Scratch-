import { useCallback, useEffect, useState } from 'react';
import { API_BASE_URL, checkApiHealth } from '../services/api';
import type { ApiHealthStatus } from '../types/lab';

export function useBackendStatus() {
  const [status, setStatus] = useState<ApiHealthStatus>({
    state: 'checking',
    message: 'Checking FastAPI backend…',
    baseUrl: API_BASE_URL,
    lastChecked: null,
    latencyMs: null,
  });

  const refresh = useCallback(async () => {
    setStatus((prev) => ({
      ...prev,
      state: 'checking',
      message: 'Checking FastAPI backend…',
    }));

    try {
      const result = await checkApiHealth();
      setStatus({
        state: 'online',
        message: result.message,
        baseUrl: API_BASE_URL,
        lastChecked: new Date().toLocaleTimeString(),
        latencyMs: result.latencyMs,
      });
    } catch {
      setStatus({
        state: 'offline',
        message: 'Backend unreachable',
        baseUrl: API_BASE_URL,
        lastChecked: new Date().toLocaleTimeString(),
        latencyMs: null,
      });
    }
  }, []);

  useEffect(() => {
    let cancelled = false;

    checkApiHealth()
      .then((result) => {
        if (cancelled) return;
        setStatus({
          state: 'online',
          message: result.message,
          baseUrl: API_BASE_URL,
          lastChecked: new Date().toLocaleTimeString(),
          latencyMs: result.latencyMs,
        });
      })
      .catch(() => {
        if (cancelled) return;
        setStatus({
          state: 'offline',
          message: 'Backend unreachable',
          baseUrl: API_BASE_URL,
          lastChecked: new Date().toLocaleTimeString(),
          latencyMs: null,
        });
      });

    return () => {
      cancelled = true;
    };
  }, []);

  return { status, refresh };
}
