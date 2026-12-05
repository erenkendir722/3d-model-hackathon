import type { HealthResponse } from './types';

/** Boş = aynı köken (Vite proxy ya da make demo). Colab'da .env içindeki VITE_API_BASE = tünel URL'si. */
export const API_BASE: string = import.meta.env.VITE_API_BASE ?? '';

async function getJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) throw new Error(`HTTP ${response.status}: ${path}`);
  return (await response.json()) as T;
}

export const getHealth = () => getJson<HealthResponse>('/api/health');

// TODO(Arda): validatePhoto, reconstruct, getJob, deleteJob (sözleşme: docs/api.md).
// Backend hazır olana kadar sahte yanıtla çalış.
