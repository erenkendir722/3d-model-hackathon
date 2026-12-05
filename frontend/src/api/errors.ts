import type { Issue } from './types';

/** HTTP hatası. Backend 400 gövdesindeki `issues` (docs/api.md) burada taşınır; arayüz bunları Türkçe gösterir. */
export class ApiError extends Error {
  readonly status: number;
  readonly issues: Issue[];

  constructor(status: number, path: string, issues: Issue[] = []) {
    super(`HTTP ${status}: ${path}`);
    this.name = 'ApiError';
    this.status = status;
    this.issues = issues;
  }
}

/**
 * Hata gövdesinden Issue listesini çıkarır. İki biçim kabul edilir:
 * `{"issues": [...]}` (sözleşme) ve FastAPI HTTPException'ın `{"detail": {"issues": [...]}}` biçimi.
 */
export function issuesFromBody(body: unknown): Issue[] {
  if (!body || typeof body !== 'object') return [];
  const record = body as { issues?: unknown; detail?: unknown };
  if (Array.isArray(record.issues)) return record.issues as Issue[];
  if (record.detail && typeof record.detail === 'object') return issuesFromBody(record.detail);
  return [];
}
