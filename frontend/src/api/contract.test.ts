// Hata kodu sözleşmesi: backend/app/core/errors.py ↔ types.ts (IssueCode) ↔ tr.ts ↔ sahte sunucu (docs/api.md).
// IssueCode yalnız bir tip; çalışma anında errors.py'deki MESSAGES okunur. tr.issues ve ISSUE_SEVERITY derleme
// anında `satisfies Record<IssueCode, …>` ile IssueCode'a bağlı: bir kod eksik ya da fazlaysa bu test kırılır.
import { describe, expect, it } from 'vitest';
import errorsPy from '../../../backend/app/core/errors.py?raw';
import { tr } from '../i18n/tr';
import { ISSUE_SEVERITY } from './mock';
import type { Severity } from './types';

/** errors.py → MESSAGES: `"KOD": ("error" | "warning", "metin")`. */
function backendSeverities(source: string): Record<string, Severity> {
  const block = source.slice(source.indexOf('MESSAGES'));
  const entries = [...block.matchAll(/^\s+"([A-Z_]+)":\s*\(\s*"(error|warning)"/gm)];
  return Object.fromEntries(entries.map(([, code, severity]) => [code, severity as Severity]));
}

const backend = backendSeverities(errorsPy);
const sorted = (keys: readonly string[]) => [...keys].sort();

describe('hata kodu sözleşmesi (errors.py ↔ IssueCode ↔ tr.ts)', () => {
  it('errors.py okunabiliyor', () => {
    expect(Object.keys(backend).length).toBeGreaterThanOrEqual(14);
  });

  it('tr.issues anahtarları (= IssueCode) errors.py kodlarıyla aynı', () => {
    expect(sorted(Object.keys(tr.issues))).toEqual(sorted(Object.keys(backend)));
  });

  it('sahte sunucunun önem düzeyleri errors.py ile aynı', () => {
    expect(ISSUE_SEVERITY).toEqual(backend);
  });

  it('uyar ama kilitleme: error yalnız MISSING_PHOTO, UNSUPPORTED_FILE ve PIPELINE_FAILED', () => {
    const errors = Object.keys(backend).filter((code) => backend[code] === 'error');
    expect(sorted(errors)).toEqual(['MISSING_PHOTO', 'PIPELINE_FAILED', 'UNSUPPORTED_FILE']);
  });

  it('geçmiş zamanlı iş uyarıları bilinen kodlar için', () => {
    for (const code of Object.keys(tr.jobWarnings)) expect(backend).toHaveProperty(code);
  });
});
