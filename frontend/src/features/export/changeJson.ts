// Değişiklik JSON'u (F12): `<kişi>_changes.json`, docs/change_json_schema.md ile birebir. Sahip: Arda.
// Saf fonksiyonlar (DOM yok): vitest ile node ortamında test edilir. Ölçümler F15 satırlarından (toChangeJsonMeasurements).
import { TOOL_IDS, TOOLS, type ToolId, type ToolUnit } from '../../config/tools';
import type { MeasurementRow, MeasurementUnit } from '../measure/measurements';
import type { ChangeLogEntry, ToolValues } from '../../state/store';
import type { ViewId } from '../../three/cameraPresets';
import { stepPrecision } from '../editor/sliderMath';

export const SCHEMA_VERSION = '1.0';

/** Türkiye saati: UTC+3, yaz saati uygulaması yok. Makinenin saat diliminden bağımsız yazılır. */
const TURKEY_OFFSET_MS = 3 * 60 * 60 * 1000;
const TURKEY_SUFFIX = '+03:00';

/** Kişi kodu dosya adına girer: Türkçe karakter, boşluk ve "/" olmasın. */
const SUBJECT_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$/;

export interface ToolChange {
  tool: ToolId;
  label: string;
  value: number;
  unit: ToolUnit;
  range: [number, number];
  reference_view: ViewId;
}

export interface Measurement {
  before: number;
  after: number;
  unit: string;
}

export type HistoryRecord =
  | { t: string; tool: ToolId; from: number; to: number }
  | { t: string; tool: 'reset'; from: Partial<ToolValues>; to: Partial<ToolValues> };

export interface ChangeJson {
  schema_version: string;
  subject: string;
  created_at: string;
  base_model: string;
  units: { length: 'mm'; angle: 'deg'; ratio: '%' };
  /** Yüklemeden düzenlenebilir modele süre (sn); model hazır değilse null. */
  generation_time_s: number | null;
  changes: ToolChange[];
  measurements: Record<string, Measurement>;
  history: HistoryRecord[];
}

export interface ChangeJsonInput {
  subject: string;
  /** Onaylı araç değerleri (store.committed); sürüklenmekte olan değer dosyaya girmez. */
  committed: ToolValues;
  changeLog: readonly ChangeLogEntry[];
  generationSeconds: number | null;
  /** Dosyanın oluşturulduğu an (ms). */
  now: number;
  /** Ölçümler: toChangeJsonMeasurements(store.measurementRows). Verilmezse boş nesne. */
  measurements?: Record<string, Measurement>;
}

export type ExportFile = 'originalGlb' | 'editedGlb' | 'zip' | 'changes' | 'paftaPng' | 'paftaPdf';

const FILE_SUFFIX: Record<ExportFile, string> = {
  originalGlb: '_original.glb',
  editedGlb: '_edited.glb',
  zip: '_original.zip',
  changes: '_changes.json',
  paftaPng: '_pafta.png',
  paftaPdf: '_pafta.pdf',
};

/** Dosya adı: kisi1_original.glb, kisi1_changes.json… */
export const exportFileName = (subject: string, file: ExportFile): string => `${subject}${FILE_SUFFIX[file]}`;

export const isValidSubject = (subject: string): boolean => SUBJECT_PATTERN.test(subject);

/** "2026-12-06T12:41:05+03:00" (ISO 8601, saniye hassasiyetinde). */
export function isoTurkey(ms: number): string {
  return new Date(ms + TURKEY_OFFSET_MS).toISOString().slice(0, 19) + TURKEY_SUFFIX;
}

const round = (value: number, digits: number): number => {
  const rounded = Number(value.toFixed(digits));
  return rounded === 0 ? 0 : rounded; // −0 yazılmasın
};

/** Değer, aracın adım hassasiyetinde (0,1 mm; 0,5°; %1): kayan nokta gürültüsü dosyaya girmez. */
const toolValue = (id: ToolId, value: number): number => round(value, stepPrecision(TOOLS[id].step));

function roundValues(values: Partial<ToolValues>): Partial<ToolValues> {
  const out: Partial<ToolValues> = {};
  for (const id of TOOL_IDS) {
    const value = values[id];
    if (value !== undefined) out[id] = toolValue(id, value);
  }
  return out;
}

function toHistoryRecord(entry: ChangeLogEntry): HistoryRecord {
  const t = isoTurkey(entry.t);
  if (entry.tool === 'reset') return { t, tool: 'reset', from: roundValues(entry.from), to: roundValues(entry.to) };
  return { t, tool: entry.tool, from: toolValue(entry.tool, entry.from), to: toolValue(entry.tool, entry.to) };
}

/** Sıfır olmayan araçlar, TOOL_IDS sırasıyla; etiket, birim, aralık ve referans görünüm tools.ts'den. */
export function toolChanges(committed: ToolValues): ToolChange[] {
  const changes: ToolChange[] = [];
  for (const id of TOOL_IDS) {
    const value = toolValue(id, committed[id]);
    if (value === 0) continue;
    const tool = TOOLS[id];
    changes.push({
      tool: id,
      label: tool.label,
      value,
      unit: tool.unit,
      range: [tool.min, tool.max],
      reference_view: tool.referenceViews[0],
    });
  }
  return changes;
}

/** Anahtar = ölçüm kimliği + birim eki (docs/change_json_schema.md); goode_ratio eksizdir. */
const MEASUREMENT_SUFFIX: Record<MeasurementUnit, string> = { mm: '_mm', deg: '_deg', ratio: '' };
/** Arayüzde gösterilen basamak: mm ve derece 1, oran 2 (ör. 0.47). */
const MEASUREMENT_DIGITS: Record<MeasurementUnit, number> = { mm: 1, deg: 1, ratio: 2 };

/**
 * Ölçüm satırları → `measurements` (MEASUREMENT_IDS sırasıyla). Ölçülemeyen satır (öncesi ya da sonrası yok)
 * yazılmaz; null değer yoktur. Satır yoksa (model FLAME değil, burun bulunamadı) boş nesne.
 */
export function toChangeJsonMeasurements(rows: readonly MeasurementRow[] | null): Record<string, Measurement> {
  const out: Record<string, Measurement> = {};
  for (const row of rows ?? []) {
    if (row.before === null || row.after === null) continue;
    if (!Number.isFinite(row.before) || !Number.isFinite(row.after)) continue;
    const digits = MEASUREMENT_DIGITS[row.unit];
    out[`${row.id}${MEASUREMENT_SUFFIX[row.unit]}`] = {
      before: round(row.before, digits),
      after: round(row.after, digits),
      unit: row.unit,
    };
  }
  return out;
}

export function buildChangeJson({
  subject,
  committed,
  changeLog,
  generationSeconds,
  now,
  measurements = {},
}: ChangeJsonInput): ChangeJson {
  return {
    schema_version: SCHEMA_VERSION,
    subject,
    created_at: isoTurkey(now),
    base_model: exportFileName(subject, 'originalGlb'),
    units: { length: 'mm', angle: 'deg', ratio: '%' },
    generation_time_s: generationSeconds === null ? null : round(generationSeconds, 1),
    changes: toolChanges(committed),
    measurements,
    history: changeLog.map(toHistoryRecord),
  };
}

/** Tek satır: `{"tool": "radix", "value": 1, "range": [-3, 3]}` (anahtar ve öğeler arasında boşluk). */
function inline(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(inline).join(', ')}]`;
  if (value !== null && typeof value === 'object') {
    return `{${Object.entries(value)
      .map(([key, item]) => `${JSON.stringify(key)}: ${inline(item)}`)
      .join(', ')}}`;
  }
  return JSON.stringify(value);
}

/** Dizi/nesne alanı: her öğe kendi satırında (4 boşluk), öğenin içi tek satır. Boşsa [] / {}. */
function block(value: unknown): string {
  if (Array.isArray(value)) {
    return value.length === 0 ? '[]' : `[\n${value.map((item) => `    ${inline(item)}`).join(',\n')}\n  ]`;
  }
  const entries = Object.entries(value as Record<string, unknown>);
  if (entries.length === 0) return '{}';
  return `{\n${entries.map(([key, item]) => `    ${JSON.stringify(key)}: ${inline(item)}`).join(',\n')}\n  }`;
}

const BLOCK_FIELDS: ReadonlySet<keyof ChangeJson> = new Set(['changes', 'measurements', 'history']);

/**
 * docs/change_json_schema.md örneğindeki düzen: 2 boşluk girinti, her değişiklik / ölçüm / geçmiş kaydı
 * tek satır (uzun geçmiş okunur kalır). Sonda satır sonu. Blob'a yazılınca UTF-8 olur; Türkçe etiketler kaçışsız.
 */
export function serializeChangeJson(doc: ChangeJson): string {
  const lines = (Object.keys(doc) as (keyof ChangeJson)[]).map(
    (key) => `  ${JSON.stringify(key)}: ${BLOCK_FIELDS.has(key) ? block(doc[key]) : inline(doc[key])}`,
  );
  return `{\n${lines.join(',\n')}\n}\n`;
}
