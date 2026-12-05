// Düzenleyici durumu: araç değerleri + geri al / ileri al / sıfırla (F11). Sahip: Arda.
import { create } from 'zustand';
import { TOOL_IDS, TOOLS, type ToolId } from '../config/tools';
import { sliderRange, type ValueRange } from '../features/editor/sliderMath';
import type { MeasurementRow } from '../features/measure/measurements';

export type ToolValues = Record<ToolId, number>;

export function zeroValues(): ToolValues {
  return Object.fromEntries(TOOL_IDS.map((id) => [id, 0])) as ToolValues;
}

/**
 * Deformasyon motorunun bu model için bildirdikleri (HeadViewer onDeformer → deformer.limits, deformer.tools).
 * `limits`: araç aralığından dar geçerli aralıklar (ör. kemer en çok kendi yüksekliği kadar azalır).
 * `tools`: bu modelde çalışan araçlar; listede olmayanlar pasiftir.
 */
export interface ToolConstraints {
  limits: Readonly<Partial<Record<ToolId, Partial<ValueRange>>>>;
  tools: readonly ToolId[];
}

export type ToolRanges = Record<ToolId, ValueRange>;
export type ToolAvailability = Record<ToolId, boolean>;

function rangesFor(constraints: ToolConstraints | null): ToolRanges {
  return Object.fromEntries(TOOL_IDS.map((id) => [id, sliderRange(TOOLS[id], constraints?.limits[id])])) as ToolRanges;
}

function availabilityFor(constraints: ToolConstraints | null, ranges: ToolRanges): ToolAvailability {
  return Object.fromEntries(
    TOOL_IDS.map((id) => [
      id,
      (constraints === null || constraints.tools.includes(id)) && ranges[id].min < ranges[id].max,
    ]),
  ) as ToolAvailability;
}

/** Değeri geçerli aralığa kırpar; pasif araç 0 olur. Değişiklik JSON'una uygulanmayan değer yazılmasın. */
function fitValue(value: number, range: ValueRange, available: boolean): number {
  if (!available || !Number.isFinite(value)) return 0;
  return Math.min(range.max, Math.max(range.min, value));
}

function fitValues(values: ToolValues, ranges: ToolRanges, available: ToolAvailability): ToolValues {
  return Object.fromEntries(TOOL_IDS.map((id) => [id, fitValue(values[id], ranges[id], available[id])])) as ToolValues;
}

/**
 * Değişiklik kaydı: değişiklik JSON'undaki history[] (docs/change_json_schema.md). `t` = an (ms).
 * Onaylı her geçişte (commit, geri al, ileri al) değişen her araç için bir kayıt yazılır.
 * Sıfırlama tek kayıttır: `from` sıfırlanan araçların eski değerleri, `to` aynı araçlar için 0.
 */
export type ChangeLogEntry =
  | { t: number; tool: ToolId; from: number; to: number }
  | { t: number; tool: 'reset'; from: Partial<ToolValues>; to: Partial<ToolValues> };

/** `from` → `to` geçişinde değişen her araç için bir kayıt (TOOL_IDS sırasıyla). */
function transitions(from: ToolValues, to: ToolValues, t: number): ChangeLogEntry[] {
  return TOOL_IDS.filter((id) => from[id] !== to[id]).map((id) => ({ t, tool: id, from: from[id], to: to[id] }));
}

function resetEntry(from: ToolValues, t: number): ChangeLogEntry {
  const changed = TOOL_IDS.filter((id) => from[id] !== 0);
  return {
    t,
    tool: 'reset',
    from: Object.fromEntries(changed.map((id) => [id, from[id]])) as Partial<ToolValues>,
    to: Object.fromEntries(changed.map((id) => [id, 0])) as Partial<ToolValues>,
  };
}

function sameValues(a: ToolValues, b: ToolValues): boolean {
  return TOOL_IDS.every((id) => a[id] === b[id]);
}

const HISTORY_LIMIT = 200;

type HistoryView = Pick<EditorState, 'values' | 'committed' | 'past' | 'future'>;

/** Geri al düğmesi: geçmiş var ya da onaylanmamış (sürüklenen) bir değişiklik var. */
export const canUndo = (s: HistoryView): boolean => s.past.length > 0 || !sameValues(s.values, s.committed);
export const canRedo = (s: HistoryView): boolean => s.future.length > 0;
/** Hiçbir araç kullanılmamış (Sıfırla düğmesi kapalı). */
export const isPristine = (s: Pick<EditorState, 'values' | 'committed'>): boolean => {
  const zero = zeroValues();
  return sameValues(s.values, zero) && sameValues(s.committed, zero);
};

interface EditorState {
  /** Canlı değerler (kaydırıcı sürüklenirken). Deformasyon bunu kullanır. Hep `ranges` içinde kalır. */
  values: ToolValues;
  /** Son onaylanan durum; geri al / ileri al bunun üzerinden çalışır. */
  committed: ToolValues;
  past: ToolValues[];
  future: ToolValues[];
  /** Zaman damgalı değişiklik kaydı; yeni iş başlayınca (startJob → resetEditor) temizlenir. */
  changeLog: ChangeLogEntry[];
  /** Kaydırıcı aralıkları: araç aralığı, motor bildirdiyse bu burna göre daraltılmış (adıma oturur). */
  ranges: ToolRanges;
  /** Bu modelde çalışan araçlar. Motor bildirmeden önce hepsi açık. */
  available: ToolAvailability;
  /**
   * Son ölçüm satırları (F15): görüntüleyicinin onMeasure'ı yazar, değişiklik JSON'u okur. Model FLAME değilse
   * ya da burun noktaları bulunamadıysa hiç dolmaz (null).
   */
  measurementRows: readonly MeasurementRow[] | null;
  /** Değer aralığa kırpılır; pasif araçta yok sayılır. */
  setValue: (id: ToolId, value: number) => void;
  /**
   * Motor kuruldu (ya da kaldırıldı: null → varsayılan aralıklar). Mevcut değerler ve geçmiş yeni aralığa kırpılır;
   * onaylı bir değer değiştiyse bu da kayda yazılır (kayıt son durumla tutarlı kalsın).
   */
  setConstraints: (constraints: ToolConstraints | null) => void;
  /**
   * null yok sayılır: görüntüleyici ekrandan kalkarken de null bildirir, ama dışa aktarma her ekrandan açılır.
   * Satırlar yeni işte (store sıfırlanınca) temizlenir.
   */
  setMeasurementRows: (rows: readonly MeasurementRow[] | null) => void;
  /** Kaydırıcı bırakılınca çağır (Mantine Slider onChangeEnd). */
  commit: () => void;
  undo: () => void;
  redo: () => void;
  /** Tüm araçları sıfırlar; geri alınabilir. */
  reset: () => void;
}

export const useEditorStore = create<EditorState>()((set, get) => ({
  values: zeroValues(),
  committed: zeroValues(),
  past: [],
  future: [],
  changeLog: [],
  ranges: rangesFor(null),
  available: availabilityFor(null, rangesFor(null)),
  measurementRows: null,

  setMeasurementRows: (rows) => {
    if (rows) set({ measurementRows: rows });
  },

  setValue: (id, value) =>
    set((state) => {
      if (!state.available[id]) return {};
      return { values: { ...state.values, [id]: fitValue(value, state.ranges[id], true) } };
    }),

  setConstraints: (constraints) => {
    const { values, committed, past, future, changeLog } = get();
    const ranges = rangesFor(constraints);
    const available = availabilityFor(constraints, ranges);
    const fit = (v: ToolValues) => fitValues(v, ranges, available);
    const nextCommitted = fit(committed);
    set({
      ranges,
      available,
      values: fit(values),
      committed: nextCommitted,
      past: past.map(fit),
      future: future.map(fit),
      changeLog: [...changeLog, ...transitions(committed, nextCommitted, Date.now())],
    });
  },

  commit: () => {
    const { values, committed, past, changeLog } = get();
    if (sameValues(values, committed)) return;
    set({
      committed: values,
      past: [...past, committed].slice(-HISTORY_LIMIT),
      future: [],
      changeLog: [...changeLog, ...transitions(committed, values, Date.now())],
    });
  },

  undo: () => {
    const { past, committed, future, changeLog } = get();
    if (past.length === 0) {
      // Yalnız onaylanmamış sürükleme geri alınır; onaylı durum değişmediği için kayda girmez.
      set({ values: committed });
      return;
    }
    const previous = past[past.length - 1];
    set({
      values: previous,
      committed: previous,
      past: past.slice(0, -1),
      future: [committed, ...future],
      changeLog: [...changeLog, ...transitions(committed, previous, Date.now())],
    });
  },

  redo: () => {
    const { past, committed, future, changeLog } = get();
    if (future.length === 0) return;
    const [next, ...rest] = future;
    set({
      values: next,
      committed: next,
      past: [...past, committed],
      future: rest,
      changeLog: [...changeLog, ...transitions(committed, next, Date.now())],
    });
  },

  reset: () => {
    const { committed, past, changeLog } = get();
    const zero = zeroValues();
    if (sameValues(committed, zero)) {
      set({ values: zero });
      return;
    }
    set({
      values: zero,
      committed: zero,
      past: [...past, committed].slice(-HISTORY_LIMIT),
      future: [],
      changeLog: [...changeLog, resetEntry(committed, Date.now())],
    });
  },
}));
