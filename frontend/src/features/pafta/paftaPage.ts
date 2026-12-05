// Pafta (F17) sayfası: yerleşim ve içerik. Sahip: Arda. Kareleri Anıl'ın renderPaftaViews'i (three/offscreenRender) çizer.
// Saf fonksiyonlar (DOM yok): vitest ile node ortamında test edilir. Çizim drawPafta.ts'te, dosyalar pafta.ts'te.
// Sayfa A4 yatay: üstte başlık, kişi kodu ve tarih; ortada 6 görünüm (her sütunda ÖNCESİ üstte, SONRASI altta);
// altta solda değişiklikler, sağda ölçümler; en altta model dosyası ve üretim süresi.
import { TOOLS, formatToolValue } from '../../config/tools';
import { tr } from '../../i18n/tr';
import type { ToolValues } from '../../state/store';
import type { ViewId } from '../../three/cameraPresets';
import { exportFileName, toolChanges } from '../export/changeJson';
import { formatMeasurement, type MeasurementRow } from '../measure/measurements';

/** A4 yatay (297 × 210 mm) oranında, yaklaşık 212 dpi. */
export const PAGE = { width: 2480, height: 1754 } as const;
const MARGIN = 64;
const GAP = 18;
const HEADER_HEIGHT = 100;
const COLUMN_LABEL_HEIGHT = 44;
const TABLE_GAP = 64;
const FOOTER_HEIGHT = 40;
/** Değişiklik tablosunun içerik genişliğindeki payı; kalanı ölçümler. */
const CHANGES_SHARE = 0.38;

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface PaftaLayout {
  header: Rect;
  /** Görünüm adları, sütun başına. */
  columnLabels: Rect[];
  before: Rect[];
  after: Rect[];
  changes: Rect;
  measurements: Rect;
  footer: Rect;
}

/** Sayfa yerleşimi: kareler kare, sütunlar içerik genişliğini tam doldurur. */
export function paftaLayout(columns: number): PaftaLayout {
  const contentWidth = PAGE.width - 2 * MARGIN;
  const tile = Math.floor((contentWidth - (columns - 1) * GAP) / columns);
  const header: Rect = { x: MARGIN, y: MARGIN, width: contentWidth, height: HEADER_HEIGHT };
  const labelY = header.y + header.height + GAP;
  const beforeY = labelY + COLUMN_LABEL_HEIGHT;
  const afterY = beforeY + tile + GAP;
  const xs = Array.from({ length: columns }, (_, i) => MARGIN + i * (tile + GAP));
  const footer: Rect = { x: MARGIN, y: PAGE.height - MARGIN - FOOTER_HEIGHT, width: contentWidth, height: FOOTER_HEIGHT };
  const tablesY = afterY + tile + 2 * GAP + 12;
  const tablesHeight = footer.y - GAP - tablesY;
  const changesWidth = Math.round((contentWidth - TABLE_GAP) * CHANGES_SHARE);
  return {
    header,
    columnLabels: xs.map((x) => ({ x, y: labelY, width: tile, height: COLUMN_LABEL_HEIGHT })),
    before: xs.map((x) => ({ x, y: beforeY, width: tile, height: tile })),
    after: xs.map((x) => ({ x, y: afterY, width: tile, height: tile })),
    changes: { x: MARGIN, y: tablesY, width: changesWidth, height: tablesHeight },
    measurements: {
      x: MARGIN + changesWidth + TABLE_GAP,
      y: tablesY,
      width: contentWidth - changesWidth - TABLE_GAP,
      height: tablesHeight,
    },
    footer,
  };
}

export interface PaftaChangeRow {
  label: string;
  value: string;
}

export interface PaftaMeasurementRow {
  name: string;
  before: string;
  after: string;
  delta: string;
}

export interface PaftaContent {
  title: string;
  /** "kisi1 · 6 Aralık 2026 01:12" */
  subtitle: string;
  /** Sütun başlıkları: görünüm adları, karelerin sırasıyla. */
  columns: string[];
  changes: PaftaChangeRow[];
  /** Ölçüm satırları; model FLAME değilse ya da ölçülemediyse null (yerine tr.measure.unavailable yazılır). */
  measurements: PaftaMeasurementRow[] | null;
  footer: string;
}

export interface PaftaContentInput {
  subject: string;
  /** Sayfanın oluşturulduğu an (ms). */
  now: number;
  views: readonly ViewId[];
  committed: ToolValues;
  /** store.measurementRows; model FLAME değilse null verilir. */
  measurementRows: readonly MeasurementRow[] | null;
  generationSeconds: number | null;
}

/** Tarih Türkiye saatiyle, makinenin saat diliminden bağımsız: "6 Aralık 2026 01:12". */
const dateFormat = new Intl.DateTimeFormat('tr-TR', {
  day: 'numeric',
  month: 'long',
  year: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
  timeZone: 'Europe/Istanbul',
});

const NONE = '—';

const measurementRow = (row: MeasurementRow): PaftaMeasurementRow => ({
  name: tr.measure.names[row.id],
  before: row.before === null ? NONE : formatMeasurement(row.before, row.unit),
  after: row.after === null ? NONE : formatMeasurement(row.after, row.unit),
  delta: row.delta === null ? NONE : formatMeasurement(row.delta, row.unit, true),
});

/** Sayfadaki metinler: değişiklikler değişiklik JSON'uyla aynı (sıfır olmayan araçlar, TOOL_IDS sırasıyla). */
export function paftaContent(input: PaftaContentInput): PaftaContent {
  const rows = input.measurementRows;
  return {
    title: `${tr.app.title}: ${tr.pafta.title}`,
    subtitle: `${input.subject} · ${dateFormat.format(input.now)}`,
    columns: input.views.map((view) => tr.viewer.views[view]),
    changes: toolChanges(input.committed).map((change) => ({
      label: change.label,
      value: formatToolValue(TOOLS[change.tool], change.value),
    })),
    measurements: rows && rows.length > 0 ? rows.map(measurementRow) : null,
    footer: tr.pafta.footer(
      exportFileName(input.subject, 'originalGlb'),
      input.generationSeconds === null ? null : tr.common.seconds(input.generationSeconds),
    ),
  };
}
