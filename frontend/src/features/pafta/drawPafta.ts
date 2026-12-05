// Pafta çizimi (F17): kareler ve metinler tek bir 2D canvas'a, paftaPage.ts'teki yerleşimle. Sahip: Arda.
// Metin canvas'a çizilir; PDF'e görüntü olarak girer (jsPDF'in yerleşik yazı tipleri ğ, ş, ı'yı basamaz).
import { tr } from '../../i18n/tr';
import { PAGE, paftaLayout, type PaftaContent, type Rect } from './paftaPage';

export interface PaftaImages {
  before: CanvasImageSource;
  after: CanvasImageSource;
}

const FONT_FAMILY = 'Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
const INK = '#1a1b1e';
const MUTED = '#6b7280';
const LINE = '#dee2e6';
const BADGE = 'rgba(33, 37, 41, 0.85)';
const ROW_HEIGHT = 40;
const HEADING_HEIGHT = 50;

const font = (size: number, weight = 400) => `${weight} ${size}px ${FONT_FAMILY}`;

/** Sığmayan metin "…" ile kısaltılır. */
function fit(ctx: CanvasRenderingContext2D, text: string, maxWidth: number): string {
  if (ctx.measureText(text).width <= maxWidth) return text;
  let shown = text;
  while (shown.length > 1 && ctx.measureText(`${shown}…`).width > maxWidth) shown = shown.slice(0, -1);
  return `${shown}…`;
}

function text(
  ctx: CanvasRenderingContext2D,
  value: string,
  x: number,
  y: number,
  options: { size: number; weight?: number; color?: string; align?: CanvasTextAlign; maxWidth?: number },
): void {
  ctx.font = font(options.size, options.weight);
  ctx.fillStyle = options.color ?? INK;
  ctx.textAlign = options.align ?? 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(options.maxWidth ? fit(ctx, value, options.maxWidth) : value, x, y);
}

function line(ctx: CanvasRenderingContext2D, x0: number, y: number, x1: number, width = 2): void {
  ctx.strokeStyle = LINE;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x0, y);
  ctx.lineTo(x1, y);
  ctx.stroke();
}

/** Karenin sol üst köşesindeki "ÖNCESİ" / "SONRASI" etiketi (arayüzdeki rozetler gibi). */
function badge(ctx: CanvasRenderingContext2D, label: string, rect: Rect): void {
  ctx.font = font(22, 700);
  const width = ctx.measureText(label).width + 28;
  const height = 38;
  const x = rect.x + 14;
  const y = rect.y + 14;
  ctx.fillStyle = BADGE;
  ctx.beginPath();
  if (typeof ctx.roundRect === 'function') ctx.roundRect(x, y, width, height, height / 2);
  else ctx.rect(x, y, width, height);
  ctx.fill();
  text(ctx, label, x + 14, y + height / 2 + 1, { size: 22, weight: 700, color: '#ffffff' });
}

function tile(ctx: CanvasRenderingContext2D, image: CanvasImageSource, rect: Rect, label: string): void {
  ctx.drawImage(image, rect.x, rect.y, rect.width, rect.height);
  ctx.strokeStyle = LINE;
  ctx.lineWidth = 2;
  ctx.strokeRect(rect.x + 1, rect.y + 1, rect.width - 2, rect.height - 2);
  badge(ctx, label, rect);
}

function heading(ctx: CanvasRenderingContext2D, label: string, rect: Rect): number {
  text(ctx, label, rect.x, rect.y + 20, { size: 34, weight: 700 });
  return rect.y + HEADING_HEIGHT;
}

function drawChanges(ctx: CanvasRenderingContext2D, content: PaftaContent, rect: Rect): void {
  let y = heading(ctx, tr.pafta.changes, rect);
  if (content.changes.length === 0) {
    text(ctx, tr.pafta.noChanges, rect.x, y + ROW_HEIGHT / 2, { size: 27, color: MUTED });
    return;
  }
  for (const change of content.changes) {
    text(ctx, change.value, rect.x + rect.width, y + ROW_HEIGHT / 2, { size: 27, weight: 600, align: 'right' });
    text(ctx, change.label, rect.x, y + ROW_HEIGHT / 2, { size: 27, maxWidth: rect.width * 0.68 });
    y += ROW_HEIGHT;
    line(ctx, rect.x, y, rect.x + rect.width, 1);
  }
}

function drawMeasurements(ctx: CanvasRenderingContext2D, content: PaftaContent, rect: Rect): void {
  let y = heading(ctx, tr.pafta.measurements, rect);
  if (content.measurements === null) {
    text(ctx, tr.measure.unavailable, rect.x, y + ROW_HEIGHT / 2, { size: 27, color: MUTED });
    return;
  }
  // Sayı sütunları sağa yaslı: öncesi, sonrası, fark.
  const right = [0.62, 0.81, 1].map((share) => rect.x + rect.width * share);
  const columns = tr.measure.columns;
  text(ctx, columns.name, rect.x, y + ROW_HEIGHT / 2, { size: 24, weight: 700, color: MUTED });
  [columns.before, columns.after, columns.delta].forEach((label, i) =>
    text(ctx, label, right[i], y + ROW_HEIGHT / 2, { size: 24, weight: 700, color: MUTED, align: 'right' }),
  );
  y += ROW_HEIGHT;
  line(ctx, rect.x, y, rect.x + rect.width);
  for (const row of content.measurements) {
    const mid = y + ROW_HEIGHT / 2;
    text(ctx, row.name, rect.x, mid, { size: 27, maxWidth: rect.width * 0.44 });
    text(ctx, row.before, right[0], mid, { size: 27, align: 'right' });
    text(ctx, row.after, right[1], mid, { size: 27, align: 'right' });
    text(ctx, row.delta, right[2], mid, { size: 27, weight: 600, align: 'right' });
    y += ROW_HEIGHT;
    line(ctx, rect.x, y, rect.x + rect.width, 1);
  }
}

/** Paftayı çizer: kareler `images` sırasıyla (= content.columns). Canvas verilmezse yenisi oluşturulur. */
export function drawPafta(
  images: readonly PaftaImages[],
  content: PaftaContent,
  canvas: HTMLCanvasElement = document.createElement('canvas'),
): HTMLCanvasElement {
  canvas.width = PAGE.width;
  canvas.height = PAGE.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas kurulamadı');
  const layout = paftaLayout(images.length);

  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, PAGE.width, PAGE.height);

  const { header } = layout;
  text(ctx, content.title, header.x, header.y + 40, { size: 52, weight: 700, maxWidth: header.width * 0.62 });
  text(ctx, content.subtitle, header.x + header.width, header.y + 40, { size: 32, color: MUTED, align: 'right' });
  line(ctx, header.x, header.y + header.height - 10, header.x + header.width);

  images.forEach((image, i) => {
    const label = layout.columnLabels[i];
    text(ctx, content.columns[i] ?? '', label.x + label.width / 2, label.y + label.height / 2, {
      size: 30,
      weight: 700,
      align: 'center',
      maxWidth: label.width,
    });
    tile(ctx, image.before, layout.before[i], tr.common.before);
    tile(ctx, image.after, layout.after[i], tr.common.after);
  });

  drawChanges(ctx, content, layout.changes);
  drawMeasurements(ctx, content, layout.measurements);

  const { footer } = layout;
  line(ctx, footer.x, footer.y, footer.x + footer.width, 1);
  text(ctx, content.footer, footer.x, footer.y + footer.height / 2 + 6, { size: 24, color: MUTED });
  text(ctx, tr.app.title, footer.x + footer.width, footer.y + footer.height / 2 + 6, {
    size: 24,
    color: MUTED,
    align: 'right',
  });
  return canvas;
}
