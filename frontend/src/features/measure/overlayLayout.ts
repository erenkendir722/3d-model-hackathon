// Ölçüm katmanının ekran hesapları (F15): hangi görünümde olunduğu ve etiketlerin çakışmadan yerleşimi. Sahip: Anıl.
// Saf fonksiyonlar; MeasureOverlay her karede çağırır, testler doğrudan sınar.

import type { MeasurementView } from './measurements';

/** Kamera bir görünümün yönüne 30°'den yakınsa o görünümün ölçümleri çizilir (alt görünüm −65°: 25° uzakta). */
const VIEW_COS = Math.cos(Math.PI / 6);
const LABEL_GAP_PX = 3;

/** Kameranın hedefe göre yönünden (hedef → kamera) görünüm; ara açıda null. */
export function classifyView(dx: number, dy: number, dz: number): MeasurementView | null {
  const length = Math.hypot(dx, dy, dz);
  if (length === 0) return null;
  const front = dz / length;
  const profile = Math.abs(dx) / length;
  const bottom = -dy / length;
  const best = Math.max(front, profile, bottom);
  if (best < VIEW_COS) return null;
  if (best === front) return 'front';
  return best === profile ? 'profile' : 'bottom';
}

/** Etiket kutusu, ekran pikseli; x ve y kutunun ortası. */
export interface LabelBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

function overlaps(a: LabelBox, b: LabelBox, gap: number): boolean {
  return (
    Math.abs(a.x - b.x) * 2 < a.width + b.width + 2 * gap && Math.abs(a.y - b.y) * 2 < a.height + b.height + 2 * gap
  );
}

/**
 * Etiketleri üstten alta yerleştirir: yerleşmiş bir etiketle çakışan etiket onun hemen altına kayar. Yalnız aşağı
 * kaydığından etiketlerin dikey sırası çizgilerinkiyle aynı kalır (ön görünümde uç etiketi kanat etiketinin üstünde).
 * Sonuç girdiyle aynı sıradadır.
 */
export function placeLabels(boxes: readonly LabelBox[], gap = LABEL_GAP_PX): LabelBox[] {
  const order = boxes.map((_, k) => k).sort((a, b) => boxes[a].y - boxes[b].y);
  const placed: LabelBox[] = [];
  const result: LabelBox[] = new Array<LabelBox>(boxes.length);
  for (const k of order) {
    const next = { ...boxes[k] };
    // Her kaydırma, yerleşmiş bir etiketin altına iner: en çok yerleşmiş etiket sayısı kadar kayar.
    for (let attempt = 0; attempt <= placed.length; attempt++) {
      const hit = placed.find((other) => overlaps(next, other, gap));
      if (!hit) break;
      next.y = hit.y + (hit.height + next.height) / 2 + gap;
    }
    placed.push(next);
    result[k] = next;
  }
  return result;
}
