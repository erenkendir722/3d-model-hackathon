// Pafta dosyaları (F17): PNG ve A4 yatay PDF. Sahip: Arda. Kareleri Anıl'ın renderPaftaViews'i çizer.
// Girdiler görüntüleyiciye verilenlerin aynısı: sunucudaki model, onaylı araç değerleri, metadata'nın vertex_map'i
// ve pivot'u. Ölçümler store'dan (düzenleme ekranı FLAME modelde her zaman ölçer); FLAME değilse tablo boş kalır.
import { api } from '../../api/client';
import { generationSeconds, useSessionStore } from '../../state/session';
import { useEditorStore } from '../../state/store';
import { VIEW_IDS } from '../../three/cameraPresets';
import { renderPaftaViews } from '../../three/offscreenRender';
import { isFlameModel, vertexMapOf } from '../editor/useJobMetadata';
import { drawPafta } from './drawPafta';
import { paftaContent } from './paftaPage';

export type PaftaFormat = 'png' | 'pdf';

export const PAFTA_MIME: Record<PaftaFormat, string> = { png: 'image/png', pdf: 'application/pdf' };

/** Kamera burnun ortasına 0,35 m: burna yakın kadraj (ekrandaki tüm yüz kadrajı 0,6 m). */
const DISTANCE_M = 0.35;
/** Kare çözünürlüğü: sayfadaki karenin (377 px) yaklaşık iki katı; küçültülünce keskin kalır. */
const TILE_PX = 760;
/** A4 yatay, mm. */
const A4 = { width: 297, height: 210 } as const;

const canvasBlob = (canvas: HTMLCanvasElement, type: string, quality?: number) =>
  new Promise<Blob>((resolve, reject) =>
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('Pafta görüntüye çevrilemedi'))), type, quality),
  );

/** Sayfa canvas'ı → A4 yatay PDF (tam sayfa görüntü). jsPDF yalnız gerektiğinde yüklenir. */
export async function paftaPdf(canvas: HTMLCanvasElement, title: string): Promise<Blob> {
  const { jsPDF } = await import('jspdf');
  const pdf = new jsPDF({ orientation: 'landscape', unit: 'mm', format: 'a4', compress: true });
  pdf.setProperties({ title });
  pdf.addImage(canvas.toDataURL('image/jpeg', 0.92), 'JPEG', 0, 0, A4.width, A4.height);
  return pdf.output('blob');
}

/** İndirme anındaki durumla paftayı çizer. Model yoksa, çizim ya da dosya başarısızsa reject eder. */
export async function paftaBlob(jobId: string, format: PaftaFormat): Promise<Blob> {
  const model = api.jobFileUrl(jobId, 'model.glb');
  if (!model) throw new Error('Sunucuda model yok');
  const session = useSessionStore.getState();
  const editor = useEditorStore.getState();
  const metadata = session.metadata;
  const tiles = await renderPaftaViews({
    model,
    values: editor.committed,
    vertexMap: vertexMapOf(metadata),
    pivot: metadata?.pivot ?? null,
    views: VIEW_IDS,
    width: TILE_PX,
    height: TILE_PX,
    distance: DISTANCE_M,
  });
  const content = paftaContent({
    subject: session.subject,
    now: Date.now(),
    views: tiles.map((tile) => tile.view),
    committed: editor.committed,
    measurementRows: isFlameModel(metadata) ? editor.measurementRows : null,
    generationSeconds: generationSeconds(session),
  });
  const canvas = drawPafta(tiles, content);
  return format === 'png' ? canvasBlob(canvas, PAFTA_MIME.png) : paftaPdf(canvas, content.title);
}
