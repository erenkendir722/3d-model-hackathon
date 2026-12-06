// Bindirme fotoğrafı sunucudan (Sahip: Anıl): oturtmada kullanılan görüntünün kendisi, GET /api/jobs/{id}/photos/{slot}.jpg.
// EXIF yönü uygulanmış ve küçültülmüştür, boyutu metadata.cameras'takiyle aynıdır: K'nin dayandığı görüntü olduğu için
// oturma kesindir ve HEIC dahil her biçimde, her tarayıcıda açılır (Chrome HEIC açamıyor). Colab tünelinde de çalışsın
// diye model.glb gibi api.fetchJobFile ile Blob olarak çekilir ve blob: adresine çevrilir. İş başına bir kez çekilir;
// iş değişince ya da oturum kapanınca adresler bırakılır (yüz fotoğrafı tarayıcı belleğinde kalmasın).

import type { Api, JobFile } from '../../api/client';
import type { PhotoSlot } from '../../api/types';

export const OVERLAY_PHOTO_SLOTS: readonly PhotoSlot[] = ['front', 'right45', 'left45', 'right90', 'left90'];

type Fetcher = Pick<Api, 'fetchJobFile'>;

/** Sunucudaki dosya adı (docs/api.md). */
export function overlayPhotoFile(slot: PhotoSlot): string {
  return `photos/${slot}.jpg`;
}

let cachedJob: string | null = null;
const pending = new Map<PhotoSlot, Promise<string | null>>();
const resolved = new Map<PhotoSlot, string | null>();

/** Önbellekteki bütün adresleri bırakır (iş değişti, oturum kapandı ya da sunucudan silindi). */
export function releaseServerPhotos(): void {
  for (const url of resolved.values()) if (url) URL.revokeObjectURL(url);
  pending.clear();
  resolved.clear();
  cachedJob = null;
}

/**
 * Sunucudaki fotoğrafın blob: adresi. Yoksa (404, eski sunucu, ağ hatası, tünelin uyarı sayfası) null: çağıran
 * yükleme önizlemesine döner. Aynı iş ve açı için tek istek; eşzamanlı çağrılar aynı sözü paylaşır.
 */
export function serverPhotoUrl(client: Fetcher, jobId: string, slot: PhotoSlot): Promise<string | null> {
  if (cachedJob !== jobId) {
    releaseServerPhotos();
    cachedJob = jobId;
  }
  const existing = pending.get(slot);
  if (existing) return existing;
  // Yanıt gelmeden önbellek bırakıldıysa adres hiç oluşturulmaz (bırakılmayan adres kalmasın).
  const current = () => cachedJob === jobId && pending.get(slot) === request;
  // `photos/{slot}.jpg` api.md'ye eklenince JobFile tipine de girer (client.ts, Arda); o zamana kadar tip dönüşümü.
  const request: Promise<string | null> = client
    .fetchJobFile(jobId, overlayPhotoFile(slot) as JobFile)
    .then((blob) => {
      if (!current()) return null;
      // Tünel bazen fotoğraf yerine HTML uyarı sayfası döndürür: görüntü olmayan yanıt fotoğraf sayılmaz.
      const url = blob.size > 0 && (blob.type === '' || blob.type.startsWith('image/')) ? URL.createObjectURL(blob) : null;
      resolved.set(slot, url);
      return url;
    })
    .catch(() => {
      if (current()) resolved.set(slot, null);
      return null;
    });
  pending.set(slot, request);
  return request;
}

/** Sonuç biliniyorsa adres ya da null (sunucuda yok); henüz yükleniyorsa ya da istenmediyse undefined. */
export function peekServerPhoto(jobId: string, slot: PhotoSlot): string | null | undefined {
  return cachedJob === jobId ? resolved.get(slot) : undefined;
}

/**
 * Kamerası olan açıların fotoğraflarını birlikte çeker (görünüm değişince bindirme beklemeden gelsin). `onEach` her açı
 * bitince çağrılır: yavaş bir açı ötekilerin gösterilmesini bekletmez.
 */
export function prefetchServerPhotos(
  client: Fetcher,
  jobId: string,
  slots: readonly PhotoSlot[],
  onEach?: () => void,
): Promise<(string | null)[]> {
  return Promise.all(
    slots.map((slot) =>
      serverPhotoUrl(client, jobId, slot).then((url) => {
        onEach?.();
        return url;
      }),
    ),
  );
}

/**
 * Bindirmede hangi adres gösterilir (useOverlayPhotoUrl):
 * - alt görünüm (fotoğrafı yok) ya da o açının kamerası yok → null (bindirme yok);
 * - iş yok (geliştirme) → yükleme önizlemesi;
 * - sunucu fotoğrafı yükleniyor → null (kısa süre); sunucuda var → o; yok → yükleme önizlemesi.
 */
export function chooseOverlayPhoto(input: {
  slot: PhotoSlot | null;
  jobId: string | null;
  cameraSlots: readonly PhotoSlot[];
  preview: string | null;
}): string | null {
  const { slot, jobId, cameraSlots, preview } = input;
  if (!slot) return null;
  if (!jobId) return preview;
  if (!cameraSlots.includes(slot)) return null;
  const server = peekServerPhoto(jobId, slot);
  if (server === undefined) return null;
  return server ?? preview;
}
