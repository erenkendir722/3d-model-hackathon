// Bindirilecek fotoğrafın adresi (Sahip: Anıl). Önce sunucudaki işlenmiş fotoğraf (serverPhoto.ts: HEIC dahil her
// tarayıcıda açılır, kameranın görüntüsünün kendisi); sunucuda yoksa yükleme ekranındaki önizleme (uploadStore, Arda'nın;
// yalnız okunur). Yalnız metadata.cameras'ta kamerası olan açılar çekilir (docs/api.md): sunucu her fotoğrafı istek
// gelince yeniden işler; kamerası olmayan açıda bindirme zaten yok. Bu açılar birden çekilir: görünüm değişince
// bindirme beklemeden gelir.
import { useEffect, useMemo, useReducer } from 'react';
import type { PhotoSlot } from '../../api/types';
import { api } from '../../api/client';
import { useSessionStore } from '../../state/session';
import type { ViewId } from '../../three/cameraPresets';
import { useUploadStore } from '../upload/uploadStore';
import { photoCamerasOf } from './photoCamera';
import { chooseOverlayPhoto, prefetchServerPhotos, releaseServerPhotos } from './serverPhoto';

let watching = false;

/** İş değişince ya da oturum kapanınca (sunucudan silme dahil) sunucu fotoğrafları bellekten bırakılır. */
function watchSession(): void {
  if (watching) return;
  watching = true;
  useSessionStore.subscribe((state, previous) => {
    if (state.jobId !== previous.jobId) releaseServerPhotos();
  });
}

/**
 * Görünümün fotoğrafının adresi. İşte o açının kamerası yoksa (alt görünüm, yüz bulunamayan ya da yüklenmemiş açı,
 * metadata henüz gelmedi) null. Sunucu fotoğrafı yüklenirken kısa bir süre null döner. İş yoksa (geliştirme) önizleme.
 */
export function useOverlayPhotoUrl(view: ViewId): string | null {
  const jobId = useSessionStore((state) => state.jobId);
  const metadata = useSessionStore((state) => state.metadata);
  const slot: PhotoSlot | null = view === 'bottom' ? null : view;
  const preview = useUploadStore((state) => (slot ? (state.slots[slot]?.previewUrl ?? null) : null));
  // Kamerası olan açılar; dizi metadata değişmedikçe aynı kalır.
  const cameraSlots = useMemo(() => photoCamerasOf(metadata).map((camera) => camera.view), [metadata]);
  const [, refresh] = useReducer((n: number) => n + 1, 0);

  useEffect(() => {
    watchSession();
    if (!jobId || cameraSlots.length === 0) return;
    let active = true;
    void prefetchServerPhotos(api, jobId, cameraSlots, () => active && refresh());
    return () => {
      active = false;
    };
  }, [jobId, cameraSlots]);

  return chooseOverlayPhoto({ slot, jobId, cameraSlots, preview });
}
