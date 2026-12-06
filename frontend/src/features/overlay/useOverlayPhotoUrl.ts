// Bindirilecek fotoğrafın adresi (Sahip: Anıl). Önce sunucudaki işlenmiş fotoğraf (serverPhoto.ts: HEIC dahil her
// tarayıcıda açılır, kameranın görüntüsünün kendisi); sunucuda yoksa yükleme ekranındaki önizleme (uploadStore, Arda'nın;
// yalnız okunur). İş başlayınca beş açının fotoğrafı birden çekilir: görünüm değişince bindirme beklemeden gelir.
import { useEffect, useReducer } from 'react';
import { api } from '../../api/client';
import { useSessionStore } from '../../state/session';
import type { ViewId } from '../../three/cameraPresets';
import { useUploadStore } from '../upload/uploadStore';
import { OVERLAY_PHOTO_SLOTS, peekServerPhoto, releaseServerPhotos, serverPhotoUrl } from './serverPhoto';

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
 * Görünümün fotoğrafının adresi; o açıdan fotoğraf yoksa (alt görünüm, yüklenmemiş profil) null. Sunucu fotoğrafı
 * yüklenirken kısa bir süre null döner.
 */
export function useOverlayPhotoUrl(view: ViewId): string | null {
  const jobId = useSessionStore((state) => state.jobId);
  const slot = view === 'bottom' ? null : view;
  const preview = useUploadStore((state) => (slot ? (state.slots[slot]?.previewUrl ?? null) : null));
  const [, refresh] = useReducer((n: number) => n + 1, 0);

  useEffect(() => {
    watchSession();
    if (!jobId) return;
    let active = true;
    for (const each of OVERLAY_PHOTO_SLOTS) void serverPhotoUrl(api, jobId, each).then(() => active && refresh());
    return () => {
      active = false;
    };
  }, [jobId]);

  if (!slot) return null;
  if (!jobId) return preview;
  const server = peekServerPhoto(jobId, slot);
  if (server === undefined) return null; // yükleniyor
  return server ?? preview;
}
