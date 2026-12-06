// Bindirilecek fotoğrafın adresi: yükleme ekranında seçilen dosyanın önizlemesi (uploadStore, Arda'nın; yalnız
// okunur). Fotoğraf tarayıcıdan çıkmaz. Sayfa yenilenince ya da sunucudan silinince önizleme yoktur: null.
import type { ViewId } from '../../three/cameraPresets';
import { useUploadStore } from '../upload/uploadStore';

/** Görünümün fotoğrafının önizleme adresi; o açıdan fotoğraf yoksa (alt görünüm, yüklenmemiş profil) null. */
export function useOverlayPhotoUrl(view: ViewId): string | null {
  return useUploadStore((state) => (view === 'bottom' ? null : (state.slots[view]?.previewUrl ?? null)));
}
