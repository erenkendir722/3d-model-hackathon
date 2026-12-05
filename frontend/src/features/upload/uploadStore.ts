// Yükleme ekranı durumu: alan başına dosya + uygunluk kontrolü, üretim ve ilerleme yoklaması. Sahip: Arda.
// Akış asla çökmez: kontrol isteği başarısız olursa fotoğraf "kontrol edilemedi" olarak kullanılabilir kalır.
import { create } from 'zustand';
import { api } from '../../api/client';
import { ApiError } from '../../api/errors';
import type { Issue, PhotoSlot } from '../../api/types';
import { tr } from '../../i18n/tr';
import { useSessionStore } from '../../state/session';
import { downscaleImage } from './downscale';

export type MediaSlot = PhotoSlot | 'video';
export type SlotStatus = 'checking' | 'ok' | 'warning' | 'error' | 'unchecked';

export const REQUIRED_SLOTS: readonly PhotoSlot[] = ['front', 'right45', 'left45'];
export const OPTIONAL_PHOTO_SLOTS: readonly PhotoSlot[] = ['right90', 'left90'];
export const PHOTO_SLOTS: readonly PhotoSlot[] = [...REQUIRED_SLOTS, ...OPTIONAL_PHOTO_SLOTS];

/** Yoklama aralığı (docs/api.md: ~4 Hz). */
export const POLL_MS = 250;
/** Art arda bu kadar yoklama hatasından sonra (≈10 sn) vazgeçilir. */
const MAX_POLL_FAILURES = 40;

export interface SlotEntry {
  /** Kullanıcının seçtiği dosya (önizleme bundan). */
  original: File;
  /** Sunucuya gönderilecek dosya (fotoğraflarda küçültülmüş). */
  file: File;
  previewUrl: string | null;
  status: SlotStatus;
  issues: Issue[];
}

interface UploadState {
  slots: Partial<Record<MediaSlot, SlotEntry>>;
  generating: boolean;
  /** "Oluştur" tıklandığı an (ms); yükleme süresi de hız ölçümüne dahildir. */
  startedAt: number | null;
  /** Üretim başarısız olduysa true; ayrıntı `generateIssues` içinde (boşsa genel bağlantı hatası). */
  generateFailed: boolean;
  generateIssues: Issue[];
  setFile: (slot: MediaSlot, file: File) => Promise<void>;
  removeFile: (slot: MediaSlot) => void;
  /** Sağ ve sol çaprazı (ve profilleri) yer değiştirir; SWAPPED_SIDES önerisi. */
  swapSides: () => Promise<void>;
  /** `force`: kontrol hatalarına rağmen üret (yanlış alarm durumunda kullanıcı devam edebilsin). */
  generate: (force?: boolean) => Promise<void>;
  clear: () => void;
}

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

function objectUrl(file: File): string | null {
  try {
    return URL.createObjectURL(file);
  } catch {
    return null;
  }
}

function revoke(entry: SlotEntry | undefined) {
  if (entry?.previewUrl) URL.revokeObjectURL(entry.previewUrl);
}

export function statusFromIssues(issues: Issue[]): SlotStatus {
  if (issues.some((i) => i.severity === 'error')) return 'error';
  if (issues.length > 0) return 'warning';
  return 'ok';
}

export const missingRequired = (slots: UploadState['slots']): PhotoSlot[] =>
  REQUIRED_SLOTS.filter((slot) => !slots[slot]);

export const hasBlockingErrors = (slots: UploadState['slots']): boolean =>
  Object.values(slots).some((entry) => entry?.status === 'error');

export const isChecking = (slots: UploadState['slots']): boolean =>
  Object.values(slots).some((entry) => entry?.status === 'checking');

const missingPhotoIssue = (): Issue => ({ code: 'MISSING_PHOTO', severity: 'error', message: tr.issues.MISSING_PHOTO });

export const useUploadStore = create<UploadState>()((set, get) => {
  /** Alanın hâlâ aynı dosyayı taşıdığından emin olarak günceller (eski kontrol cevabı yenisini ezmesin). */
  const patchIfCurrent = (slot: MediaSlot, original: File, patch: Partial<SlotEntry>) => {
    const entry = get().slots[slot];
    if (!entry || entry.original !== original) return;
    set({ slots: { ...get().slots, [slot]: { ...entry, ...patch } } });
  };

  const validate = async (slot: PhotoSlot, entry: SlotEntry) => {
    try {
      const result = await api.validatePhoto(entry.file, slot);
      patchIfCurrent(slot, entry.original, { status: statusFromIssues(result.issues), issues: result.issues });
    } catch {
      patchIfCurrent(slot, entry.original, { status: 'unchecked', issues: [] });
    }
  };

  return {
    slots: {},
    generating: false,
    startedAt: null,
    generateFailed: false,
    generateIssues: [],

    setFile: async (slot, original) => {
      revoke(get().slots[slot]);
      const isVideo = slot === 'video';
      const entry: SlotEntry = {
        original,
        file: original,
        previewUrl: objectUrl(original),
        status: isVideo ? 'ok' : 'checking',
        issues: [],
      };
      set({ slots: { ...get().slots, [slot]: entry }, generateFailed: false, generateIssues: [] });
      if (isVideo) return;

      const file = await downscaleImage(original);
      patchIfCurrent(slot, original, { file });
      const current = get().slots[slot];
      if (current && current.original === original) await validate(slot, current);
    },

    removeFile: (slot) => {
      const { [slot]: removed, ...rest } = get().slots;
      revoke(removed);
      set({ slots: rest, generateFailed: false, generateIssues: [] });
    },

    swapSides: async () => {
      const { slots } = get();
      const swapped = { ...slots, right45: slots.left45, left45: slots.right45, right90: slots.left90, left90: slots.right90 };
      for (const slot of PHOTO_SLOTS) if (!swapped[slot]) delete swapped[slot];
      // Açı kontrolü alana bağlı: yer değiştirenleri yeniden kontrol et.
      const moved = (['right45', 'left45', 'right90', 'left90'] as const).filter((s) => swapped[s]);
      for (const s of moved) swapped[s] = { ...swapped[s]!, status: 'checking', issues: [] };
      set({ slots: swapped });
      await Promise.all(moved.map((s) => validate(s, get().slots[s]!)));
    },

    generate: async (force = false) => {
      const { slots, generating } = get();
      if (generating) return;
      if (missingRequired(slots).length > 0) {
        set({ generateFailed: true, generateIssues: [missingPhotoIssue()] });
        return;
      }
      if (!force && hasBlockingErrors(slots)) return;

      const startedAt = Date.now();
      set({ generating: true, startedAt, generateFailed: false, generateIssues: [] });
      const session = useSessionStore.getState;
      try {
        const photos: Partial<Record<PhotoSlot, File>> = {};
        for (const slot of PHOTO_SLOTS) {
          const entry = slots[slot];
          if (entry) photos[slot] = entry.file;
        }
        const { job_id } = await api.reconstruct({ photos, video: slots.video?.file ?? null });
        session().startJob(job_id, startedAt);

        let failures = 0;
        while (session().jobId === job_id) {
          try {
            const job = await api.getJob(job_id);
            failures = 0;
            session().updateJob(job);
            if (job.status === 'done') break;
            if (job.status === 'error') {
              set({ generateFailed: true, generateIssues: job.error ? [job.error] : [] });
              break;
            }
          } catch (error) {
            failures += 1;
            if (failures >= MAX_POLL_FAILURES) throw error;
          }
          await sleep(POLL_MS);
        }
      } catch (error) {
        set({ generateFailed: true, generateIssues: error instanceof ApiError ? error.issues : [] });
      } finally {
        set({ generating: false });
      }
    },

    clear: () => {
      Object.values(get().slots).forEach(revoke);
      set({ slots: {}, generating: false, startedAt: null, generateFailed: false, generateIssues: [] });
    },
  };
});
