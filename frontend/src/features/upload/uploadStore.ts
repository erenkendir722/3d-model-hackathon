// Yükleme ekranı durumu: alan başına dosya + uygunluk kontrolü, üretim ve ilerleme yoklaması. Sahip: Arda.
// Akış asla çökmez: kontrol isteği başarısız olursa fotoğraf "kontrol edilemedi" olarak kullanılabilir kalır.
import { create } from 'zustand';
import { api } from '../../api/client';
import { ApiError } from '../../api/errors';
import type { Issue, PhotoSlot } from '../../api/types';
import { tr } from '../../i18n/tr';
import { useSessionStore } from '../../state/session';
import { isVideoFile, moveEntry, planBulkAssignment, type BulkItem } from './bulkAssign';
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
/**
 * "Oluştur"dan bu yana üst süre sınırı: 15 dk. Yarışma sınırı 10 dk; arayüz sınırdan önce vazgeçmesin.
 * Aşılırsa yoklama bırakılır. Asılı kalan istek de bu anda kesilir (fetch'in kendi zaman aşımı yok).
 */
export const MAX_GENERATE_MS = 900_000;

class GenerateTimeout extends Error {}

/** `promise`, `deadline` anına (Date.now, ms) kadar bitmezse GenerateTimeout ile reddedilir. */
function beforeDeadline<T>(promise: Promise<T>, deadline: number): Promise<T> {
  const remaining = deadline - Date.now();
  if (remaining <= 0) return Promise.reject(new GenerateTimeout());
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new GenerateTimeout()), remaining);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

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
  /** Üretim MAX_GENERATE_MS içinde bitmedi; yoklama bırakıldı (`generateFailed` da true). */
  generateTimedOut: boolean;
  /** Bu ekranın başlattığı son iş. Süre dolunca "Beklemeye devam et" bunu yoklar; yükleme sürerken dolduysa null. */
  waitingJobId: string | null;
  /** Toplu bırakma: açılar tanınırken true. */
  bulkChecking: boolean;
  /** Toplu bırakmada yer kalmayan dosyaların adları. */
  bulkLeftovers: string[];
  setFile: (slot: MediaSlot, file: File) => Promise<void>;
  /** Toplu bırakma: video video alanına; fotoğraf tanınan açıya, tanınmazsa sıradaki boş alana (bulkAssign.ts). */
  addFiles: (files: File[]) => Promise<void>;
  /** Kartın "Taşı" menüsü: hedef doluysa yer değiştirir; taşınanlar yeni alana göre yeniden kontrol edilir. */
  moveFile: (from: PhotoSlot, to: PhotoSlot) => Promise<void>;
  removeFile: (slot: MediaSlot) => void;
  /** Sağ ve sol çaprazı (ve profilleri) yer değiştirir; SWAPPED_SIDES önerisi. */
  swapSides: () => Promise<void>;
  /** Uyar ama kilitleme: yalnız eksik zorunlu fotoğraf ya da okunamayan dosya üretimi engeller. */
  generate: () => Promise<void>;
  /** Süre dolduktan sonra aynı işi yeni bir MAX_GENERATE_MS boyunca yoklar; yeni iş açmaz. */
  keepWaiting: () => Promise<void>;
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

/**
 * Okunamayan dosya (UNSUPPORTED_FILE) var mı: "Oluştur"u yalnız bu ve eksik zorunlu fotoğraf kilitler.
 * Fotoğraf kontrollerinin hepsi uyarıdır; üretimi durdurmaz (docs/api.md, uyar ama kilitleme).
 */
export const hasUnreadableFile = (slots: UploadState['slots']): boolean =>
  Object.values(slots).some((entry) => entry?.issues.some((issue) => issue.code === 'UNSUPPORTED_FILE'));

export const isChecking = (slots: UploadState['slots']): boolean =>
  Object.values(slots).some((entry) => entry?.status === 'checking');

const missingPhotoIssue = (): Issue => ({ code: 'MISSING_PHOTO', severity: 'error', message: tr.issues.MISSING_PHOTO });

export const useUploadStore = create<UploadState>()((set, get) => {
  /** İş bitene, hata verene ya da `deadline` gelene kadar yoklar (süre dolarsa GenerateTimeout fırlatır). */
  const pollJob = async (jobId: string, deadline: number) => {
    const session = useSessionStore.getState;
    let failures = 0;
    while (session().jobId === jobId) {
      try {
        const job = await beforeDeadline(api.getJob(jobId), deadline);
        failures = 0;
        session().updateJob(job);
        if (job.status === 'done') return;
        if (job.status === 'error') {
          set({ generateFailed: true, generateIssues: job.error ? [job.error] : [] });
          return;
        }
      } catch (error) {
        if (error instanceof GenerateTimeout) throw error;
        failures += 1;
        if (failures >= MAX_POLL_FAILURES) throw error;
      }
      await sleep(POLL_MS);
    }
  };

  const fail = (error: unknown) => {
    if (error instanceof GenerateTimeout) {
      set({ generateFailed: true, generateIssues: [], generateTimedOut: true });
    } else {
      set({ generateFailed: true, generateIssues: error instanceof ApiError ? error.issues : [] });
    }
  };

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

  /**
   * Dosyayı alana koyar. `prepared.file`: önceden küçültülmüş dosya; `prepared.issues`: bu alan için
   * bilinen kontrol sonucu (toplu bırakmada tanınan açı) — verilirse yeniden kontrol edilmez.
   */
  const place = async (slot: MediaSlot, original: File, prepared?: { file: File; issues?: Issue[] }) => {
    revoke(get().slots[slot]);
    const isVideo = slot === 'video';
    const known = isVideo ? [] : prepared?.issues;
    const entry: SlotEntry = {
      original,
      file: prepared?.file ?? original,
      previewUrl: objectUrl(original),
      status: isVideo ? 'ok' : known ? statusFromIssues(known) : 'checking',
      issues: known ?? [],
    };
    set({ slots: { ...get().slots, [slot]: entry }, generateFailed: false, generateIssues: [], generateTimedOut: false });
    if (isVideo || known) return;

    if (!prepared) patchIfCurrent(slot, original, { file: await downscaleImage(original) });
    const current = get().slots[slot];
    if (current && current.original === original) await validate(slot, current);
  };

  return {
    slots: {},
    generating: false,
    startedAt: null,
    generateFailed: false,
    generateIssues: [],
    generateTimedOut: false,
    waitingJobId: null,
    bulkChecking: false,
    bulkLeftovers: [],

    setFile: (slot, original) => place(slot, original),

    addFiles: async (files) => {
      if (files.length === 0 || get().generating || get().bulkChecking) return;
      set({ bulkChecking: true, bulkLeftovers: [] });
      try {
        // Açı tahmini küçültülmüş dosyayla yapılır (gönderilecek dosya da bu); istek düşerse açı "tanınmadı" sayılır.
        const prepared = await Promise.all(
          files.map(async (original) => {
            if (isVideoFile(original)) return { original, file: original, kind: 'video' as const, result: null };
            const file = await downscaleImage(original);
            const result = await api.validatePhoto(file).catch(() => null);
            return { original, file, kind: 'photo' as const, result };
          }),
        );
        const items: BulkItem<(typeof prepared)[number]>[] = prepared.map((p) => ({
          item: p,
          kind: p.kind,
          detectedView: p.result?.detected_view ?? null,
        }));
        const occupied = new Set(Object.keys(get().slots) as MediaSlot[]);
        const plan = planBulkAssignment(items, occupied);
        set({ bulkLeftovers: plan.leftovers.map((p) => p.original.name) });
        await Promise.all(
          plan.assignments.map(({ slot, item, via }) =>
            place(slot, item.original, { file: item.file, issues: via === 'detected' ? item.result?.issues : undefined }),
          ),
        );
      } finally {
        set({ bulkChecking: false });
      }
    },

    moveFile: async (from, to) => {
      const { slots } = get();
      const next = moveEntry(slots, from, to);
      if (next === slots) return;
      // Açı kontrolü alana bağlı: taşınanları yeni alanlarına göre yeniden kontrol et.
      const moved = [from, to].filter((slot) => next[slot]);
      for (const slot of moved) next[slot] = { ...next[slot]!, status: 'checking', issues: [] };
      set({ slots: next, generateFailed: false, generateIssues: [], generateTimedOut: false });
      await Promise.all(moved.map((slot) => validate(slot, get().slots[slot]!)));
    },

    removeFile: (slot) => {
      const { [slot]: removed, ...rest } = get().slots;
      revoke(removed);
      set({ slots: rest, generateFailed: false, generateIssues: [], generateTimedOut: false });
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

    generate: async () => {
      const { slots, generating } = get();
      if (generating) return;
      if (missingRequired(slots).length > 0) {
        set({ generateFailed: true, generateIssues: [missingPhotoIssue()], generateTimedOut: false });
        return;
      }
      if (hasUnreadableFile(slots)) return;

      const startedAt = Date.now();
      const deadline = startedAt + MAX_GENERATE_MS;
      set({
        generating: true,
        startedAt,
        generateFailed: false,
        generateIssues: [],
        generateTimedOut: false,
        waitingJobId: null,
      });
      try {
        const photos: Partial<Record<PhotoSlot, File>> = {};
        for (const slot of PHOTO_SLOTS) {
          const entry = slots[slot];
          if (entry) photos[slot] = entry.file;
        }
        const { job_id } = await beforeDeadline(
          api.reconstruct({ photos, video: slots.video?.file ?? null }),
          deadline,
        );
        useSessionStore.getState().startJob(job_id, startedAt);
        set({ waitingJobId: job_id });
        await pollJob(job_id, deadline);
      } catch (error) {
        fail(error);
      } finally {
        set({ generating: false });
      }
    },

    keepWaiting: async () => {
      const { generating, generateTimedOut, waitingJobId } = get();
      // Yalnız bu ekranın başlattığı ve hâlâ oturumdaki iş: eski ya da başka bir iş yoklanmaz.
      if (generating || !generateTimedOut || !waitingJobId || useSessionStore.getState().jobId !== waitingJobId) return;
      set({ generating: true, generateFailed: false, generateIssues: [], generateTimedOut: false });
      try {
        await pollJob(waitingJobId, Date.now() + MAX_GENERATE_MS);
      } catch (error) {
        fail(error);
      } finally {
        set({ generating: false });
      }
    },

    clear: () => {
      Object.values(get().slots).forEach(revoke);
      set({
        slots: {},
        generating: false,
        startedAt: null,
        generateFailed: false,
        generateIssues: [],
        generateTimedOut: false,
        waitingJobId: null,
        bulkChecking: false,
        bulkLeftovers: [],
      });
    },
  };
});
