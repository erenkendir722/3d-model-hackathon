// Oturum durumu: hangi ekrandayız, hangi iş (model) yüklü. Sahip: Arda.
// Akış: Yükleme → (model hazır) → Düzenleme ↔ Karşılaştırma.
import { create } from 'zustand';
import type { JobMetadata } from '../api/client';
import type { JobStatus } from '../api/types';
import { useEditorStore } from './store';

export type Screen = 'upload' | 'editor' | 'compare';

interface SessionState {
  screen: Screen;
  jobId: string | null;
  job: JobStatus | null;
  /** "Oluştur" tıklandığı an (ms). Hız bonusu: yüklemeden düzenlenebilir modele süre (F18). */
  startedAt: number | null;
  /** Model hazır olduğu an (ms). */
  finishedAt: number | null;
  /** metadata.json: dönme merkezi (pivot), video kare sayısı… Model hazır olunca yüklenir. */
  metadata: JobMetadata | null;
  /** Kişi kodu (örn. "kisi1"): dışa aktarılan dosyaların adı. Yeni işte ve sıfırlamada korunur. */
  subject: string;
  /** Kısa süre görünen bilgi mesajı (örn. "Verilerimi sil" sonrası). */
  notice: string | null;
  /** Ekran değiştir. Model hazır değilken düzenleme/karşılaştırmaya geçilmez. */
  goTo: (screen: Screen) => void;
  /** Yeni iş başladı: önceki model ve araç değerleri temizlenir. */
  startJob: (jobId: string, startedAt?: number) => void;
  /** Yoklama sonucu. İş ilk kez "done" olunca düzenleme ekranına geçilir. */
  updateJob: (job: JobStatus) => void;
  /** Geç gelen (eski işe ait) metadata yok sayılır. */
  setMetadata: (jobId: string, metadata: JobMetadata) => void;
  /** Başa dön (yeni kişi ya da "Verilerimi sil" sonrası). */
  clearSession: () => void;
  setSubject: (subject: string) => void;
  showNotice: (message: string) => void;
  dismissNotice: () => void;
}

export const DEFAULT_SUBJECT = 'kisi1';

/** Yüklemeden modele geçen süre (sn); model hazır değilse null. */
export const generationSeconds = (state: Pick<SessionState, 'startedAt' | 'finishedAt'>): number | null =>
  state.startedAt !== null && state.finishedAt !== null ? (state.finishedAt - state.startedAt) / 1000 : null;

export const isModelReady = (state: Pick<SessionState, 'jobId' | 'job'>): boolean =>
  state.jobId !== null && state.job?.job_id === state.jobId && state.job.status === 'done';

const resetEditor = () => useEditorStore.setState(useEditorStore.getInitialState(), true);

export const useSessionStore = create<SessionState>()((set, get) => ({
  screen: 'upload',
  jobId: null,
  job: null,
  startedAt: null,
  finishedAt: null,
  metadata: null,
  subject: DEFAULT_SUBJECT,
  notice: null,

  goTo: (screen) => {
    if (screen !== 'upload' && !isModelReady(get())) return;
    set({ screen });
  },

  startJob: (jobId, startedAt = Date.now()) => {
    resetEditor();
    set({ jobId, job: null, screen: 'upload', startedAt, finishedAt: null, metadata: null, notice: null });
  },

  updateJob: (job) => {
    const state = get();
    if (job.job_id !== state.jobId) return; // eski bir yoklamanın geç gelen cevabı
    const becameReady = job.status === 'done' && state.job?.status !== 'done';
    set({ job, ...(becameReady ? { screen: 'editor' as const, finishedAt: Date.now() } : {}) });
  },

  setMetadata: (jobId, metadata) => {
    if (jobId === get().jobId) set({ metadata });
  },

  clearSession: () => {
    resetEditor();
    set({ screen: 'upload', jobId: null, job: null, startedAt: null, finishedAt: null, metadata: null, notice: null });
  },

  setSubject: (subject) => set({ subject }),
  showNotice: (message) => set({ notice: message }),
  dismissNotice: () => set({ notice: null }),
}));
