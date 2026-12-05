// Oturum durumu: hangi ekrandayız, hangi iş (model) yüklü. Sahip: Arda.
// Akış: Yükleme → (model hazır) → Düzenleme ↔ Karşılaştırma.
import { create } from 'zustand';
import type { JobStatus } from '../api/types';
import { useEditorStore } from './store';

export type Screen = 'upload' | 'editor' | 'compare';

interface SessionState {
  screen: Screen;
  jobId: string | null;
  job: JobStatus | null;
  /** Ekran değiştir. Model hazır değilken düzenleme/karşılaştırmaya geçilmez. */
  goTo: (screen: Screen) => void;
  /** Yeni iş başladı: önceki model ve araç değerleri temizlenir. */
  startJob: (jobId: string) => void;
  /** Yoklama sonucu. İş ilk kez "done" olunca düzenleme ekranına geçilir. */
  updateJob: (job: JobStatus) => void;
  /** Başa dön (yeni kişi ya da "Verilerimi sil" sonrası). */
  clearSession: () => void;
}

export const isModelReady = (state: Pick<SessionState, 'jobId' | 'job'>): boolean =>
  state.jobId !== null && state.job?.job_id === state.jobId && state.job.status === 'done';

const resetEditor = () => useEditorStore.setState(useEditorStore.getInitialState(), true);

export const useSessionStore = create<SessionState>()((set, get) => ({
  screen: 'upload',
  jobId: null,
  job: null,

  goTo: (screen) => {
    if (screen !== 'upload' && !isModelReady(get())) return;
    set({ screen });
  },

  startJob: (jobId) => {
    resetEditor();
    set({ jobId, job: null, screen: 'upload' });
  },

  updateJob: (job) => {
    const state = get();
    if (job.job_id !== state.jobId) return; // eski bir yoklamanın geç gelen cevabı
    const becameReady = job.status === 'done' && state.job?.status !== 'done';
    set({ job, ...(becameReady ? { screen: 'editor' as const } : {}) });
  },

  clearSession: () => {
    resetEditor();
    set({ screen: 'upload', jobId: null, job: null });
  },
}));
