// API istemcisi (sözleşme: docs/api.md). Sahip: Arda.
// Sahte sunucu: backend olmadan arayüz geliştirmek için `VITE_MOCK_API=1 npm run dev` (ya da kök .env).
import { ApiError, issuesFromBody } from './errors';
import { createMockApi } from './mock';
import type { HealthResponse, Issue, JobStatus, PhotoSlot, ReconstructResponse, ValidateResponse } from './types';

/** Boş = aynı köken (Vite proxy ya da make demo). Colab'da .env içindeki VITE_API_BASE = tünel URL'si. */
export const API_BASE: string = import.meta.env.VITE_API_BASE ?? '';

export const USE_MOCK_API: boolean = ['1', 'true'].includes(import.meta.env.VITE_MOCK_API ?? '');

export interface ReconstructInput {
  /** front, right45, left45 zorunlu; right90, left90 isteğe bağlı. */
  photos: Partial<Record<PhotoSlot, File>>;
  video?: File | null;
}

/**
 * İş dosyaları (docs/api.md). `photos/<alan>.jpg`: sunucunun işlediği fotoğraf (EXIF yönü uygulanmış, küçültülmüş);
 * metadata.cameras'taki K bu görüntüye göredir. Bindirme bunu kullanır: HEIC'i açamayan tarayıcıda da çalışır.
 */
export type JobFile = 'model.glb' | 'metadata.json' | 'export.zip' | `photos/${PhotoSlot}.jpg`;

/**
 * metadata.json (docs/api.md). Yalnız arayüzün okuduğu alanlar tipli; geri kalanı olduğu gibi taşınır.
 * Tam tip sözleşmeye eklenince types.ts'ye taşınır.
 */
export interface JobMetadata {
  /** Burun noktaları, metre (kanonik çerçeve). Görüntüleyicinin dönme merkezi: pivotCenter(pivot). */
  pivot?: Readonly<Record<string, unknown>>;
  /** GLB vertex → FLAME vertex. Deformasyon FLAME vertex'lerinde hesaplanır, GLB'ye bununla dağıtılır (dikiş yırtılmaz). */
  vertex_map?: number[];
  /** "FLAME2023": model FLAME ile oturtuldu. Yedek yolda ("PLACEHOLDER") ölçümler gösterilmez. */
  topology?: string;
  /** Fotoğraf kameraları (OpenCV, docs/api.md). Bindirme okur; doğrulama photoCamerasOf'ta (features/overlay). */
  cameras?: unknown;
  inputs_used?: { video_frames?: number } & Record<string, unknown>;
  timings?: Record<string, number>;
  warnings?: Issue[];
  [field: string]: unknown;
}

export interface Api {
  getHealth(): Promise<HealthResponse>;
  /** Tek fotoğrafın uygunluk kontrolü. `slot` boşsa açı otomatik tahmin edilir (toplu bırakma). */
  validatePhoto(file: File, slot?: PhotoSlot): Promise<ValidateResponse>;
  reconstruct(input: ReconstructInput): Promise<ReconstructResponse>;
  getJob(jobId: string): Promise<JobStatus>;
  getMetadata(jobId: string): Promise<JobMetadata>;
  /** İşe ait tüm kişisel veriyi sunucudan siler. */
  deleteJob(jobId: string): Promise<void>;
  /** İndirme adresi; dosya yoksa (sahte sunucu) null. */
  jobFileUrl(jobId: string, file: JobFile): string | null;
  /**
   * Dosyayı Blob olarak indirir (dışa aktarma). Adres yerine Blob kullanılır: tarayıcı başka kökenden
   * (Colab tüneli) gelen dosyada `download` adını yok sayar, Blob ile ad her zaman kisiN_… olur.
   */
  fetchJobFile(jobId: string, file: JobFile): Promise<Blob>;
}

async function send(path: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null);
    throw new ApiError(response.status, path, issuesFromBody(body));
  }
  return response;
}

async function getJson<T>(path: string, init?: RequestInit): Promise<T> {
  return (await (await send(path, init)).json()) as T;
}

const jobPath = (jobId: string) => `/api/jobs/${encodeURIComponent(jobId)}`;

const httpApi: Api = {
  getHealth: () => getJson<HealthResponse>('/api/health'),

  validatePhoto: (file, slot) => {
    const form = new FormData();
    form.append('file', file);
    if (slot) form.append('slot', slot);
    return getJson<ValidateResponse>('/api/validate', { method: 'POST', body: form });
  },

  reconstruct: ({ photos, video }) => {
    const form = new FormData();
    for (const [slot, file] of Object.entries(photos)) {
      if (file) form.append(slot, file);
    }
    if (video) form.append('video', video);
    return getJson<ReconstructResponse>('/api/reconstruct', { method: 'POST', body: form });
  },

  getJob: (jobId) => getJson<JobStatus>(jobPath(jobId)),

  getMetadata: (jobId) => getJson<JobMetadata>(`${jobPath(jobId)}/metadata.json`),

  deleteJob: async (jobId) => {
    await send(jobPath(jobId), { method: 'DELETE' });
  },

  jobFileUrl: (jobId, file) => `${API_BASE}${jobPath(jobId)}/${file}`,

  fetchJobFile: async (jobId, file) => (await send(`${jobPath(jobId)}/${file}`)).blob(),
};

export const api: Api = USE_MOCK_API ? createMockApi() : httpApi;
export { ApiError };
