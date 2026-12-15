// Sahte sunucu: backend hazır olmadan arayüzü uçtan uca denemek için. Sahip: Arda.
// Uyarı denemesi: dosya adına bir uyarı kodu yazın (örn. "on_BLURRY.jpg"), validate o uyarıyı döndürür.
// SWAPPED_SIDES yalnız sağ alanlarda döner (dosya "aslında sol" sayılır): "Yerlerini değiştir" ile
// sol alana geçince uyarı kalkar.
// Uyar ama kilitleme (docs/api.md): fotoğraf uyarılarının hepsi warning; "Oluştur" kilitlenmez.
// İş denemesi: ön fotoğrafın adında FACE_NOT_FOUND varsa iş yedek yolla biter ve uyarı `warnings` içinde döner;
// herhangi bir fotoğrafın adında yalnız iş uyarısı olan bir kod varsa (örn. "on_PLACEHOLDER_HEAD.jpg") o uyarı
// döner; herhangi bir fotoğrafın adında PIPELINE_FAILED varsa iş üretimin ortasında hatayla biter.
// Toplu bırakma (slot'suz kontrol): açı dosya adından tahmin edilir ("on.jpg", "x_sag45.jpg", "left90.png");
// adda ipucu yoksa detected_view null döner ve fotoğraf sıradaki boş alana yerleşir.
import { tr } from '../i18n/tr';
import type { Api, JobMetadata } from './client';
import { ApiError } from './errors';
import { COMPONENT_KEYS } from './health';
import type { HealthResponse, Issue, IssueCode, JobOnlyIssueCode, JobStage, JobStatus, PhotoSlot, Severity } from './types';

const SLOT_YAW: Record<PhotoSlot, number> = { front: 0, right45: 45, left45: -45, right90: 90, left90: -90 };
const REQUIRED_SLOTS: readonly PhotoSlot[] = ['front', 'right45', 'left45'];
const RIGHT_SLOTS: readonly PhotoSlot[] = ['right45', 'right90'];

/** backend/app/core/errors.py ile aynı: error yalnız dosya kullanılamıyorsa ya da iş başarısızsa. */
export const ISSUE_SEVERITY: Record<IssueCode, Severity> = {
  MISSING_PHOTO: 'error',
  UNSUPPORTED_FILE: 'error',
  PIPELINE_FAILED: 'error',
  FACE_NOT_FOUND: 'warning',
  MULTIPLE_FACES: 'warning',
  WRONG_POSE: 'warning',
  SWAPPED_SIDES: 'warning',
  BLURRY: 'warning',
  BAD_LIGHTING: 'warning',
  FACE_TOO_SMALL: 'warning',
  NOT_NEUTRAL: 'warning',
  GLASSES: 'warning',
  NOSE_OCCLUDED: 'warning',
  FOREHEAD_COVERED: 'warning',
  PLACEHOLDER_HEAD: 'warning',
  AVERAGE_FACE: 'warning',
  PROFILE_DROPPED: 'warning',
  OBLIQUE_DROPPED: 'warning',
  PROFILE_MISALIGNED: 'warning',
  NOSE_REFINE_REJECTED: 'warning',
  SEGMENTATION_MISSING: 'warning',
  TEXTURE_FALLBACK: 'warning',
  TEXTURE_DEGRADED: 'warning',
  VIDEO_NOT_USED: 'warning',
  SCAN_NOT_USED: 'warning',
  HAIR_NOT_USED: 'warning',
};
/** Yalnız işin `warnings` listesinde dönen kodlar (backend/app/core/errors.py JOB_ONLY_CODES). */
export const JOB_ONLY_CODES: readonly JobOnlyIssueCode[] = [
  'PLACEHOLDER_HEAD',
  'AVERAGE_FACE',
  'PROFILE_DROPPED',
  'OBLIQUE_DROPPED',
  'PROFILE_MISALIGNED',
  'NOSE_REFINE_REJECTED',
  'SEGMENTATION_MISSING',
  'TEXTURE_FALLBACK',
  'TEXTURE_DEGRADED',
  'VIDEO_NOT_USED',
  'SCAN_NOT_USED',
  'HAIR_NOT_USED',
];
const isJobOnly = (code: IssueCode): code is JobOnlyIssueCode => (JOB_ONLY_CODES as readonly string[]).includes(code);
/** /validate'in döndürebildiği kodlar (MISSING_PHOTO, PIPELINE_FAILED ve yedek yol uyarıları yalnız üretimde). */
const VALIDATE_CODES = (Object.keys(ISSUE_SEVERITY) as IssueCode[]).filter(
  (code) => code !== 'MISSING_PHOTO' && code !== 'PIPELINE_FAILED' && !isJobOnly(code),
);
/** PIPELINE_FAILED denemesinde iş bu ilerlemede hatayla biter (fitting aşaması). */
const FAIL_AT_PROGRESS = 0.4;

interface MockJob {
  startedAt: number;
  videoFrames: number;
  /** Yedek yola geçildiyse (ör. ön fotoğrafta yüz yok) iş boyunca dönen uyarılar. */
  warnings: Issue[];
  failed: boolean;
  /** Yüklenen fotoğraflar: `photos/<alan>.jpg` bunları döndürür (sunucudaki işlenmiş kopyanın yerine). */
  photos: Partial<Record<PhotoSlot, File>>;
}

/** Aşamalar ve toplam sürenin hangi payını aldıkları (≈ PLAN.md §3 süre bütçesi). */
const STAGE_SHARES: readonly (readonly [JobStage, number])[] = [
  ['io', 0.08],
  ['landmarks', 0.12],
  ['fitting', 0.25],
  ['nose_refine', 0.17],
  ['texture', 0.25],
  ['export', 0.13],
];

const issue = (code: IssueCode): Issue => ({ code, severity: ISSUE_SEVERITY[code], message: tr.issues[code] });

/** Dosya adındaki açı ipuçları (sözcük olarak). */
const NAME_HINTS: readonly (readonly [PhotoSlot, readonly string[]])[] = [
  ['front', ['front', 'on', 'onden']],
  ['right45', ['right45', 'sag45', 'sagcapraz']],
  ['left45', ['left45', 'sol45', 'solcapraz']],
  ['right90', ['right90', 'sag90', 'sagprofil']],
  ['left90', ['left90', 'sol90', 'solprofil']],
];

export function viewFromName(name: string): PhotoSlot | null {
  const words = new Set(name.toLowerCase().replace(/\.[a-z0-9]+$/, '').split(/[^a-z0-9]+/));
  return NAME_HINTS.find(([, hints]) => hints.some((hint) => words.has(hint)))?.[0] ?? null;
}

export interface MockOptions {
  /** Her isteğin yapay gecikmesi (ms). */
  latencyMs?: number;
  /** Sahte üretimin toplam süresi (sn). */
  durationS?: number;
  /** Saat (testlerde sabitlenir). */
  now?: () => number;
}

export function createMockApi({ latencyMs = 250, durationS = 8, now = Date.now }: MockOptions = {}): Api {
  const jobs = new Map<string, MockJob>();
  let counter = 0;
  const wait = () => (latencyMs > 0 ? new Promise<void>((r) => setTimeout(r, latencyMs)) : Promise.resolve());

  const jobStatus = (jobId: string, { startedAt, warnings, failed }: MockJob): JobStatus => {
    const elapsed = Math.max(0, (now() - startedAt) / 1000);
    const progress = Math.min(1, elapsed / durationS);
    const timings: Record<string, number> = {};
    let stage: JobStage = 'done';
    let cumulative = 0;
    for (const [name, share] of STAGE_SHARES) {
      if (progress < 1 && progress < cumulative + share) {
        stage = name;
        break;
      }
      cumulative += share;
      timings[name] = Number((share * durationS).toFixed(2));
    }
    if (failed && progress >= FAIL_AT_PROGRESS) {
      return {
        job_id: jobId,
        status: 'error',
        stage,
        progress,
        elapsed_s: Number(elapsed.toFixed(1)),
        timings,
        warnings,
        error: issue('PIPELINE_FAILED'),
      };
    }
    const done = stage === 'done';
    if (done) timings.total = durationS;
    return {
      job_id: jobId,
      status: done ? 'done' : 'running',
      stage,
      progress,
      elapsed_s: Number((done ? durationS : elapsed).toFixed(1)),
      timings,
      warnings,
      error: null,
    };
  };

  return {
    async getHealth() {
      await wait();
      const components: HealthResponse['components'] = Object.fromEntries(
        COMPONENT_KEYS.map((key) => [key, { ok: true, detail: 'sahte' }]),
      );
      return { status: 'ok', device: 'mock', version: 'mock', components };
    },

    async validatePhoto(file, slot) {
      await wait();
      if (!file.type.startsWith('image/') && !/\.(heic|heif)$/i.test(file.name)) {
        return { detected_view: null, yaw: null, pitch: null, issues: [issue('UNSUPPORTED_FILE')] };
      }
      const view = slot ?? viewFromName(file.name);
      const issues = VALIDATE_CODES.filter((code) => file.name.toUpperCase().includes(code))
        .filter((code) => code !== 'SWAPPED_SIDES' || (view !== null && RIGHT_SLOTS.includes(view)))
        .map(issue);
      return { detected_view: view, yaw: view === null ? null : SLOT_YAW[view], pitch: view === null ? null : 0, issues };
    },

    async reconstruct({ photos, video }) {
      await wait();
      if (REQUIRED_SLOTS.some((slot) => !photos[slot])) {
        throw new ApiError(400, '/api/reconstruct', [issue('MISSING_PHOTO')]);
      }
      counter += 1;
      const jobId = `mock-${counter}`;
      const named = (code: IssueCode, file: File | undefined) => file?.name.toUpperCase().includes(code) ?? false;
      const files = Object.values(photos);
      const fallbacks = JOB_ONLY_CODES.filter((code) => files.some((file) => named(code, file)));
      jobs.set(jobId, {
        startedAt: now(),
        videoFrames: video ? 9 : 0,
        warnings: [...(named('FACE_NOT_FOUND', photos.front) ? ['FACE_NOT_FOUND' as const] : []), ...fallbacks].map(issue),
        failed: files.some((file) => named('PIPELINE_FAILED', file)),
        photos: { ...photos },
      });
      return { job_id: jobId };
    },

    async getJob(jobId) {
      await wait();
      const job = jobs.get(jobId);
      if (job === undefined) throw new ApiError(404, `/api/jobs/${jobId}`);
      return jobStatus(jobId, job);
    },

    async getMetadata(jobId) {
      await wait();
      const job = jobs.get(jobId);
      if (job === undefined) throw new ApiError(404, `/api/jobs/${jobId}/metadata.json`);
      const metadata: JobMetadata = {
        schema_version: '1.0',
        units: 'm',
        // Sahte modda GLB yok (yer tutucu kafa): ölçüm yapılamaz.
        topology: 'PLACEHOLDER',
        pivot: { nasion: [0, 0.03, 0.09], pronasale: [0, 0, 0.11], subnasale: [0, -0.015, 0.095] },
        inputs_used: { front: true, right45: true, left45: true, video_frames: job.videoFrames },
        timings: { total: durationS },
        warnings: job.warnings,
      };
      return metadata;
    },

    async deleteJob(jobId) {
      await wait();
      jobs.delete(jobId);
    },

    // Sahte modda model dosyası yok: görüntüleyici yer tutucu kafayı gösterir, indirme düğmeleri kapalı kalır.
    // Fotoğraflar (`photos/<alan>.jpg`) yüklenen dosyanın kendisidir; o alan yüklenmediyse 404.
    jobFileUrl: () => null,

    async fetchJobFile(jobId, file) {
      await wait();
      const slot = /^photos\/(\w+)\.jpg$/.exec(file)?.[1] as PhotoSlot | undefined;
      const photo = slot === undefined ? undefined : jobs.get(jobId)?.photos[slot];
      if (photo === undefined) throw new ApiError(404, `/api/jobs/${jobId}/${file}`);
      return photo;
    },
  };
}
