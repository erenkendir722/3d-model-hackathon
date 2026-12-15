// API sözleşmesi: backend/app/api/schemas.py'nin aynası. Değişince AYNI PR'da docs/api.md ile birlikte güncelle.

export type PhotoSlot = 'front' | 'right45' | 'left45' | 'right90' | 'left90';
export type Severity = 'error' | 'warning';
export type JobState = 'queued' | 'running' | 'done' | 'error';
export type JobStage = 'queued' | 'io' | 'landmarks' | 'fitting' | 'nose_refine' | 'texture' | 'export' | 'done';

/** docs/api.md → Uyarı ve hata kodları (backend/app/core/errors.py). Uyar ama kilitleme: error yalnız ilk üçü. */
export type IssueCode =
  | 'MISSING_PHOTO'
  | 'UNSUPPORTED_FILE'
  | 'PIPELINE_FAILED'
  | 'FACE_NOT_FOUND'
  | 'MULTIPLE_FACES'
  | 'WRONG_POSE'
  | 'SWAPPED_SIDES'
  | 'BLURRY'
  | 'BAD_LIGHTING'
  | 'FACE_TOO_SMALL'
  | 'NOT_NEUTRAL'
  | 'GLASSES'
  | 'NOSE_OCCLUDED'
  | 'FOREHEAD_COVERED'
  | JobOnlyIssueCode;

/** Yalnız işin `warnings` listesinde dönen kodlar: akış bir yedek yola düştü (errors.py JOB_ONLY_CODES). */
export type JobOnlyIssueCode =
  | 'PLACEHOLDER_HEAD'
  | 'AVERAGE_FACE'
  | 'PROFILE_DROPPED'
  | 'OBLIQUE_DROPPED'
  | 'PROFILE_MISALIGNED'
  | 'NOSE_REFINE_REJECTED'
  | 'SEGMENTATION_MISSING'
  | 'TEXTURE_FALLBACK'
  | 'TEXTURE_DEGRADED'
  | 'VIDEO_NOT_USED'
  | 'SCAN_NOT_USED'
  | 'HAIR_NOT_USED';

/** Akışın yedeğe düşmemesi için gereken bileşenler (backend/app/core/components.py COMPONENT_KEYS). */
export type ComponentKey = 'pipeline' | 'flame' | 'mediapipe' | 'ultralytics' | 'yolo_pose' | 'yolo_seg';

export interface ComponentStatus {
  ok: boolean;
  /** Kullanılan dosya; eksikse neden ve çözüm (Türkçe, teknik). Arayüz tr.ts metnini gösterir. */
  detail: string;
}

export interface HealthResponse {
  status: 'ok';
  device: string; // cuda | mps | cpu
  version: string;
  /** ok=false olan bileşen varsa model kişiye daha az benzer; ayrıntı: make doctor. */
  components: Partial<Record<ComponentKey, ComponentStatus>>;
}

export interface Issue {
  code: IssueCode;
  severity: Severity;
  message: string;
}

export interface ValidateResponse {
  detected_view: PhotoSlot | null;
  yaw: number | null; // derece; + = kamera kişinin sağında
  pitch: number | null;
  issues: Issue[];
}

export interface ReconstructResponse {
  job_id: string;
}

export interface JobStatus {
  job_id: string;
  status: JobState;
  stage: JobStage;
  progress: number; // 0..1
  elapsed_s: number;
  timings: Record<string, number>;
  warnings: Issue[];
  error: Issue | null;
}
