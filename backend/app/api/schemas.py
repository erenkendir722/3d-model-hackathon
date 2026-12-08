"""API sözleşmesi (paylaşılan dosya, sahibi Eren).

Değiştirirken AYNI PR'da güncelle: docs/api.md ve frontend/src/api/types.ts.
"""

from typing import Literal

from pydantic import BaseModel, Field

PhotoSlot = Literal["front", "right45", "left45", "right90", "left90"]
ViewId = Literal["front", "right45", "left45", "right90", "left90", "bottom"]
# error: dosya kullanılamaz ya da iş başarısız (MISSING_PHOTO, UNSUPPORTED_FILE, PIPELINE_FAILED)
# warning: üretim sürer; fotoğraf kontrollerinin hepsi (uyar ama kilitleme, core/errors.py)
Severity = Literal["error", "warning"]
JobState = Literal["queued", "running", "done", "error"]
JobStage = Literal["queued", "io", "landmarks", "fitting", "nose_refine", "texture", "export", "done"]


# core/components.py COMPONENT_KEYS
ComponentKey = Literal["pipeline", "flame", "mediapipe", "ultralytics", "yolo_pose", "yolo_seg"]


class ComponentStatus(BaseModel):
    ok: bool
    detail: str = ""  # Türkçe: kullanılan dosya; eksikse neden ve çözüm (make doctor ayrıntılı yazar)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    device: str  # cuda | mps | cpu
    version: str
    # Akışın yedeğe düşmemesi için gereken bileşenler. ok=false olan varsa model kişiye daha az benzer.
    components: dict[ComponentKey, ComponentStatus] = Field(default_factory=dict)


class Issue(BaseModel):
    code: str  # core/errors.py MESSAGES anahtarlarından biri
    severity: Severity
    message: str  # Türkçe, teknik olmayan dil


class ValidateResponse(BaseModel):
    detected_view: PhotoSlot | None = None
    yaw: float | None = None  # derece; + = kamera kişinin sağında
    pitch: float | None = None
    issues: list[Issue] = Field(default_factory=list)


class ReconstructResponse(BaseModel):
    job_id: str


class JobStatus(BaseModel):
    job_id: str
    status: JobState
    stage: JobStage = "queued"
    progress: float = 0.0  # 0..1
    elapsed_s: float = 0.0
    timings: dict[str, float] = Field(default_factory=dict)  # aşama → saniye
    warnings: list[Issue] = Field(default_factory=list)
    error: Issue | None = None
