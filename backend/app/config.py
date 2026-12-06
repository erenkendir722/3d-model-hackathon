"""Uygulama ayarları. Ortam değişkenleri BURUN_ önekiyle okunur (.env.example)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BURUN_", env_file=REPO_ROOT / ".env", extra="ignore")

    device: str = "auto"  # auto | cuda | mps | cpu
    data_dir: Path = REPO_ROOT / "data" / "runtime"  # yüklenen dosyalar ve iş çıktıları (gitignored)
    assets_dir: Path = REPO_ROOT / "assets"
    frontend_dist: Path = REPO_ROOT / "frontend" / "dist"
    serve_frontend: bool = False  # make demo: derlenmiş frontend'i aynı porttan sun
    enable_classifiers: bool = True  # YOLO26s-seg (gözlük, alın, burun kapalı, ten maskesi) ve YOLO26s-pose
    # FLAME oturtma. Kapalıysa yer tutucu kafa çıkar: arayüz geliştirme ya da test günü acil durum anahtarı.
    enable_fitting: bool = True
    enable_nose_refine: bool = True  # profil silüetiyle burun ince ayarı (oturtma açıkken)
    texture_size: int = 2048
    texture_equalize: bool = False  # v2 renk eşitleme (L*a*b*); dev setinde gözle kontrol edilince açılır
    # v2 çok bantlı harmanlama (UV Laplacian piramidi): dikişleri yumuşatır, hata olursa v1'e düşer.
    # Varsayılan R1 ölçümünden sonra (docs/teslim_kontrol.md §2).
    texture_multiband: bool = False
    # Video. Süre 10 dk sınırına yaklaşırsa önce bunlar düşürülür (docs/teslim_kontrol.md).
    video_max_frames: int = 24  # zaman dilimi başına en net kare; her kare MediaPipe'tan geçer
    video_deadline_s: float = 60.0  # çözme üst sınırı; 4K60 20 sn telefon videosu ≈10 sn (CPU, H.264)
    mock_stage_delay_s: float = 0.0  # arayüz geliştirme: aşama başına yapay gecikme (ilerleme çubuğu)
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def resolve_device(preference: str = "auto") -> str:
    """auto ise CUDA → MPS → CPU sırasıyla ilk kullanılabilir cihazı döndürür."""
    if preference != "auto":
        return preference
    try:
        import torch
    except ImportError:  # pipeline bağımlılıkları kurulmamış
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
