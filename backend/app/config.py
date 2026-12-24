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
    # Profil silüeti ve burun noktalarıyla burun ince ayarı (oturtma açıkken). Varsayılan kapalı (9 Aralık, gerçek
    # Set B'de 6 profil karesi, sabit kamera): burun konturu ince ayarsız 1,02 mm, ince ayarla 2,23 mm; 12 sivri
    # çıkıntının hepsi ince ayardan. Set A profillerinde beyaz arka plan burun kemerini siliyor, 45°'deki MediaPipe
    # sırt noktaları da sırtı ~2 mm geri itiyor (docs/benzerlik_plani.md, 1.3).
    enable_nose_refine: bool = False
    # Göz kapağı açıklığı (oturtmadan sonra, fitting/eyelids.py): kapaklar FLAME şablonunun geniş açıklığında
    # kalmasın, fotoğraftaki gevşek duruşa insin. Gerçek Set B'de (9 Aralık, açı başına 3 kare) kapak açıklığı
    # farkı 2,97 → 0,57 mm, yüz noktası hatası 1,82 → 1,63 mm. Kapalıysa oturtmanın kapakları kalır.
    enable_eyelid_fit: bool = True
    # Doku atlası (texel). 4096'da texel yüzde ~0,13 mm. Renk, fotoğrafın en çok atlas kenarı kadar hâlinden
    # örneklenir; 12 MP'lik telefon fotoğrafı tam çözünürlükte (orchestrator._texture_sources). Set B'de
    # (9 Aralık, Faz 1.2) 3072 ve 2400 px'e göre keskinlik 0,80 → 0,86. Doku 38 → 73 sn (kafa arkası
    # dolgusu dahil), tepe bellek 1,7 → 2,5 GB (M1, 8 GB).
    texture_size: int = 4096
    texture_equalize: bool = False  # v2 renk eşitleme (L*a*b*); dev setinde gözle kontrol edilince açılır
    # v2 çok bantlı harmanlama (UV Laplacian piramidi): dikişleri yumuşatır, hata olursa v1'e düşer. İnce bantta her
    # texel'i en iyi gören görünüm baskındır (texture/__init__.py VIEW_DOMINANCE_POWER): fotoğrafla kıyasta ön
    # görünüm keskinliği 0,50 → 0,76, renk farkı ΔE 5,1 → 4,4 (6 Aralık ölçümü, ~4 sn ek süre).
    texture_multiband: bool = True
    # Ayrıntı dengeleme (texture/detail.py): yumuşak fotoğrafın en ince iki bandı, ön fotoğrafla aynı açıdan görülen
    # tende ölçülen netlik farkı kadar (en çok 1,5 kat) yükseltilir; dokunun iki yanı aynı netlikte kalır. Yalnız
    # çok bantlı harmanlamada.
    texture_detail_equalize: bool = True
    # Yüzde dikiş düzleme (texture/seam_level.py): çok bantlı harmanlamanın kaba bantları UV'de bulanıklaşınca yüzün
    # UV adaları arasında keskin ton basamağı kalıyordu (en belirgini burnun sol yan duvarındaki açık yama). Kaba ton,
    # her adanın içinde, fotoğrafların ağırlıklı ortalamasından alınır (video yalnız fotoğrafların görmediği yerde,
    # tonu onlara uydurularak); ince ayrıntı, kulak, yan saç ve boyun değişmez. Yalnız çok bantlı harmanlamada.
    texture_seam_level: bool = True
    # Doku pişirmesinin ağır adımları CUDA varsa GPU'da: görünüm ağırlığı (texture/projection_gpu.py), çok bantlı
    # harmanlama (texture/multiband_gpu.py) ve atlas dolgusu. Sonuç CPU ile yuvarlama farkı içinde aynı; GPU hata
    # verirse adım CPU'da yeniden yapılır. 4096² atlas, 12 görünüm (10 Aralık, RTX 3090 Ti): doku 47,6 → 14,8 sn.
    # Kapalıysa ya da CUDA yoksa CPU.
    texture_gpu: bool = True
    # Video karelerini fotoğrafların deri/saç ton dağılımına uydur: iPhone HDR (HLG) videosu ton eşlemesiz
    # çözülünce yüz derisi ~20 L* parlak çıkıyor ve dokuda blok/dikiş yapıyordu (texture/blending.py).
    texture_video_tone: bool = True
    # Faz 2 taraması: COLMAP'in CUDA'lı resmi Docker imajı, etiket ve digest'le sabit (pipeline/scan/colmap.py).
    # COLMAP 4.3.0.dev0, CUDA 12.9. Docker ya da GPU yoksa tarama yapılmaz, akış Yol 1'de kalır.
    scan_colmap_image: str = (
        "colmap/colmap:20261109.9263@sha256:4ffca49467bed9f1aef6944c5822d3da3b9257b3253fb4f0e22c012673185d98"
    )
    # Hazır taramaların kökü (Faz 2.8; `make scan` çıktısı: <kök>/<kisi>/_tarama/<ad>). Yüklenen videonun bitmiş taraması
    # buradaysa (dosya içeriği birebir aynı; scan/run.py find_scan) taramanın saçı kafa derisinin üstüne katman olarak
    # eklenir (GLB'de `hair` düğümü), başın saç altındaki arkası içeri alınır, kulaklar taramadaki yerini, biçimini ve
    # dokusunu alır; yüzün biçimi değişmez. Saç çıkmazsa model saçsız, kafa aynen, HAIR_NOT_USED. Taraması olmayan
    # videoda model saçsızdır, uyarı yoktur. 2.10'da akış taramayı kendisi üretir.
    scan_root: Path = REPO_ROOT / "data" / "eval"
    # Yalnız deneme için: bu tarama klasörü, videoya bakılmadan bütün işlerde kullanılır (başka kişiye de takılır).
    scan_dir: Path | None = None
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
