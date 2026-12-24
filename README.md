# Burun 3D: Fotoğraftan Kişiye Özgü 3D Burun Simülasyonu

Marmara Bölgesi Yapay Zekâ Hackathonu × Pro Sicht (5–6 Aralık 2026) için geliştirildi.

Uygulama, telefonla çekilmiş 3 fotoğraftan kişiye özgü, dokulu bir 3D kafa üretir. Zorunlu fotoğraflar ön, sağ ~45° ve sol ~45°'dir; ±90° profil fotoğrafları ve kısa bir video isteğe bağlıdır. Burun 12 araçla mm ya da derece cinsinden düzenlenir. Öncesi ve sonrası 6 standart görünümde yan yana ve perde görünümüyle karşılaştırılır. Sonuç GLB/OBJ ve değişiklik JSON'u olarak dışa aktarılır.

> **Durum:** geliştirme sürüyor. Takım planı: [PLAN.md](PLAN.md). Ölçülen değerler (süre, donanım) test günü doldurulacak.

## Hızlı başlangıç

**Gereksinimler**
- [uv](https://docs.astral.sh/uv/). Python 3.11'i uv kendisi indirir.
- Node.js 20.19 ya da üstü.
- GPU şart değil; akış CPU'da da çalışır. Varsa NVIDIA (CUDA) ya da Apple Silicon (MPS) otomatik kullanılır.

**Kurulum**

```bash
git clone https://github.com/erenkendir722/3d-model-hackathon.git
cd 3d-model-hackathon
make setup            # git kancaları, veri klasörleri, backend (temel) + frontend
make setup-pipeline   # 3D akış: torch, mediapipe, open3d, opencv...
make models           # MediaPipe model dosyaları
make doctor           # kurulum denetimi: FLAME, MediaPipe, YOLO, cihaz; eksik varsa kırmızı
# FLAME 2023 Open kayıt gerektirir: assets/flame/README.md
cp .env.example .env  # isteğe bağlı ayarlar
```

**Çalıştırma**

```bash
make dev     # geliştirme: http://localhost:5173 (backend :8000)
make demo    # tek port demo: http://localhost:8000
make check   # testler + tip kontrolü
make eval KISI=<kisi>   # benzerlik ölçümü, yalnız sayı (docs/sonuclar/README.md)
make scan KISI=<kisi>   # videodan baş taraması (GPU + Docker, 1–1,5 saat); aynı video yüklenince saç ve kulaklar taramadan gelir
```

**Docker ile kurum içi (on-premise) kurulum**

Tek imaj, tek port. Çalışırken internet gerekmez ve veriler makineden çıkmaz. Ayrıntılar [docs/docker.md](docs/docker.md)'de: internetsiz makineye imaj dosyasıyla kurulum, GPU ve FLAME.

```bash
docker compose up -d --build   # http://localhost:8000
make docker-save               # yeni makineye taşımak için dist/burun3d-<mimari>.tar.gz
make docker-purge              # durdur ve tüm iş verilerini sil
```

## Donanım ve süre

Test günü ölçülecek.

| Makine | İşlemci / GPU | RAM | Kişi 1: yüklemeden düzenlenebilir modele |
|---|---|---|---|
| Demo laptop | _TBD_ | _TBD_ | _TBD_ sn |
| Yedek | _TBD_ | _TBD_ | _TBD_ sn |

Öncelik hızdan çok kalitedir; süre ölçülür ve bu tabloda raporlanır. Aşama süreleri uygulamada ve `metadata.json` içinde görünür.

## Mimari (özet)

```
Tarayıcı (React + three.js)                      Backend (FastAPI + PyTorch, yerelde)
  Yükleme: 3 foto + isteğe bağlı profil + video ─► io: EXIF, HEIC, yeniden boyut, video kare seçimi
  Uygunluk uyarıları                     ◄────── quality: MediaPipe + bulanıklık/ışık/poz/ifade + YOLO26s-seg
  İlerleme + süre                        ◄────── fitting: çok açılı FLAME oturtma → göz kapakları → burun ince ayarı (profil silüeti; varsayılan kapalı)
                                                  texture: UV izdüşümü + görünürlük + harmanlama (ağırlıklı / çok bantlı) + renk eşitleme
  12 burun aracı (TS deformasyon motoru) ◄────── export: dokulu GLB + vertex_map + kameralar + süreler
  Karşılaştırma: yan yana · perde · ölçüm çizgileri · fark haritası · fotoğraf bindirme · pafta
  Dışa aktarma: orijinal GLB (+OBJ) · değişiklik JSON'u · pafta PNG/PDF
```

Ayrıntılar: [docs/architecture.md](docs/architecture.md) · API: [docs/api.md](docs/api.md) · Kurallar: [docs/conventions.md](docs/conventions.md) · Değişiklik JSON'u: [docs/change_json_schema.md](docs/change_json_schema.md)

## Kullanılan modeller ve lisanslar

✖ = ticari kullanıma kapalı ya da ek lisans gerekir (Yarışma Raporu §10.3). Tam liste: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

| Bileşen | Kullanıldığı adım | Lisans | Ticari |
|---|---|---|---|
| MediaPipe Face Landmarker | 478 yüz noktası, baş pozu, ifade | Apache-2.0 | ✔ |
| MediaPipe Image Segmenter (selfie multiclass) | kişi / saç / ten maskesi | Apache-2.0 | ✔ |
| FLAME 2023 Open | kafa şablonu (5023 vertex, sabit topoloji) | CC-BY-4.0 (atıf) | ✔ |
| FLAME doku uzayı / UV (`FLAME_texture`; kullanılırsa) | UV düzeni | CC BY-NC-SA 4.0 | ✖ |
| MediaPipe→FLAME nokta gömmesi (kendi ürettiğimiz; FEI + AxonData ile kalibre) | nokta eşlemesi | CC-BY-4.0 (FLAME türevi) + kalibrasyon verisi | ✖ |
| Ultralytics YOLO26s-seg / YOLO26s-pose | ten, burun, gözlük maskesi; profilde burun noktaları | AGPL-3.0 | ✖ (Enterprise lisansı gerekir) |
| CelebAMask-HQ · AFLW2000-3D · FEI · AxonData örnek seti | YOLO eğitim verisi, gömme kalibrasyonu | ticari olmayan araştırma · AxonData: CC BY-NC 4.0 | ✖ |
| BIWI Kinect Head Pose (+ DirectMHP etiketleri) | yalnız geliştirmede yaw eşiği ölçümü | yalnız araştırma | ✖ |
| PyTorch · NumPy · SciPy | optimizasyon, hesap | BSD-3-Clause | ✔ |
| OpenCV · onnxruntime | görüntü işleme, çıkarım | Apache-2.0 · MIT | ✔ |
| Open3D · trimesh · xatlas | görünürlük, GLB/OBJ, UV | MIT | ✔ |
| FastAPI · Uvicorn · Pydantic | API | MIT · BSD-3-Clause · MIT | ✔ |
| three.js · React · R3F · drei · Mantine · zustand · jsPDF · Vite | arayüz | MIT | ✔ |
| Docker taban imajı (CPython 3.11 + Debian 12) | kurum içi kurulum | PSF-2.0 · Debian paket lisansları | ✔ |
| COLMAP (Docker imajı; Faz 2 taraması) | videodan kamera pozu ve yoğun yüzey | BSD-3-Clause; içindeki SiftGPU yalnız ticari olmayan kullanım | ✔ (SiftGPU kullanılırsa ✖) |

YOLO modelleri `BURUN_ENABLE_CLASSIFIERS=false` ile kapatılabilir; akış MediaPipe ile sürer. Ücretli ya da kapalı bir 3D üretim/rekonstrüksiyon API'si kullanılmaz.

## Kişisel veri

- Fotoğraflar ve videolar **yerelde** işlenir; buluta, GitHub'a ya da üçüncü taraf servislere yüklenmez.
- `data/` ve `submission/` gitignored'dır. `scripts/hooks/pre-commit` fotoğraf, video ve model dosyalarının commit edilmesini engeller.
- Uygulamadaki "Verilerimi sil" düğmesi (`DELETE /api/jobs/{id}`) bir işe ait tüm dosyaları siler.
- Etkinlik sonunda `make purge` tüm yerel kişisel verileri siler (Yarışma Raporu §10.4).

## Proje yapısı

```
backend/    FastAPI + 3D akış (Python 3.11, uv)
frontend/   Vite + React + TypeScript + three.js (R3F) + Mantine
shared/     backend ve frontend'in ortak kullandığı veriler (burun bölgeleri)
ml/         YOLO26s-seg/pose eğitimi, MediaPipe→FLAME gömme kalibrasyonu
assets/     model dosyaları (lisanslı olanlar gitignored; README'lerde indirme adımları)
notebooks/  deney notebook'ları (çıktısız)
scripts/    git kancaları, senkron, model indirme, veri silme
docs/       mimari, API, kurallar, jüri soruları, rapor, sunum
Dockerfile, docker-compose*.yml   kurum içi kurulum imajı (docs/docker.md)
```

## Takım

Eren (kaptan · backend ve entegrasyon) · Ayhan (ML ve 3D rekonstrüksiyon) · Arda (frontend) · Anıl (frontend 3D motoru)

## Kullanım hakkı

Yarışma süresince geliştirilen projenin (kaynak kod, modeller, arayüz ve diğer çıktılar) kullanım hakkı Pro Sicht'e aittir (Yarışma Raporu §10.5). Üçüncü taraf model ve kütüphaneler kendi lisanslarına tabidir. Gönüllülerin fotoğrafları, videoları ve bunlardan üretilen 3D modeller bu kapsamda değildir; paylaşılmaz ve etkinlik sonunda silinir.
