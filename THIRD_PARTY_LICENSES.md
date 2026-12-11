# Üçüncü taraf lisansları

Projede kullanılan tüm modeller, veri setleri ve kütüphaneler aşağıdadır. Yarışma Raporu §10.3 gereği **ticari kullanıma izin vermeyenler ✖ ile işaretlidir.** Yeni bir bağımlılık eklendiğinde bu dosya ve README tablosu aynı PR'da güncellenir.

## Modeller ve veri setleri

| Bileşen | Sürüm / dosya | Kullanım | Lisans | Ticari | Kaynak |
|---|---|---|---|---|---|
| MediaPipe Face Landmarker | `face_landmarker.task` (float16) | 478 yüz noktası, blendshape, baş pozu | Apache-2.0 | ✔ | https://ai.google.dev/edge/mediapipe |
| MediaPipe Image Segmenter | `selfie_multiclass_256x256.tflite` | kişi / saç / ten maskesi | Apache-2.0 | ✔ | https://ai.google.dev/edge/mediapipe |
| FLAME 2023 Open | `flame2023_Open.pkl` | parametrik kafa şablonu | CC-BY-4.0 (atıf zorunlu, aşağıda) | ✔ | https://flame.is.tue.mpg.de |
| FLAME doku uzayı / UV düzeni | `FLAME_texture.npz` (yalnız kullanılırsa) | UV koordinatları | CC BY-NC-SA 4.0 | ✖ | https://flame.is.tue.mpg.de |
| MediaPipe→FLAME nokta gömmesi | `assets/precomputed/mp_to_flame_embedding.npz` (kendi ürettiğimiz) | oturtmada nokta eşlemesi | FLAME 2023 Open türevi: CC-BY-4.0 (atıf aşağıda); burun/göz noktaları FEI + AxonData ile kalibre | ✖ (kalibrasyon verisi nedeniyle) | `backend/app/pipeline/flame/embedding.py`, `ml/calibrate_mp_embedding.py` |
| Ultralytics YOLO26s-seg | `assets/weights/best_seg.pt` (512 px, 7 sınıf) | ten / burun / gözlük maskesi; `GLASSES`, `FOREHEAD_COVERED` uyarısı, dokuda ten maskesi | AGPL-3.0 | ✖ (Enterprise lisansı gerekir) | https://www.ultralytics.com/license |
| Ultralytics YOLO26s-pose | `assets/weights/best_pose.pt` (512 px, 18 nokta) | MediaPipe'ın yüz bulamadığı profilde burun noktaları (yedek) | AGPL-3.0 | ✖ (Enterprise lisansı gerekir) | https://www.ultralytics.com/license |
| CelebAMask-HQ (CelebA türevi) | 2.412 görüntü + elle çizilmiş maskeler | YOLO26s-seg eğitim verisi | yalnız ticari olmayan araştırma; kurum dışına kopyalama/dağıtım yok | ✖ | https://github.com/switchablenorms/CelebAMask-HQ |
| AFLW2000-3D (AFLW türevi) | 2.000 görüntü | YOLO26s-pose eğitim verisi (MediaPipe ile etiketlendi) | yalnız ticari olmayan araştırma (türetilmiş veri dahil) | ✖ | https://www.tugraz.at/index.php?id=17757 |
| FEI Face Database | 200 kişi × 14 poz | YOLO26s-pose eğitimi, gömme kalibrasyonu, geliştirme ölçümleri | yalnız araştırma; dağıtım ve çoğaltma yok | ✖ | https://fei.edu.br/~cet/facedatabase.html |
| AxonData yüz/video örnek seti | telefon fotoğrafı + baş çevirme videosu | YOLO26s-pose eğitimi, gömme kalibrasyonu, geliştirme ölçümleri | CC BY-NC 4.0 (tam sürüm ücretli) | ✖ | https://axonlab.ai |
| BIWI Kinect Head Pose | RGB kareler + baş pozu | yalnız geliştirmede yaw eşiği ölçümü (ürüne yalnız eşik değeri girer) | yalnız araştırma/eğitim, atıf zorunlu | ✖ | https://data.vision.ee.ethz.ch/cvl/gfanelli/head_pose/head_forest.html |
| DirectMHP BIWI etiketleri | `BIWI_test.json` | BIWI açı etiketleri (yaw ölçümü) | kod GPL-3.0 (doğrulanacak), ağırlıklar MIT; veri BIWI şartlarına tabi | ✖ (BIWI nedeniyle) | https://github.com/hnuzhy/DirectMHP |

Notlar:
- Doku her zaman kişinin kendi fotoğraflarından üretilir. FLAME'in hazır doku (albedo) modeli kullanılmaz.
- UV düzeni FLAME doku paketinden alınırsa ✖ geçerlidir. `xatlas` ile kendi UV'mizi üretirsek bu satır kalkar.
- MediaPipe→FLAME gömmesi hazır alınmaz. `flame/embedding.py` onu FLAME 2023 Open şablonundan üretir: şablondaki anatomik noktalar, şablonun sentetik ön render'ında MediaPipe noktaları ve TPS + en yakın üçgen izdüşümü. Kişisel veri kullanılmaz. FLAME kaynağı değişince gömme yeniden üretilir. Burun ve göz noktalarının konumu ayrıca FEI + AxonData yüzlerinde ölçülen kişiler arası medyanla düzeltilir (`CALIBRATED_TEMPLATE_TARGETS`, 35 nokta); dosyada görüntü ya da kişiye ait veri yoktur.
- YOLO modelleri `BURUN_ENABLE_CLASSIFIERS=false` ile kapatılabilir; akış MediaPipe ile sürer (profilde YOLO-pose yedeği olmadan). Eğitim Ultralytics platformunda yapıldı; takım ve test fotoğrafları yüklenmedi.

## Kütüphaneler

**Backend (Python):**

| Kütüphane | Lisans | Ticari |
|---|---|---|
| FastAPI, Pydantic, pydantic-settings | MIT | ✔ |
| Uvicorn, Starlette, python-multipart | BSD-3-Clause / Apache-2.0 | ✔ |
| PyTorch | BSD-3-Clause | ✔ |
| NumPy, SciPy | BSD-3-Clause | ✔ |
| OpenCV (opencv-contrib-python; video okuma dahil) | Apache-2.0 (paketlenmiş FFmpeg: LGPL-2.1) | ✔ |
| MediaPipe (Python paketi) | Apache-2.0 | ✔ |
| Open3D | MIT | ✔ |
| trimesh | MIT | ✔ |
| xatlas (Python bağlaması) | MIT | ✔ |
| onnxruntime | MIT | ✔ |
| Pillow | MIT-CMU (HPND) | ✔ |
| pi-heif | BSD-3-Clause (paketlenmiş libheif / libde265: LGPL-3.0) | ✔ |
| Ultralytics (yalnız `ml` ekstrası) | AGPL-3.0 | ✖ |

**Tarama araçları (Faz 2; Docker imajı, akışa bağlanmaz, ayrı süreçte çalışır):**

| Bileşen | Sürüm | Lisans | Ticari |
|---|---|---|---|
| COLMAP (`colmap/colmap` Docker imajı) | 4.3.0.dev0, `20261109.9263@sha256:4ffca494…` | BSD-3-Clause | ✔ |
| ├ SiftGPU (COLMAP içinde; GPU'da SIFT çıkarımı ve eşleme) | | yalnız eğitim, araştırma ve kâr amacı gütmeyen kullanım (UNC) | ✖ |
| ├ VLFeat (COLMAP içinde; CPU'da SIFT) | | BSD-2-Clause | ✔ |
| ├ PoissonRecon (COLMAP içinde; Poisson yüzeyi) | | MIT | ✔ |
| ├ LSD (COLMAP içinde; çizgi algılama, kullanılmaz) | | AGPL-3.0 | ✖ (kullanılmaz) |
| └ NVIDIA CUDA taban imajı | CUDA 12.9.2 | NVIDIA Deep Learning Container License | ✔ (kullanım; imaj yeniden dağıtılmaz) |

COLMAP imajı yalnız laboratuvar makinesinde, ağsız kapsayıcıda çalışır; projeyle dağıtılmaz. SiftGPU kullanılırsa
(GPU'da SIFT) tarama yalnız ticari olmayan kullanıma açıktır; CPU'daki SIFT (VLFeat) bu kısıtı taşımaz.

**Frontend (npm):**

| Kütüphane | Lisans | Ticari |
|---|---|---|
| React, React DOM | MIT | ✔ |
| three.js | MIT | ✔ |
| @react-three/fiber, @react-three/drei | MIT | ✔ |
| Mantine (@mantine/core, hooks, dropzone) | MIT | ✔ |
| zustand | MIT | ✔ |
| jsPDF | MIT | ✔ |
| Vite, @vitejs/plugin-react, Vitest, TypeScript | MIT / Apache-2.0 (TypeScript) | ✔ |

Geliştirme araçları (pytest, ruff, httpx) dağıtıma girmez.

## Docker imajı

Kurum içi kurulum imajı (`Dockerfile`, [docs/docker.md](docs/docker.md)) yukarıdaki backend kütüphanelerini, derlenmiş arayüzü ve MediaPipe modellerini içerir. Bunlara ek olarak aşağıdakiler dağıtılır.

| Bileşen | Nerede | Lisans | Ticari |
|---|---|---|---|
| `python:3.11-slim-bookworm` taban imajı (CPython 3.11 + Debian 12 temel paketleri) | çalışma imajı | PSF-2.0; Debian paketleri kendi özgür lisanslarıyla, değiştirilmeden | ✔ |
| libgl1, libegl1, libgles2 (libglvnd + Mesa), libglib2.0-0, libgomp1, libgfortran5 (Debian paketleri) | OpenCV / Open3D / MediaPipe sistem kütüphaneleri | MIT (libglvnd, Mesa) · LGPL-2.1+ (GLib) · GPL-3.0 + GCC Runtime Library Exception (libgomp, libgfortran) | ✔ |
| PyTorch CPU sürümü (`download.pytorch.org/whl/cpu`) | varsayılan imaj | BSD-3-Clause | ✔ |
| NVIDIA CUDA / cuDNN çalışma kütüphaneleri (torch'un `nvidia-*` paketleri) | yalnız GPU imajı (`TORCH_VARIANT=cu…`) | NVIDIA yazılım lisansı (kapalı kaynak; uygulamayla dağıtıma izin verir) | ✔ (NVIDIA lisans koşullarıyla) |
| FLAME 2023 Open | yalnız derlemede `assets/flame/` altındaysa | CC-BY-4.0: atıf bu dosyada, imajda `/app/THIRD_PARTY_LICENSES.md` | ✔ |
| Ultralytics + YOLO ağırlıkları | yalnız `WITH_YOLO=1` ile | AGPL-3.0 | ✖ |
| `node:24-bookworm-slim`, `debian:bookworm-slim`, uv | yalnız derleme aşamaları; çalışma imajına girmez | MIT · Debian · MIT/Apache-2.0 | ✔ |

- Varsayılan imajda (`WITH_YOLO=0`) Ultralytics ve YOLO ağırlıkları yoktur. Tek ✖ bileşen, çekirdek akıştaki MediaPipe→FLAME nokta gömmesinin kalibrasyonudur (yukarıdaki tablo).
- FLAME'li imaj herkese açık bir registry'ye konmaz. Lisans buna izin verir ama takım kuralı dosyanın elden verilmesidir (`assets/flame/README.md`).

## Atıf: FLAME (CC-BY-4.0 gereği)

> Tianye Li, Timo Bolkart, Michael J. Black, Hao Li, Javier Romero. *Learning a model of facial shape and expression from 4D scans.* ACM Transactions on Graphics (Proc. SIGGRAPH Asia), 36(6), 2017. https://doi.org/10.1145/3130800.3130813

```bibtex
@article{FLAME:SiggraphAsia2017,
  title   = {Learning a model of facial shape and expression from {4D} scans},
  author  = {Li, Tianye and Bolkart, Timo and Black, Michael J. and Li, Hao and Romero, Javier},
  journal = {ACM Transactions on Graphics (Proc. SIGGRAPH Asia)},
  volume  = {36},
  number  = {6},
  year    = {2017},
  doi     = {10.1145/3130800.3130813}
}
```
