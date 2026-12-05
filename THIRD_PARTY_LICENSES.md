# Üçüncü taraf lisansları

Projede kullanılan tüm modeller, veri setleri ve kütüphaneler aşağıdadır. Yarışma Raporu §10.3 gereği **ticari kullanıma izin vermeyenler ✖ ile işaretlidir.** Yeni bir bağımlılık eklendiğinde bu dosya ve README tablosu aynı PR'da güncellenir.

## Modeller ve veri setleri

| Bileşen | Sürüm / dosya | Kullanım | Lisans | Ticari | Kaynak |
|---|---|---|---|---|---|
| MediaPipe Face Landmarker | `face_landmarker.task` (float16) | 478 yüz noktası, blendshape, baş pozu | Apache-2.0 | ✔ | https://ai.google.dev/edge/mediapipe |
| MediaPipe Image Segmenter | `selfie_multiclass_256x256.tflite` | kişi / saç / ten maskesi | Apache-2.0 | ✔ | https://ai.google.dev/edge/mediapipe |
| FLAME 2023 Open | `flame2023_Open.pkl` | parametrik kafa şablonu | CC-BY-4.0 (atıf zorunlu, aşağıda) | ✔ | https://flame.is.tue.mpg.de |
| FLAME doku uzayı / UV düzeni | `FLAME_texture.npz` (yalnız kullanılırsa) | UV koordinatları | CC BY-NC-SA 4.0 | ✖ | https://flame.is.tue.mpg.de |
| MediaPipe→FLAME nokta gömmesi | `assets/precomputed/mp_to_flame_embedding.npz` (kendi ürettiğimiz) | oturtmada nokta eşlemesi | FLAME 2023 Open türevi: CC-BY-4.0 (atıf aşağıda) | ✔ | `backend/app/pipeline/flame/embedding.py` |
| Ultralytics YOLO (cls) | platformda eğitilen `gozluk`, `alin_kapali` | çekim koşulu sınıflandırma | AGPL-3.0 | ✖ (Enterprise lisansı gerekir) | https://www.ultralytics.com/license |
| CelebA | Eyeglasses, Bangs, Wearing_Hat etiketleri | sınıflandırıcı eğitim verisi | yalnız ticari olmayan araştırma | ✖ | https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html |

Notlar:
- Doku her zaman kişinin kendi fotoğraflarından üretilir. FLAME'in hazır doku (albedo) modeli kullanılmaz.
- UV düzeni FLAME doku paketinden alınırsa ✖ geçerlidir. `xatlas` ile kendi UV'mizi üretirsek bu satır kalkar.
- MediaPipe→FLAME gömmesi hazır alınmaz. `flame/embedding.py` onu FLAME 2023 Open şablonundan üretir: şablondaki anatomik noktalar, şablonun sentetik ön render'ında MediaPipe noktaları ve TPS + en yakın üçgen izdüşümü. Kişisel veri kullanılmaz. FLAME kaynağı değişince gömme yeniden üretilir.
- Sınıflandırıcılar `BURUN_ENABLE_CLASSIFIERS=false` ile kapatılabilir. Çekirdek akış AGPL ya da CelebA bileşenlerine bağlı değildir.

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
