# Mimari

## Akış

```
[Tarayıcı: React + three.js]                         [Backend: FastAPI + PyTorch (yerel; Colab yedek)]
Yükleme: 3 zorunlu + 2 profil + video ──POST──►  io: EXIF döndürme, HEIC, yeniden boyut, video kare seçimi
  ↑ uygunluk uyarıları   ◄──/validate──           quality: MediaPipe + bulanıklık/ışık/poz/ifade/kadraj + YOLO-seg
İlerleme + kronometre    ◄──/jobs/{id}──          fitting: çok açılı FLAME oturtma → burun ince ayarı (silüet)
                                                   texture: UV izdüşümü + görünürlük + harmanlama + dolgu
Düzenleme: 12 araç (TS motoru) ◄─GLB+metadata──   export: dokulu GLB + vertex_map + kameralar + süreler
Karşılaştırma: yan yana / perde / ölçüm / fark haritası / bindirme
Dışa aktarma: orijinal GLB (+OBJ) + değişiklik JSON + pafta PNG/PDF
```

## Modüller

| Modül | Sahip | Sorumluluk |
|---|---|---|
| `backend/app/api/`, `core/` | Eren | HTTP uçları, iş yönetimi, süre ölçümü, Türkçe hata mesajları |
| `pipeline/io.py` | Eren | EXIF, HEIC, yeniden boyut, video kareleri |
| `pipeline/landmarks.py`, `quality.py`, `segmentation.py` | Ayhan | MediaPipe noktaları ve maskeleri, uygunluk kontrolleri |
| `pipeline/flame/`, `fitting/` | Ayhan | FLAME modeli, çok açılı oturtma, burun ince ayarı |
| `pipeline/texture/` | Eren | UV raster, izdüşüm, görünürlük, harmanlama, dolgu |
| `pipeline/export.py`, `orchestrator.py` | Eren | GLB, metadata, zip; aşama yönetimi ve yedek yollar |
| `frontend/src/app, features/{upload,editor,compare,export,pafta}` | Arda | Ekran akışı, paneller, karşılaştırma, dışa aktarma, pafta |
| `frontend/src/three, features/{deform,measure,heatmap,overlay}` | Anıl | Görüntüleyici, kameralar, deformasyon motoru, ölçümler, fark haritası, bindirme |

## Süre bütçesi

Demo makinesinde hedef ≤30 sn, kesin sınır 60 sn.

| Aşama | Bütçe |
|---|---|
| Yükleme + EXIF + yeniden boyut | ≤2 sn |
| MediaPipe (5 foto + ~12 video karesi) | ≤3 sn |
| FLAME oturtma | ≤6 sn |
| Burun ince ayarı | ≤4 sn |
| Doku | ≤6 sn |
| GLB yazma + indirme + ilk kare | ≤3 sn |
| **Toplam** | **≈24 sn** |

Süreye dahil olmayan ön hazırlık sunucu açılırken yapılır: MediaPipe ve torch ısınması, FLAME şablonu ve MediaPipe gömmesi, FLAME UV atlası (xatlas) ve raster.

01:00'den itibaren her merge'den sonra süre ölçülür (`scripts/benchmark_pipeline.py`).

## Yedek yollar ("Kişi 1'in modeli MUTLAKA çıkar" kuralı)

| Aşama | Normal yol | Başarısız olursa |
|---|---|---|
| io | EXIF + HEIC + yeniden boyut | Dosya atlanır. Zorunlu bir alansa `MISSING_PHOTO` ya da `UNSUPPORTED_FILE` döner |
| landmarks | MediaPipe her görünümde | Hata olursa oturtma o görünümü kendisi dener; yüz yoksa görünüm oturtmadan çıkar, profilde silüet kullanılır. Ön fotoğrafta yüz yoksa üretim sürer, `FACE_NOT_FOUND` uyarı olarak döner |
| fitting | Çok açılı FLAME + iris ölçeği | Hiçbir görünümde yüz oturtulamazsa ortalama FLAME + varsayılan ön kamera. Oturtma çökerse, sonuç akla yatkın değilse (NaN, kafa boyu 10–45 cm dışında) ya da FLAME dosyası yoksa yer tutucu kafa. Acil durum anahtarı: `BURUN_ENABLE_FITTING=false` |
| nose_refine | Silüet + yoğun burun noktaları | Başarısızsa ya da profil kontur hatasını 0,5 mm'den fazla büyütürse atlanır; oturtulmuş burun kalır. `BURUN_ENABLE_NOSE_REFINE=false` ile kapanır |
| texture | Görünürlük × açı ağırlıklı ortalama + push-pull dolgu; isteğe bağlı renk eşitleme (L\*a\*b\*, `BURUN_TEXTURE_EQUALIZE`). Çok bantlı harmanlama yapılmadı | Eşitleme örtüşme azsa o görünümde atlanır; doku çökerse yalnız ön izdüşüm + dolgu. **Gri mesh asla çıkmaz** |
| export | GLB + metadata + zip | zip atlanır; GLB ve metadata her zaman yazılır |
| fotoğraf kontrolleri | MediaPipe + YOLO-seg (gözlük, burun kapalı, alın). Hepsi uyarıdır, üretimi durdurmaz | YOLO yoksa alın için MediaPipe saç maskesine bakılır, gözlük ve burun kontrolü atlanır. Model hiç yoksa `/validate` uyarısız döner; akış etkilenmez |

## Çalıştırma ortamları

- **Yerel (varsayılan):**
  - `make dev` geliştirme içindir; `make demo` tek porttan sunar.
  - Fotoğraflar cihazdan çıkmaz.
- **Docker (kurum içi kurulum):**
  - Tek imaj, tek port (`docker compose up -d --build`). `make demo` düzeninin aynısıdır: derlenmiş arayüz + API.
  - İnternetsiz makineye imaj dosyasıyla taşınır. İş verileri `burun-veri` volume'unda durur. Ayrıntı: [docker.md](docker.md).
- **Colab (yedek):**
  - `notebooks/colab_backend.ipynb` ve cloudflared tüneli kullanılır; frontend yerelde çalışır.
  - Gizli test seti burada **yalnız organizasyon izin verirse** işlenir.
