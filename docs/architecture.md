# Mimari

## Akış

```
[Tarayıcı: React + three.js]                         [Backend: FastAPI + PyTorch (yerel)]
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
| `pipeline/parallel.py` | Eren | Hesabı çekirdeklere bölme, işi arka planda başlatma |
| `frontend/src/app, features/{upload,editor,compare,export,pafta}` | Arda | Ekran akışı, paneller, karşılaştırma, dışa aktarma, pafta |
| `frontend/src/three, features/{deform,measure,heatmap,overlay}` | Anıl | Görüntüleyici, kameralar, deformasyon motoru, ölçümler, fark haritası, bindirme |

## Süre

Süre bütçesi yok (6 Aralık 02:00 kararı), kalite önceliklidir. Tek kesin sınır yarışma kuralıdır: her kişinin modeli 10 dk içinde çıkmalı; Kişi 1'inki çıkmazsa takım puan alamaz.

Süreye dahil olmayan ön hazırlık sunucu açılırken yapılır: MediaPipe ve torch ısınması, FLAME şablonu ve MediaPipe gömmesi, FLAME UV atlası (xatlas) ve raster.

Aşama süreleri her merge'den sonra yine ölçülür (`scripts/benchmark_pipeline.py`); ölçüm yalnız bilgi içindir.

Aşamalar sırayla, içleri yan yana yürür (24 Aralık). Her birinin sonucu, sırayla yapılan hesapla aynıdır:
- **io:** fotoğraflar ve videonun özeti yan yana okunur. Videonun taraması varsa kareler oradaki kopyadan gelir, video yeniden çözülmez.
- **fitting, taramalı işte:** kulaklar, saç yüzeyi ayrı bir süreçte sadeleşirken oturur (`scan/simplify.py`). Dokunun maskeleri, profil silüetleri ve büyük fotoğrafları bu sırada arka planda hazırlanır (`orchestrator._prepare_texture`).
- **texture:** saçın dokusu kafanınkiyle yan yana hazırlanır ve yalnız son kısmında kafanın bitmiş dokusunu bekler. Texel başına hesaplar satır bloklarına bölünür (`parallel.rowwise`).
- **Saklanan ara sonuçlar (`scan/cache.py`):** yalnız taramaya ya da videoya bağlı olanlar (nokta başına saç oyu, videodan seçilen kareler) tarama klasöründe durur. `make scan` sonunda, eski taramada ilk modelde yazılırlar; kaynak değişirse yeniden hesaplanırlar.

## Yedek yollar ("Kişi 1'in modeli MUTLAKA çıkar" kuralı)

Akış asla çökmez, ama **hiçbir yedek yol sessiz kalmaz** (benzerlik planı Faz 0.4): her biri işin `warnings` listesine bir kod ekler (`docs/api.md` → yalnız iş uyarıları). Kurulum eksikleri iş başlamadan `/api/health → components` ve `make doctor` ile görünür.

| Aşama | Normal yol | Başarısız olursa | Uyarı |
|---|---|---|---|
| io | EXIF + HEIC + yeniden boyut | Dosya atlanır. Zorunlu bir alansa `MISSING_PHOTO` ya da `UNSUPPORTED_FILE` döner. Video okunamazsa akış videosuz sürer | `PROFILE_DROPPED`, `VIDEO_NOT_USED` |
| landmarks | MediaPipe her görünümde; profilde YOLO-pose | Hata olursa oturtma o görünümü kendisi dener; yüz yoksa görünüm oturtmadan, dokudan ve bindirmeden çıkar, profilde silüet kullanılır. Ön fotoğrafta yüz yoksa üretim sürer | `FACE_NOT_FOUND`, `OBLIQUE_DROPPED`, `PROFILE_DROPPED` |
| fitting | Çok açılı FLAME + iris ölçeği; beş fotoğrafın kamerası ortak bir çekim halkasına çekilir (aynı yükseklik, yatıksız, profilde ±90°; `fitting/multiview_fit.py`, `capture_ring`). Ardından göz kapağı açıklığı (`fitting/eyelids.py`: göz başına üst ve alt kapak modu, fotoğraflardaki MediaPipe kapak noktalarına) | Hiçbir görünümde yüz oturtulamazsa ortalama FLAME + varsayılan ön kamera. Fotoğraflar çekim kuralına uymuyorsa (halkadan 15°'den çok sapma) halka kullanılmaz, kameralar yalnız yüz noktalarından gelir. Oturtma çökerse, sonuç akla yatkın değilse (NaN, kafa boyu 10–45 cm dışında) ya da FLAME dosyası yoksa yer tutucu kafa. Acil durum anahtarı: `BURUN_ENABLE_FITTING=false`. Kapak adımı başarısızsa ya da kapak noktası görülen görünüm yoksa oturtmanın kapakları kalır; `BURUN_ENABLE_EYELID_FIT=false` ile kapanır. Yüklenen videonun hazır taraması varsa (`make scan` üretir; video dosyasının içeriğinden tanınır, `scan/run.py` `find_scan`; Faz 2.8) taramanın saçı kafa derisinin üstüne ayrı bir katman olarak eklenir (`scan/hair.py`); başın saç altındaki arkası dışa aktarımda içeri alınır, kulaklar taramadaki yerlerini ve biçimlerini alır (`scan/ears.py`); doku bu kafaya pişer, yüzün biçimi değişmez. Saç çıkmazsa model saçsız, kafa ve kulaklar aynen kalır; kulağın çoğunu saç örtüyorsa yalnız biçimi hazır kalır | `AVERAGE_FACE`, `PLACEHOLDER_HEAD`, `HAIR_NOT_USED` |
| nose_refine | Silüet + yoğun burun noktaları | Başarısızsa, emniyet denetiminden geçemezse ya da profil kontur hatasını 0,5 mm'den fazla büyütürse atlanır; oturtulmuş burun kalır. Hizalanamayan profilin silüeti kullanılmaz. Varsayılan kapalı, `BURUN_ENABLE_NOSE_REFINE=true` ile açılır (açıkken `make doctor` not düşer): 9 Aralık'ta gerçek Set B'de profil burun konturunu kötüleştirdi (`docs/benzerlik_plani.md`, 1.3) | `NOSE_REFINE_REJECTED`, `PROFILE_MISALIGNED` |
| texture | Görünürlük × açı ağırlıklı ortalama + push-pull dolgu; isteğe bağlı renk eşitleme (L\*a\*b\*, `BURUN_TEXTURE_EQUALIZE`) ve çok bantlı harmanlama (UV Laplacian piramidi, `BURUN_TEXTURE_MULTIBAND`); ardından yüzde dikiş düzleme (`texture/seam_level.py`: kaba ton her UV adasının kendi içinde fotoğrafların ağırlıklı ortalamasından gelir, video yalnız fotoğrafların görmediği yerde ve tonu onlara uydurularak girer; ince ayrıntı çok bantlı sonuçta kalır; kulak, yan saç ve boyun dışarıda; `BURUN_TEXTURE_SEAM_LEVEL`). Taramalı işte saç katmanının ayrı dokusu (`scan/hair_texture.py`) ve taramaya oturmuş kulağın dokusu (`scan/ear_texture.py`) taramanın 4K karelerinden; başın arkasının dolgusu (`texture/hair_fill.py`) saç çizgisini tahmin etmez, taramadan alır | Kişi maskesi yoksa maskesiz pişer. Eşitleme örtüşme azsa o görünümde atlanır (tasarım gereği, uyarı yok); çok bantlı adım ya da başka bir iç adım hata verirse o adım atlanır; saçın dokusu yapılamazsa saç vertex renkli, kulağınki yapılamazsa kulak fotoğrafların dokusuyla kalır; doku çökerse yalnız ön izdüşüm + dolgu. **Gri mesh asla çıkmaz** | `SEGMENTATION_MISSING`, `TEXTURE_DEGRADED`, `TEXTURE_FALLBACK` |
| export | GLB (`head` + varsa `hair` düğümü) + metadata + zip | zip atlanır; GLB ve metadata her zaman yazılır. Saçlı GLB yazılamazsa saçsız yazılır | `HAIR_NOT_USED` |
| fotoğraf kontrolleri | MediaPipe + YOLO-seg (gözlük, burun kapalı, alın). Hepsi uyarıdır, üretimi durdurmaz | YOLO yoksa alın için MediaPipe saç maskesine bakılır, gözlük ve burun kontrolü atlanır. Model hiç yoksa `/validate` uyarısız döner; akış etkilenmez | `/api/health → components` |

## Çalıştırma ortamları

- **Yerel (varsayılan):**
  - `make dev` geliştirme içindir; `make demo` tek porttan sunar.
  - Fotoğraflar cihazdan çıkmaz.
- **Docker (kurum içi kurulum):**
  - Tek imaj, tek port (`docker compose up -d --build`). `make demo` düzeninin aynısıdır: derlenmiş arayüz + API.
  - İnternetsiz makineye imaj dosyasıyla taşınır. İş verileri `burun-veri` volume'unda durur. Ayrıntı: [docker.md](docker.md).
- **Colab:** yedek backend 6 Aralık 04:50'de kesildi. Test yerelde koşar (`PLAN.md` §15).
