# Proje Raporu: Fotoğraftan Kişiye Özgü 3D Burun Simülasyonu

Marmara Bölgesi Yapay Zekâ Hackathonu × Pro Sicht, 5–6 Aralık 2026. Takım: Eren (kaptan), Ayhan, Arda, Anıl.

> **Taslak (6 Aralık 05:00).** Sahip: Eren. `_X_` ile işaretli yerler prova ve test ölçümleriyle doldurulacak. Teslim biçimi PDF'tir; PDF `docs/report/` altında üretilir ve gitignored'dır. Takımın tam adları PDF'ten önce eklenir. PDF'e çevirmeden önce bu kutu silinir.

## 1. Özet

Telefonla çekilmiş üç fotoğraftan (ön, sağ ~45°, sol ~45°) kişiye özgü, dokulu bir 3D kafa modeli üreten ve burnun 12 araçla mm ya da derece cinsinden düzenlenmesini sağlayan bir web uygulaması geliştirdik. ±90° profil fotoğrafları ve kısa bir video isteğe bağlıdır; verildiklerinde burun şekline ve dokuya katkı verirler. Yöntem, MediaPipe yüz noktalarını FLAME 2023 parametrik kafa modeline tüm görünümlerde birlikte oturtmaya dayanır. Metrik ölçek iris çapından gelir. Burun bölgesi profil silüeti ve yoğun burun noktalarıyla vertex düzeyinde inceltilir. Doku, fotoğrafların görünürlük ve açıya göre ağırlıklandırılmış izdüşümüyle UV atlasına pişirilir. Öncesi ve sonrası 6 standart görünümde yan yana, perde, ölçüm çizgileri, mm fark haritası ve fotoğraf–model bindirmesiyle karşılaştırılır. Sonuç GLB/OBJ, değişiklik JSON'u ve tek sayfalık pafta olarak dışa aktarılır. Tüm işlem yerel makinede yapılır; ücretli ya da kapalı bir 3D üretim API'si kullanılmaz. Demo makinesinde (Windows dizüstü, yalnız CPU) Kişi 1 için yüklemeden düzenlenebilir modele geçen süre 13,8 sn'dir; üç kişide dokuz ölçüm turunun en kötüsü 22,8 sn'dir.

## 2. Problem ve hedefler

Rinoplasti danışmanlığında hasta, ameliyat sonrası burnunu kendi yüzünde görmek ister. Hedefimiz, uzman ekipman gerektirmeden telefon fotoğraflarından kişinin **kendi** burnunu taşıyan, ölçülebilir biçimde düzenlenebilen bir 3D model üretmekti.

**Yarışma isterleri ve karşılıkları**

| Kod | İster | Karşılığı |
|---|---|---|
| F1 | 3 zorunlu fotoğraf yükleme | Etiketli alanlar ve poz çizimi; toplu bırakmada açı yaw'dan tahmin edilir |
| F2 | Uygunsuz fotoğrafta anlaşılır uyarı | 11 uyarı kodu: yüz yok, birden fazla yüz, yanlış poz, sağ/sol karışık, bulanık, ışık, küçük yüz, ifade, gözlük, burun kapalı, alın kapalı. Uyarılar üretimi kilitlemez |
| F3 | Kişiye özgü 3D kafa ve burun | Çok açılı FLAME oturtma + burun ince ayarı (§3.2, §3.3) |
| F4 | Fotoğraflardan ten dokusu | Çok görünümlü UV izdüşümü (§3.5) |
| F5 | Döndürme ve yakınlaştırma | Fare ve dokunma (three.js) |
| F6 | 6 temel araç, mm/derece | §3.6, "temel" araçlar |
| F7 | Araç seçilince referans görünüm | Her aracın tanımında referans görünüm var |
| F8, F9 | Yan yana ve perde karşılaştırma | Karşılaştırma ekranı; iki görüntüleyici ortak kamerayı izler |
| F10 | 6 standart görünüm | Ön, sağ/sol 45°, sağ/sol 90°, alt |
| F11 | Sıfırla, geri al, ileri al | Düzenleme geçmişi |
| F12 | Dokulu GLB (+OBJ) ve değişiklik JSON'u | §3.8 |
| F13 | Video ile üretim (+5) | §3.4 |
| F14 | 6 ek araç | §3.6, "ek" araçlar |
| F15 | Ölçüm çizgileri | 12 ölçüm (§3.7) |
| F16 | mm fark haritası | Renkli sapma haritası, lejantta en büyük sapma |
| F17 | Tek sayfa pafta | 6 görünüm öncesi/sonrası, PNG ve PDF |
| F18 | Üretim süresinin gösterilmesi | Canlı kronometre; aşama süreleri `metadata.json`'da |
| F19 | Mobil uyumlu arayüz | Dar ekranda dikey yerleşim |
| Ek | Fotoğraf–model bindirme | Model, fotoğrafın kendi kamerasından fotoğrafın üstüne çizilir (§3.7) |

**Başarı ölçütleri**
- **Benzerlik:** burun, kişinin fotoğraflarına oturmalı. Kanıt: bindirme görünümü ve profil kontur hatası (§5).
- **Ölçü doğruluğu:** kaydırıcıdaki mm değeri modelde aynen uygulanmalı (§5.3).
- **Dayanıklılık:** Kişi 1'in modeli her koşulda çıkmalı. Her aşamanın bir yedek yolu var (§4.3).
- **Süre:** yarışma sınırı kişi başına 10 dk. 6 Aralık 02:00'de hız bütçesini kaldırıp kaliteyi öne aldık; süre ölçülür ve raporlanır.

## 3. Yöntem

### 3.1 Girdi ve uygunluk kontrolü

- **Okuma:** EXIF yönü uygulanır, HEIC açılır, uzun kenar 1600 px'e küçültülür. EXIF'teki 35 mm eşdeğer odak uzaklığı kamera başlangıcı olarak kullanılır.
- **Yüz noktaları:** MediaPipe Face Landmarker her fotoğrafta 478 nokta, baş pozu (yaw, pitch, roll) ve ifade katsayılarını (blendshape) verir.
- **Kontroller** yükleme anında, alan başına yapılır ve hepsi uyarıdır:
  - Poz: ön |yaw| ≤ 18°, çapraz 15–68° doğru yönde, profil |yaw| ≥ 40°. Sağ ve sol yer değiştirmişse arayüz yerlerini değiştirmeyi önerir.
  - Bulanıklık: yüz kırpıntısında Laplacian varyansı < 10. Işık: düşük parlaklık ya da yüzün iki yarısı arasında denge bozukluğu. Küçük yüz: yüz yüksekliği görüntünün %22'sinden ya da 150 px'ten az.
  - Gözlük, burun kapalı, alın kapalı: kendi eğittiğimiz YOLO26s-seg modeli (7 sınıf). Model yoksa alın için MediaPipe saç maskesine bakılır; akış modele bağlı değildir.
- Eşikler FEI veri seti ve takım ölçümleriyle ayarlandı.

### 3.2 Çok açılı FLAME oturtma

- **Model:** FLAME 2023 Open; sabit topolojili parametrik kafa, 5023 vertex, 9976 üçgen.
- **Nokta gömmesi:** MediaPipe noktalarını FLAME yüzeyine bağlayan barycentric gömmeyi kendimiz ürettik. Lisans belirsizliği olmasın diye hazır bir gömme dosyası kullanmadık: FLAME şablonunun anatomik noktaları, simetri eşlemesi ve ince plaka spline (TPS) ile gömme kuruldu. Ardından 89 kişilik bir kalibrasyon setinde (ön ve iki çapraz görünüm, stereo ışın üçgenlemesi) gerçek yüzlerdeki konumlara göre düzeltildi.
- **Kayıp:** tüm görünümlerin yeniden izdüşüm hatası, yüz kutusunun köşegenine göre normalize edilmiş ağırlıklı Huber kaybıyla birlikte toplanır. Nokta ağırlıkları: burun 3,0, göz ve dudak 1,5, yüz konturu 0,5.
- **İki aşama** (Adam):
  1. Yalnız kamera pozları, 120 adım.
  2. Ortak şekil β, ifade ψ, çene, ölçek ve kamera ince ayarı birlikte, 180 adım. Tüm görünümler aynı şekli paylaşır, her görünümün kendi kamerası olur.
- **Metrik ölçek:** öne yakın fotoğraflarda (|yaw| ≤ 20°) her gözün iris çapı 11,7 mm kabul edilir. Gözün kendi derinliğiyle izdüşen iris çapı ile ölçülen piksel çapı arasındaki fark bir kayıp terimidir. Şablona çekme bilerek zayıf tutuldu; ölçeği iris belirler.
- **Kanonik hizalama:** sonuç +Y yukarı, +Z ileri, +X kişinin solu olacak biçimde hizalanır; birim metredir.
- **Profil yedeği:** MediaPipe'ın yüz bulamadığı profilde kendi eğittiğimiz YOLO26s-pose modeli 18 burun/yüz noktası verir.

### 3.3 Burun ince ayarı

FLAME'in şekil uzayı burnu ortalamaya çekme eğilimindedir. Bu yüzden oturtmadan sonra yalnız burun bölgesindeki vertex'ler serbest bırakılır.

- **Değişkenler:** burun bölgesinde vertex ofsetleri. İki halkalık yumuşak geçiş bölgesi var, dışarıda ofset sıfırdır.
- **Hedefler:**
  - Tüm görünümlerdeki yoğun burun noktaları.
  - ±90° profil silüeti: kişi segmentasyonundan alından çeneye ön kontur çıkarılır. Profil kamerası önce burun **dışındaki** noktalarla (glabella, nasion, üst dudak) hizalanır; böylece burnun farkı ölçeğe gömülmez. Ardından nasion–subnasale arasındaki gerçek burun eğrisi, mesh'in izdüşen sırt ve uç hattıyla eşleştirilir. Her 1,5 mm'lik satır bandında yalnız en öndeki nokta silüeti oluşturur.
  - Ön görünümde kanat genişliği.
- **Düzenlileştirme:** diferansiyel Laplace pürüzsüzlüğü, ofset büyüklüğü ≤ 12 mm, üst dudak geçişinde sönüm. 90 adım.
- **Güvenlik:** ince ayar başarısız olursa ya da profil kontur hatasını 0,5 mm'den fazla büyütürse sonucu atılır, oturtulmuş burun kalır.

### 3.4 Video (+5)

- Video, zaman ekseninde 24 dilime bölünür ve her dilimden en net kare (Laplacian varyansı) seçilir. Çözme süresi 60 sn ile sınırlıdır. Telefon videolarındaki döndürme, MP4/MOV başlığındaki matristen okunup elle uygulanır.
- Yüz noktaları bulunan kareler yaw açısına göre 7 açı kutusuna dağıtılır: 0°, ±25°, ±45°, ±65° civarı. Her kutudan en iyi kare, fotoğraflar arasındaki açı boşluklarını doldurur.
- Seçilen kareler oturtmaya 0,75 görünüm ağırlığıyla, dokuya ise birer kamera olarak girer. Video okunamazsa akış videosuz sürer.

### 3.5 Doku

- **UV atlası:** sabit topoloji için bir kez hesaplanır (xatlas). Doku 2048 × 2048 px'tir.
- **İzdüşüm:** her texel'in 3D noktası her kameraya izdüşürülür. Görünürlük Open3D ışın izlemeyle sınanır. Ağırlık = görünürlük × max(0, n·v)⁴ × kenar sönümü (görüntü kenarına 24 px'ten yakın izdüşümler sönümlenir). Yüzeye dik bakan görünüm baskın olur.
- **Bölge kuralları (FLAME):** ağırlıklar harmanlamadan önce düzeltilir.
  - Kişi maskesi (MediaPipe) kenardan 5 px aşındırılıp 12 px yumuşatılır; arka plan duvarı dokuya sızmaz.
  - Göz, kapak, kaş, burun delikleri ve dudakta ön görünüm kilidi: ön görünümün ağırlığı 6 katına çıkar, diğerleri %4'e iner. Çapraz görünümün kayması çift kaş ya da çift dudak çizgisi bırakmaz.
  - Kulakta en dik gören görünüm baskındır; 45° ve 90° üst üste binip çift kulak yapmaz.
  - Göz küresi yalnız göz açıklığının içinden, kapak yalnız dışından örneklenir (açıklık MediaPipe kapak konturundan).
  - Burun deliğinin iç cebi hiçbir fotoğraftan örneklenmez; rengi çevresindeki ciltten ortam örtmesiyle koyulaştırılarak üretilir.
  - Hiçbir fotoğrafın görmediği kafa arkası, tepe ve ense, kişinin saç ve boyun renginden tohumlanır.
  - Her kural ayrı ayrı hata yakalar; bir kural çalışmazsa yalnız o kural atlanır.
- **Harmanlama:** ağırlıklı ortalama. Hiçbir fotoğrafın görmediği bölgeler ve UV adalarının çevresi push-pull dolgusuyla komşu renklerden doldurulur. Bu sayede gri ya da boş bölge kalmaz.
- **Renk eşitleme (isteğe bağlı):** görünümler arası ışık farkı, örtüşen UV bölgesinde L\*a\*b\* uzayında kazanç (L için 0,7–1,4) ve kaydırma (a, b için ≤ 12) ile eşitlenir. Örtüşme 500 texel'den azsa o görünümde atlanır. Varsayılanı _X_ (dev setinde gözle kontrolden sonra karar verilecek).
- **Çok bantlı harmanlama (isteğe bağlı):** her görünümün renk haritası UV uzayında Laplacian piramidine, normalize ağırlıkları Gauss piramidine ayrılır ve seviye seviye toplanır (Burt ve Adelson, 1983). Renk ve ışık farkı geniş bir bantta (2048 px'te ~64 texel), gözenek ve kirpik gibi ince ayrıntı dar bantta karışır. Böylece görünümün değiştiği yerde dikiş kalmaz ve ayrıntı bulanıklaşmaz. Göz, kaş, dudak ve burun deliğinde ince ayrıntı yalnız ön görünümden gelir. Görünüm haritaları tek tek işlenip birikimli toplandığından bellek görünüm sayısından bağımsızdır (2048 px'te ~240 MB). Adım hata verirse ağırlıklı ortalama kalır. Ek süre 2048 px'te 3 görünümle ~1,5 sn, video dahil 17 görünümle ~7 sn. Varsayılanı _X_.

### 3.6 Deformasyon araçları

Araçlar FLAME'in sabit topolojisi üzerinde bir kez tanımlanmış burun bölgeleriyle çalışır; böylece her kişide aynı davranır. Deformasyon FLAME vertex'lerinde hesaplanır ve `vertex_map` ile GLB vertex'lerine dağıtılır; UV dikişlerinde yırtılma olmaz. Her araçta **en büyük yer değiştirme = kaydırıcı değeri**dir; genişlik araçlarında toplam genişlik değişimi esas alınır.

| Araç | Birim | Aralık | Düzey |
|---|---|---|---|
| Burun sırtı kemeri | mm | −4 … +2 | temel |
| Burun ucu çıkıklığı | mm | −4 … +4 | temel |
| Burun ucu kalkıklığı | derece | −15 … +15 | temel |
| Burun ucu genişliği | mm | −3 … +1 | temel |
| Kanat tabanı genişliği | mm | −4 … +2 | temel |
| Burun sırtı genişliği | mm | −2 … +2 | temel |
| Burun kökü | mm | −3 … +3 | ek |
| Burun uzunluğu | mm | −5 … +5 | ek |
| Delikler arası köprü | mm | −3 … +3 | ek |
| Kanat açıklığı | mm | −2 … +2 | ek |
| Eğrilik düzeltme | % | 0 … 100 | ek |
| Uç üstü çukurluğu | mm | −2 … +2 | ek |

Her araç tek bir ölçümü değiştirir. Örneğin kanat tabanı genişliği ile kanat açıklığı (al–al) ayrı araçlardır; böylece kaydırıcıdaki değer ölçüm panelinde doğrudan doğrulanabilir.

### 3.7 Ölçümler ve karşılaştırma

- **12 ölçüm:** alın–burun açısı, burun–dudak açısı, burun ucu çıkıklığı, uç çıkıklığı oranı (Goode), burun uzunluğu, sırt kemeri yüksekliği, orta hattan sapma, kanat genişliği, burun sırtı genişliği, burun ucu genişliği, kanat tabanı genişliği, delikler arası köprü uzunluğu. Öncesi, sonrası ve fark tabloda gösterilir; çizgiler model üstünde görünür.
- **Karşılaştırma:** yan yana ve perde kipleri. İki görüntüleyici ortak kamerayı izler; hangi taraf çevrilirse öteki onu takip eder.
- **Fark haritası:** sonrası ile öncesi arasındaki yüzeye dik sapma, mm cinsinden renklendirilir; lejantta en büyük sapma yazar.
- **Fotoğraf–model bindirme:** model, oturtmada bulunan kamera (K, R, t) ile fotoğrafın üstüne çizilir. Sunucu, oturtmada kullanılan işlenmiş görüntüyü verir; görüntünün boyutu kameranın dayandığı boyutla birebir aynıdır. Bindirme, burnun gerçekten kişinin fotoğrafına oturduğunu gözle doğrulamayı sağlar.

### 3.8 Dışa aktarma

- **Orijinal model:** dokulu GLB 2.0 ve OBJ/MTL/PNG arşivi. GLB yazıcısı yalnız numpy kullanır; bu, son yedek yoldur.
- **Değişiklik JSON'u:** sıfır olmayan araçlar ve değerleri, birimler, araç aralıkları, referans görünüm, ölçümlerin öncesi/sonrası ve onaylanan her değişikliğin zaman sıralı geçmişi.
- **Pafta:** 6 görünümde öncesi/sonrası, PNG ve PDF.
- **`metadata.json`:** `vertex_map`, kameralar, burun noktaları (pivot), aşama süreleri ve uyarılar.

## 4. Uygulama

### 4.1 Mimari

```
Tarayıcı (React + three.js)                       Backend (FastAPI + PyTorch, yerelde)
  Yükleme: 3 foto + isteğe bağlı profil + video ─► io: EXIF, HEIC, yeniden boyut, video kareleri
  Uygunluk uyarıları                     ◄─────── quality: MediaPipe + kontroller + YOLO26s-seg
  İlerleme + süre                        ◄─────── fitting: çok açılı FLAME → burun ince ayarı
                                                   texture: UV izdüşümü + görünürlük + harmanlama + dolgu
  12 araç (TypeScript deformasyon motoru) ◄────── export: dokulu GLB + vertex_map + kameralar + süreler
  Karşılaştırma · ölçüm · fark haritası · bindirme · pafta · dışa aktarma
```

- **Backend:** Python 3.11, FastAPI, PyTorch (oturtma), MediaPipe, OpenCV, Open3D, xatlas. Ağır iş kuyrukta yürür; arayüz iş durumunu yoklar. Sunucu açılırken ısınma yapılır (MediaPipe, torch, FLAME şablonu, gömme, UV atlası); bunlar kişi başına süreye girmez.
- **Frontend:** TypeScript (strict), React, three.js (React Three Fiber), Mantine, zustand. Arayüz metinlerinin tamamı Türkçedir.
- **API:** `POST /api/validate` (tek fotoğraf kontrolü), `POST /api/reconstruct` (üretimi başlatır), `GET /api/jobs/{id}` (durum), `GET /api/jobs/{id}/{model.glb, metadata.json, export.zip}`, `GET /api/jobs/{id}/photos/{alan}.jpg` (bindirme görüntüsü), `DELETE /api/jobs/{id}` (verileri siler). Sözleşme: `docs/api.md`.

### 4.2 Çalıştırma ortamları

- **Yerel (varsayılan):** `make demo` ile tek port. GPU şart değildir; NVIDIA (CUDA) ya da Apple Silicon (MPS) varsa kullanılır.
- **Docker (kurum içi kurulum):** tek imaj, tek port. Çalışırken internet gerekmez; imaj dosyasıyla internetsiz makineye taşınabilir.

### 4.3 Dayanıklılık: yedek yollar

Yarışma kuralı gereği Kişi 1'in modeli çıkmazsa takım puan alamaz. Bu yüzden her aşama hata yakalar ve bir sonraki aşamaya kullanılabilir bir sonuç verir.

| Aşama | Başarısız olursa |
|---|---|
| Girdi | İsteğe bağlı dosya atlanır; zorunlu dosya okunamıyorsa kullanıcıya Türkçe hata döner |
| Yüz noktaları | Yüz bulunamayan görünüm oturtmadan çıkar; profilde silüet kullanılır. Ön fotoğrafta yüz yoksa üretim yine sürer, uyarı döner |
| Oturtma | Hiçbir görünüm oturmazsa ortalama FLAME + varsayılan kamera; sonuç akla yatkın değilse (NaN, kafa boyu 10–45 cm dışında) yer tutucu kafa |
| Burun ince ayarı | Atlanır, oturtulmuş burun kalır |
| Doku | Renk eşitleme, bölge kuralı ya da çok bantlı adım hata verirse yalnız o adım atlanır; doku çökerse yalnız ön izdüşüm + dolgu. Gri mesh çıkmaz |
| Dışa aktarma | Arşiv atlanır; GLB ve metadata her zaman yazılır |

### 4.4 Test

- **Otomatik testler:** backend'de pytest (API akışı, EXIF/HEIC, video, doku, oturtma), frontend'de vitest (deformasyon motoru, ölçümler, fark haritası, bindirme, dışa aktarma). 6 Aralık 06:00 itibarıyla backend 165 test (FLAME'siz makinede 12'si atlanıyor), frontend 358 test geçiyor. Testler yüz verisi kullanmaz; sentetik görüntülerle çalışır.
- **Kural:** her birleştirmeden önce bütün testler ve tip kontrolü koşulur.

## 5. Sonuçlar

### 5.1 Test kişileri

Ölçüm: Prova R1 (6 Aralık), geliştirme setinden 3 kişi, kişi başına 3 tur, demo makinesinde. Hiçbir tur başarısız olmadı.

| Kişi | Girdi | Süre (sn): medyan (en kötü) | Gözlem |
|---|---|---|---|
| Kişi 1 | 3 foto + 2 profil + video (8,3 sn) | 19,2 (19,8) | topoloji FLAME2023 · video karesi 3 · uyarılar: yok |
| Kişi 2 | 3 foto + 2 profil + video (7,7 sn) | 16,6 (20,9) | topoloji FLAME2023 · video karesi 6 · uyarılar: yok |
| Kişi 3 | 3 foto + 2 profil + video (7,3 sn) | 17,3 (22,8) | topoloji FLAME2023 · video karesi 5 · uyarılar: yok |

Ekran görüntüleri: _X_ (yalnız izinli görseller).

### 5.2 Aşama süreleri ve donanım

| Aşama | Süre (sn): medyan (en kötü) |
|---|---|
| io | 0,72 (0,88) |
| landmarks | 0,25 (0,28) |
| fitting | 5,42 (5,81) |
| nose_refine | 1,94 (2,55) |
| texture | 8,87 (13,36) |
| export | 0,59 (0,68) |
| **Toplam** | **17,9 (22,8)** |

Tablo §5.1'deki 9 turun birleşimidir. Medyanlar aşama başına ayrı alındığından toplam, satırların toplamına tam eşit değildir. En uzun aşama doku pişirmedir. Ölçümde doku 2048 px'ti; renk eşitleme ve çok bantlı harmanlama kapalıydı.

- **Uçtan uca (sunucu üzerinden, Kişi 1, 1 tur):** yükleme 0,03 + işlem 13,48 + indirme 0,07 = 13,8 sn.
- **Donanım:** Windows dizüstü, _X_ işlemci (28 mantıksal çekirdek), 13,7 GB RAM. GPU gerekmez: oturtma ve burun ince ayarı binlerce küçük işlemden oluştuğu için CPU'da GPU'dan hızlı koşar.
- **Ön hazırlık (süreye dahil değil):** sunucu açılışında ısınma en çok 7,1 sn.

### 5.3 Doğruluk

- **Kaydırıcı = model:** birim testleri her araç için en büyük yer değiştirmenin kaydırıcı değerine ±%1 içinde eşit olduğunu, ayna çiftlerinin simetrik kaldığını, bölge dışında hareket olmadığını ve komşu vertex'ler arasında basamak oluşmadığını doğrular.
- **Bağımsızlık (FLAME modelinde ölçüm):** kanat tabanı genişliği aracı −3 mm → kanat tabanı genişliği −3,00 mm, kanat genişliği (al–al) yalnız −0,03 mm. Kanat açıklığı aracı ±2 mm → kanat genişliği ±1,99 mm.
- **Fark haritası:** öne/arkaya iten araçlarda (uç çıkıklığı, burun uzunluğu, kemer, köprü, uç üstü, kök) haritanın tepe değeri kaydırıcı değerine eşittir.
- **Profil kontur hatası:** _X_ mm (burun ince ayarı öncesi _X_ mm).
- **Mutlak ölçek:** iris varsayımına bağlıdır; insanlarda iris çapının yaklaşık ±%5 değiştiği bilinmektedir.

## 6. Lisanslar ve kişisel veri

**Lisanslar.** Tam liste README'de ve `THIRD_PARTY_LICENSES.md` içindedir.
- **Ticari kullanıma açık çekirdek:** MediaPipe (Apache-2.0), FLAME 2023 Open (CC-BY-4.0, atıf), PyTorch, NumPy, SciPy, OpenCV, Open3D, xatlas, FastAPI, three.js, React ve diğer arayüz kütüphaneleri (MIT, BSD, Apache).
- **Ticari kullanıma kapalı ya da ek lisans gerektiren (✖):**
  - Ultralytics YOLO26 (AGPL-3.0; ticari kullanımda Enterprise lisansı gerekir).
  - Eğitim ve kalibrasyon verileri: CelebAMask-HQ, AFLW2000-3D, FEI (ticari olmayan araştırma), AxonData örnek seti (CC BY-NC 4.0), BIWI (yalnız geliştirmede eşik ölçümü).
  - Bu verilerle kalibre edilen MediaPipe→FLAME gömmesi.
- YOLO modelleri bir ayarla (`BURUN_ENABLE_CLASSIFIERS=false`) kapatılabilir; çekirdek akış onlara bağlı değildir.
- Ücretli ya da kapalı bir 3D üretim/rekonstrüksiyon API'si kullanılmadı.

**Kişisel veri.** Yüz fotoğrafları kişisel veridir (Yarışma Raporu §10.4).
- Fotoğraf ve videolar yalnız yerel makinede işlenir; buluta, GitHub'a ya da üçüncü taraf servise yüklenmez. Bulut yedek ortamı (Colab) bu yüzden kullanılmadı.
- Fotoğraf, video ve veri klasörleri git dışındadır; commit öncesi kancası bu dosyaların commit edilmesini engeller.
- Uygulamadaki "Verilerimi sil" düğmesi bir işe ait tüm girdi ve çıktıları siler. Bindirme görüntüsü diske ayrı bir kopya yazmadan, istek geldiğinde girdiden üretilir ve tarayıcıda önbelleğe alınmaz.
- Geliştirmede hata ayıklama sayısal çıktıyla yapıldı; kodlama asistanlarına yüz görüntüsü gösterilmedi.
- Etkinlik sonunda `make purge` tüm yerel kişisel verileri siler.

## 7. Sınırlar ve gelecek çalışmalar

**Sınırlar**
- FLAME'in kafa derisi saç hacmini taşımaz; saç dokuda düz bir yüzey olarak görünür.
- Işık ve gölge dokuya gömülüdür; ışık ayrıştırma (albedo) yapılmadı.
- Görünümler arası dikişleri renk eşitleme ve çok bantlı harmanlama yumuşatır, ama fotoğraflar arasındaki ışık farkının kendisi dokuda kalır.
- Mutlak ölçek iris varsayımına bağlıdır (±%5).
- Kulak ve boyun ayrıntısı sınırlıdır.
- Ticari kullanım için YOLO modellerinin ve kalibrasyon verisinin lisanslanması ya da değiştirilmesi gerekir.

**Daha fazla süreyle**
- Diferansiyel render ile fotometrik ince ayar.
- Işık ayrıştırma.
- Saç modeli.
- Burun için daha yoğun nokta modeli.
- Cerrahi tekniğe göre birkaç aracı birlikte süren hazır ayarlar (ör. taban daraltma ile kanat genişliği).

## 8. Takım ve görev dağılımı

| Üye | Rol | Sorumluluk |
|---|---|---|
| Eren | Kaptan, backend ve entegrasyon | API ve iş yönetimi, girdi okuma ve video kareleri, doku, dışa aktarma, akış yönetimi ve yedek yollar, teslim |
| Ayhan | ML ve 3D rekonstrüksiyon | Yüz noktaları, uygunluk kontrolleri, segmentasyon, FLAME oturtma, burun ince ayarı, YOLO eğitimleri, gömme kalibrasyonu |
| Arda | Frontend | Ekran akışı, yükleme ve uyarılar, düzenleme paneli, karşılaştırma ekranı, dışa aktarma, pafta |
| Anıl | Frontend 3D motoru | Görüntüleyici ve kameralar, deformasyon motoru ve burun bölgeleri, ölçümler, fark haritası, bindirme |

Çalışma düzeni: her iş ayrı bir dalda yapıldı ve küçük PR'larla birleştirildi. Her birleştirmeden önce bütün testler koşuldu. Dosya sahipliği ve paylaşılan sözleşmeler (API, koordinat çerçevesi, değişiklik JSON'u) kickoff'ta donduruldu.

## Kaynakça

- Li, T., Bolkart, T., Black, M. J., Li, H., Romero, J. (2017). Learning a model of facial shape and expression from 4D scans. *ACM Transactions on Graphics*, 36(6).
- Burt, P. J., Adelson, E. H. (1983). A Multiresolution Spline with Application to Image Mosaics. *ACM Transactions on Graphics*, 2(4).
- Lugaresi, C. vd. (2019). MediaPipe: A Framework for Building Perception Pipelines. arXiv:1906.08172.
- Ablavatski, A. vd. (2020). Real-time Pupil Tracking from Monocular Video for Digital Puppetry. arXiv:2006.11341. (İris çapı 11,7 mm varsayımı.)
- Lee, C.-H., Liu, Z., Wu, L., Luo, P. (2020). MaskGAN: Towards Diverse and Interactive Facial Image Manipulation. *CVPR*. (CelebAMask-HQ)
- Zhu, X., Lei, Z., Liu, X., Shi, H., Li, S. Z. (2016). Face Alignment Across Large Poses: A 3D Solution. *CVPR*. (AFLW2000-3D)
- Thomaz, C. E., Giraldi, G. A. (2010). A new ranking method for principal components analysis and its application to face image analysis. *Image and Vision Computing*, 28(6). (FEI yüz veri seti)
- Fanelli, G., Dantone, M., Gall, J., Fossati, A., Van Gool, L. (2013). Random Forests for Real Time 3D Face Analysis. *IJCV*, 101(3). (BIWI Kinect Head Pose)
- Zhou, Q.-Y., Park, J., Koltun, V. (2018). Open3D: A Modern Library for 3D Data Processing. arXiv:1801.09847.
- Ultralytics YOLO (yazılım). https://github.com/ultralytics/ultralytics
- xatlas (yazılım). https://github.com/jpcy/xatlas
