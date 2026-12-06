# Hackathon Planı: Fotoğraftan 3D Burun Simülasyonu (Hedef: 1.lik)

> **Takımın ortak planı.** Son güncelleme: 5 Aralık 2026, 20:30 (Ayhan: ML ve veri hazırlığı işlendi, özet §15'te). Değişiklikler önce gruba duyurulur. Kurulum adımları §13'te, asistan kuralları `CLAUDE.md`'de.

## 0. Bağlam

- **Yarışma:** Marmara Bölgesi Yapay Zekâ Hackathonu × Pro Sicht, 5–6 Aralık 2026, Sakarya Üni. BBF.
- **Görev:** Telefonla çekilmiş 3 fotoğraftan (ön, sağ ~45°, sol ~45°) kişiye özgü, dokulu bir 3D kafa üretilecek. Burun, kaydırıcılarla mm/derece cinsinden düzenlenecek. Öncesi ve sonrası, 6 standart görünümde yan yana ve perde görünümüyle karşılaştırılacak. Sonuç GLB/OBJ ve değişiklik JSON'u olarak dışa aktarılacak.
- **Takvim:**
  - Başlangıç: 5 Aralık ~15:00.
  - **Kod dondurma: 6 Aralık 12:30** (≈21,5 saat kaldı).
  - Test üretimi 12:30–13:00. Ekran kaydı teslimi 13:00.
  - Sunumlar 13:30–16:00, takım başına **en fazla 5 dk**.
- **Ekip:**

  | Kişi | Rol |
  |---|---|
  | Eren | Kaptan, backend ve entegrasyon |
  | Ayhan | ML / veri |
  | Arda | Frontend / web 3D |
  | Anıl | Frontend / web 3D |

- **Kaynaklar:**
  - Ultralytics: 3 hesap × 5 $ kredi.
  - 2 Colab Pro hesabı (~400 CU).
  - Eren'in Mac'i: Apple M1, 8 GB RAM, Node 26, sistemde Python 3.9.
  - Ayhan'ın laptop'u: Windows 11, NVIDIA RTX 4060 Laptop (8 GB VRAM), CUDA 12.8. Demo makinesi adayı; karar CP3'te süre ölçümüyle verilir.
- **Repo:** https://github.com/erenkendir722/3d-model-hackathon
- **Not:** `deck.prosicht.com/v/12gii1pd2r` JavaScript ile çalışan bir slayt görüntüleyicisi olduğu için içeriği okunamadı. İçinde PDF'te olmayan bir bilgi varsa (program saati, jüri formu vb.) metnini yapıştırın, plana işlerim.

### TL;DR
1. **Kalite öncelikli, süre bütçesi yok** (6 Aralık 02:00 kararı; önceki hedef ≤30 sn idi). Akış: MediaPipe → FLAME'e çok açılı oturtma → burun ince ayarı → doku izdüşümü. Süre ölçülür ama yalnız bilgi içindir; tek kesin sınır Kişi 1 için 10 dk.
2. **Burun kişinin kendi burnu olacak.** 3–5 fotoğraf ve video karelerindeki yoğun burun noktaları ile ±90° profil silüeti kullanılacak.
3. **Yalnız yerel.** Sebebi kişisel veri kuralı ve ağ riski. Colab yedeği 6 Aralık 04:50'de kesildi (§15).
4. **Önce tüm Must'lar (01:00), ardından tüm nice-to-have'ler (10:30 özellik dondurma).** Bonus hedefi 35/35.
5. **Görev dağılımı.**

   | Kişi | Sorumluluk |
   |---|---|
   | Eren | API, doku, dışa aktarma, teslim |
   | Ayhan | Ultralytics, MediaPipe, FLAME oturtma |
   | Arda | Arayüz ekranları |
   | Anıl | 3D motoru, burun araçları, ölçümler |

6. **Çakışmayı önleme.** Herkesin kendi klasörü var. Her işten önce `git pull --rebase`, sonra `push` yapılır. Claude Code kancaları bunu otomatik hatırlatır.

---

## 1. Kazanma stratejisi

### Puan haritası (maks. 135 = 100 temel + 35 bonus)

| Kriter | Puan | Jüri neye bakıyor | Bizim cevabımız |
|---|---|---|---|
| A. Benzerlik & gerçekçilik | 40 | A1 tanınırlık, A2 doku (dikişsiz), A3 profil burun, A4 ön/alt burun, A5 bütünlük. Her biri 0–4 seviye. | Çok açılı FLAME oturtma + profil silüetiyle burun ince ayarı + 5 görünüm ve video karelerinden doku harmanlama |
| B. Burun araçları | 30 | 6 temel araç (24 puan): çalışıyor mu, birim tutarlı mı, geçiş yumuşak mı, sonuç simetrik ve anatomik mi. Ek araçlar (6 puan). | 12 aracın hepsi. Birim testleriyle kanıtlanmış mm/derece doğruluğu. |
| C. Öncesi/sonrası | 20 | 6 görünüm, yan yana + perde, araca göre görünüm, ölçüm çizgileri, fark haritası, pafta | Hepsi + **fotoğraf–model bindirme** (jüri modeli fotoğrafla aynı açıdan üst üste görür) |
| D. Sunum & derinlik | 10 | Anlatım, gerekçe, lisans beyanı, sınırlar, demo akıcılığı | 7 slayt, 2 prova, hazır jüri cevapları |
| Bonus hız | +5 / +10 / **+20** | Kişi 1 için yüklemeden düzenlenebilir modele süre: <5 / <3 / <1 dk. Ekran kaydından ölçülür. | Süre hedefi yok (02:00 kararı, kalite öncelikli); kademe ölçülen süreden çıkar, ekranda kronometre |
| Bonus video | +5 | Video fotoğraflarla birlikte kullanılıyor mu | Video kareleri hem oturtmaya hem dokuya girer; arayüzde "Video: N kare" rozeti |
| Bonus ek kişi | +5 × 2 | Kişi 2 ve 3: model 10 dk içinde çıkıyor, benzerlik ≥ "kabul edilebilir" | 3 kişi ~15 dk'da biter |

### Kırmızı çizgiler

- **Kişi 1'in modeli 10 dk içinde çıkmazsa takım hiç puan alamaz.** Akış asla çökmemeli; her aşamanın bir yedek yolu olmalı.
- Çıktı 2D görüntü ya da dokusuz (gri) mesh olursa A kriteri 0 puan alır.
- Ücretli veya kapalı 3D üretim/rekonstrüksiyon API'leri yasak. Kodlama asistanları serbest.
- Yüz fotoğrafları kişisel veridir: paylaşılmaz, internete yüklenmez, etkinlik sonunda silinir.
- Kullanılan her modelin lisansı sunumda belirtilir. Ticari kullanıma kapalı olanlar README'de ayrıca işaretlenir.
- Çekirdek akış yarışma süresince yazılmış olmalı. Hazır kütüphane ve şablon kullanmak serbest.

### Ana kararlar

1. **Hafif ve deterministik akış.**
   - Difüzyon, NeRF ve Gaussian splatting kullanmıyoruz. Bunlar dakikalar sürer ve mesh/araç uyumları zayıftır.
   - FLAME'in sabit topolojisi sayesinde burun bölgeleri **bir kez** tanımlanır ve araçlar her kişide aynı çalışır.
2. **Kişiye özgü burun.** Tek görüntüden şablon tahmini burnu ortalamaya çeker (PDF'teki uyarı). Bu yüzden şunları kullanıyoruz:
   - Tüm görünümlerdeki yoğun burun noktaları,
   - Profil silüeti,
   - Burun bölgesinde vertex düzeyinde ince ayar.
3. **Önce yerel, Colab yedek.** Akış CPU'da da çalışacak şekilde tasarlanır (FLAME ≈5k vertex, ağır model yok). Gerekçeler:
   - Test fotoğraflarını Colab'a göndermek "internete yükleme" sayılabilir.
   - Hackathon Wi-Fi'ı ve tünel kopabilir.
   - Fotoğraf yükleme süresi hız bonusunu yer.

   Aynı kod Colab'da da çalışır. Test günü nerede koşacağımıza 01:00'de karar veririz; bu karar organizasyonun cevabına ve ölçülen sürelere dayanır.

   **6 Aralık 04:50 kararı:** test yerel makinede koşar, Colab yedeği kesildi. Akış FLAME'li makinede kişi başına ~10 sn sürüyor; 10 dk sınırı için uzak GPU gerekmiyor.
4. **Ultralytics kritik yolda değil.** İki model eğitiliyor (ayrıntı §8). Ağırlık yoksa ya da bayrak kapalıysa akış MediaPipe ile aynen çalışır.
   - **YOLO26s-seg (7 sınıf):** gözlük ve alın kapalı uyarıları (F2) ile dokuya giren saf ten maskesi.
   - **YOLO26s-pose (18 burun noktası):** MediaPipe'ın yüz bulamadığı açılarda (çoğunlukla profil) yedek burun noktaları.
   - Jürinin "Hazır modelin üzerine ne eklediniz?" sorusuna somut cevap olur.
   - 3D model eğitmiyoruz; PDF bunu beklemiyor ve 24 saatte risklidir.
5. **Organizasyona hemen sorulacaklar** (Eren, ilk 30 dk):
   1. Gizli test setini bulut GPU'da (Colab) işlemek veri kuralına aykırı mı?
   2. Test seti hangi formatta ve nasıl verilecek (JPEG/HEIC, MOV/MP4; USB mi link mi)? ±90° profil fotoğrafları test setinde de olacak mı?
   3. Yükleme paneli tam olarak ne zaman açılıp kapanıyor? Sunum ve rapor için son saat ne?
   4. 6 karakterlik takım kodumuz ne?
   5. Detaylı jüri formu paylaşılabilir mi?
   6. "Proje raporu" için bir format beklentisi var mı?
   7. Ekran kaydında sistem saatinin görünmesi yeterli mi?
   8. Sunumda kendi bilgisayarımızı mı bağlayacağız (HDMI/USB-C)?
6. **VGGT yalnız deney; kritik yolda değil.** Çok görüntülü derinlik, burun ince ayarına ek bir terim olabilir. Ama sabit topoloji vermez, Mac'te ve CPU'da pratik değildir ve süresi henüz ölçülmedi.
   - CP3'ten (01:00) sonra, yalnız CUDA varsa ve `BURUN_ENABLE_VGGT=true` ise denenir: bf16, en fazla 5–7 kare.
   - Akışa ancak profil kontur hatasını ölçülebilir biçimde düşürüyorsa girer. Süresi ölçülür (bilgi için).
   - Lisans: kod ticari kullanıma açık (askerî kullanım hariç). Ağırlıklardan yalnız **VGGT-1B-Commercial** (başvuru formuyla) ticari kullanıma açık; orijinal VGGT-1B ✖.

---

## 2. Gereksinim matrisi (PDF §5 + teslimler + ekstralar)

**Zorunlu gereksinimler (Must):**

| Kod | Gereksinim | Sahip | Hedef saat |
|---|---|---|---|
| F1 | 3 zorunlu fotoğraf yükleme (etiketli alanlar + poz çizimi) | Arda (UI), Eren (API) | 19:00 |
| F2 | Eksik/uygunsuz fotoğrafta anlaşılır uyarı (bulanık, yüz yok, poz yanlış, ışık, ifade, kadraj, gözlük, alın, burun kapalı) | Ayhan (kontroller), Arda (mesajlar) | 23:30 |
| F3 | Kişiye özgü 3D kafa, kişinin kendi burnu | Ayhan | 22:00 (v1), 02:30 (burun ince ayarı) |
| F4 | Fotoğraflardan alınan ten dokusu | Eren | 22:00 (v1), 05:00 (v2) |
| F5 | Fare ve dokunmayla döndürme/yakınlaştırma | Anıl | 17:00 |
| F6 | 6 temel araç, kaydırıcıda mm/derece değeri | Anıl (motor), Arda (panel) | 23:30 |
| F7 | Araç seçilince kamera referans görünüme geçer | Anıl | 01:00 |
| F8 | Öncesi/sonrası yan yana | Arda | 01:00 |
| F9 | Perde (kaydırmalı) karşılaştırma | Arda | 01:00 |
| F10 | 6 standart görünüm tek tıkla (ön, ±45°, ±90°, alt) | Anıl | 18:00 |
| F11 | Sıfırla ve geri al (ve ileri al) | Arda | 22:00 |
| F12 | Dokulu GLB (+ OBJ/MTL/PNG) ve değişiklik JSON'u | Eren (GLB), Arda (JSON) | 01:00 |

**İsteğe bağlı gereksinimler (Nice to have) ve kendi ekstramız:**

| Kod | Gereksinim | Sahip | Hedef saat |
|---|---|---|---|
| F13 | Video ile birlikte üretim (**+5**) | Ayhan (oturtma), Eren (kareler) | 02:30 |
| F14 | 6 ek araç | Anıl | 03:00 |
| F15 | Ölçüm çizgileri: alın–burun açısı, burun–dudak açısı, uç çıkıklığı, burun uzunluğu; önden orta hat ve genişlikler; alttan kanat tabanı ve köprü | Anıl | 04:30 |
| F16 | mm cinsinden renkli fark haritası | Anıl | 04:30 |
| F17 | 6 görünüm öncesi/sonrası tek sayfa pafta (PNG + PDF) | Arda (sayfa düzeni), Anıl (offscreen render) | 08:00 |
| F18 | Yüklemeden modele geçen sürenin ekranda gösterilmesi + canlı saat | Arda | 06:00 |
| F19 | Mobil uyumlu (responsive) arayüz | Arda | 08:00 |
| Ekstra | Fotoğraf–model bindirme görünümü (A3/A4 kanıtı) | Anıl | 09:30 |

**Teslimler ve hız:**

| Kod | Gereksinim | Sahip | Hedef saat |
|---|---|---|---|
| Teslim | README (kurulum, donanım, modeller + lisanslar, mimari), THIRD_PARTY_LICENSES, proje raporu (PDF), sunum (5–7 slayt), demo videosu (2–3 dk), üretim kaydı, modeller + JSON'lar | Eren (+ herkes) | 12:00–13:25 |
| Hız | Süre bütçesi yok (6 Aralık 02:00 kararı); süre ölçülür, yalnız bilgi için. Kesin sınır: kişi başına 10 dk (yarışma kuralı) | Eren + Ayhan | Ölçüm her merge'de |

---

## 3. Teknik mimari

### Akış

```
[Tarayıcı: React + three.js]                          [Backend: FastAPI + PyTorch (yerel; Colab yedek)]
Yükleme: 3 zorunlu + 2 profil + video ──POST──► io: EXIF döndürme, HEIC, yeniden boyut, video kare seçimi
  ↑ uygunluk uyarıları   ◄──/validate──         quality: MediaPipe + bulanıklık/ışık/poz/ifade/kadraj + YOLO-seg
İlerleme + kronometre    ◄──/jobs/{id}──        fitting: çok açılı FLAME oturtma → burun ince ayarı (silüet)
                                                 texture: UV izdüşümü + görünürlük + harmanlama + dolgu
Düzenleme: 12 araç (TS motoru) ◄─GLB+metadata── export: dokulu GLB + vertex_map + kameralar + süreler
Karşılaştırma: yan yana / perde / ölçüm / fark haritası / bindirme
Dışa aktarma: orijinal GLB (+OBJ) + değişiklik JSON + pafta PNG/PDF
```

### Teknoloji yığını

**Backend**
- Dil ve paket yönetimi: Python 3.11, `uv` ile.
- Sunucu: FastAPI + uvicorn.
- Hesaplama: PyTorch. Cihaz otomatik seçilir: CUDA → MPS → CPU. Windows'ta CUDA'lı torch için PyTorch cu128 indeksi gerekir (§13).
- MediaPipe Tasks: Face Landmarker (478 nokta, blendshape, baş pozu) ve Image Segmenter (kişi/saç maskesi). Yalnız Tasks API kullanılır; eski `mp.solutions` API'si mediapipe 1.x'te yok.
- Görüntü ve geometri: OpenCV, NumPy/SciPy, trimesh (GLB/OBJ), Open3D `RaycastingScene` (CPU'da görünürlük testi). pytorch3d ve nvdiffrast kullanılmaz; Windows'ta derleme sorunu çıkarırlar.
- Girdi okuma: OpenCV (video), pi-heif (HEIC).
- YOLO-seg / YOLO-pose çıkarımı: `ultralytics` (`ml` ekstrası) ya da ONNX + onnxruntime.

**Frontend**
- Vite + React + TypeScript.
- 3D: three.js + @react-three/fiber + drei.
- Arayüz: Mantine (bileşenler + dropzone). Durum yönetimi: zustand (geri al/ileri al geçmişi dahil).
- Pafta PDF'i için jsPDF. Testler için vitest.

**Çalıştırma**
- Geliştirme: `make dev` → backend :8000 + Vite :5173 (proxy ile).
- Demo: `make demo` → tek port; derlenmiş frontend'i FastAPI sunar.
- Uzak backend (ör. başka makinedeki Docker): frontend `VITE_API_BASE` ile bağlanır. Colab yedeği 6 Aralık 04:50'de kesildi.

### Modül şartnameleri

#### Fotoğraf kontrolü (`quality.py`, Ayhan)

**Hatalar (yükleme anında fotoğraf alanında kırmızı gösterilir):**
- Yüz bulunamadı.
- Birden fazla yüz var.
- Poz yanlış: ön için |yaw| ≤15°, çapraz için 25–65° doğru yönde, profil için ≥70° (MediaPipe başarısız olursa silüetle).
- Sağ ve sol yer değiştirmişse "yerlerini değiştirelim mi?" önerisi.

**Üretimi yalnız şunlar durdurur** (`/reconstruct` → HTTP 400):
- Zorunlu fotoğraf eksik ya da okunamıyor (`MISSING_PHOTO`, `UNSUPPORTED_FILE`).

Diğer hatalarda akış kendi yedeğini uygular ve durumu `warnings`'e yazar:
- Ön fotoğrafta yüz yok (`FACE_NOT_FOUND`): üretim durmaz, yedek yol kullanılır (`docs/architecture.md`).
- Birden fazla yüz: en büyük yüz kullanılır.
- Sağ ve sol yer değiştirmiş: alanlar otomatik değiştirilir.
- Poz yanlış: fotoğraf yine oturtmaya girer. Oturtma her görünümün kamerasını kendisi bulur; açının tam 45° olması gerekmez.
- Çaprazda ya da profilde yüz yok: o görünüm oturtmadan çıkar (`docs/architecture.md`).

**Uyarılar (devam edilebilir):**
- Bulanıklık: yüz kırpıntısında Laplacian varyansı düşük.
- Işık: ortalama parlaklık ve sol/sağ yarı farkı.
- Kadraj: yüz yüksekliği görüntünün %30'undan az.
- İfade (blendshape): gülümseme, ağız açık, göz kapalı.
- Gözlük ve alın kapalı: YOLO-seg ile.
  - `eyeglasses` güveni ≥ 0,25 ya da maskesi yüz alanının ≥ %0,8'i ise `GLASSES`.
  - `hair_hat` maskesi alın bölgesinin (MediaPipe alın noktalarından çizilen çokgen) belirli bir oranından fazlasını kaplıyorsa `FOREHEAD_COVERED`.
  - Yedek: MediaPipe saç maskesinin alındaki oranı.
- Burun kapalı (el, maske, bant, atkı): YOLO-seg ile, **yeni kod `NOSE_OCCLUDED`**. Aşağıdakilerden biri yeterlidir:
  - `nose` maskesi yok ya da yüz alanına göre çok küçük.
  - `nose` maskesi birden fazla parçaya bölünmüş.
  - `nose` maskesinde oyuk var: solidity (alan / dışbükey zarf alanı) < 0,80.
  - Göz ile dudak arasındaki orta bantta piksellerin %18'inden fazlası hiçbir sınıfa ait değil.
  - YOLO-pose varsa burun noktalarının (0–6) düşük güveni ek kanıt sayılır.
  - Yalnız ön ve ±45° fotoğraflarda uygulanır. ±90° profilde seg modelinin başarısı ölçülmeden uygulanmaz.
- **Sertlik politikası:** uyarılar üretimi hiçbir zaman kilitlemez; `GLASSES` ve `NOSE_OCCLUDED` da öyle.
  - Uyarılar yükleme anında (`/validate`) ilgili fotoğraf alanında gösterilir (F2). Üretimden sonra `/jobs/{id}` yanıtının `warnings` alanında da döner.
  - "Oluştur" düğmesi kilitlenmez; ek onay penceresi yoktur.
  - Gerekçe: eşikler yeni. Yanlış alarm gizli testte Kişi 1'in modelini durdurursa takım sıfır alır (§1 kırmızı çizgiler). Ek bir onay tıklaması da ölçülen süreye eklenir.
  - Video kareleri: kapıdan geçemeyen kare sessizce atlanır, sayısı `warnings`'e yazılır. Video yüzünden iş durmaz.
- **Doğrulama:**
  - Birim testleri sentetik maskelerle yazılır; yüz görüntüsü gerekmez.
  - Gözlüklü örneklerde (CelebAMask-HQ doğrulama seti) ve takımın "eli burnunda" fotoğraflarında uyarının çıktığı sayısal olarak gösterilir.
  - FEI dev setinde (gözlüksüz, burun açık) yanlış alarm oranı ölçülür; eşikler buna göre ayarlanır.

**Mesajlar ve eşikler:**
- Mesajlar teknik olmayan Türkçe ile yazılır; tamamı `i18n/tr.ts`'de toplanır.
- Eşikler dev set ile ayarlanır.

#### FLAME çok açılı oturtma (`fitting/`, Ayhan)

- **Model yükleme:** FLAME pkl dosyası `chumpy`'ye bağlıdır ve Python 3.11+'da açılmaz. `flame/model.py` sahte (stub) bir `chumpy` modülüyle pkl'i bir kez açar ve npz olarak kaydeder; akış yalnız npz'yi okur.
- **Gömme:** MediaPipe noktaları barycentric gömme ile FLAME yüzeyine eşlenir. İki seçenek var:
  - Hazır `mediapipe_landmark_embedding.npz` (VHAP / metrical-tracker gibi repolarda bulunur; lisansı kontrol edilip işaretlenecek).
  - Kendi gömmemiz: MediaPipe canonical face modelini FLAME yüzeyine izdüşürerek üretilir.
- **Başlatma:**
  - Ortalama şekil kullanılır.
  - Her görünüm için `cv2.solvePnP` ile poz bulunur.
  - Odak uzaklığı EXIF'teki 35 mm eşdeğerinden alınır; yoksa ≈0,75·max(W,H).
- **Optimizasyon:** Adam, ~300 + 200 iterasyon.
  - Ortak değişkenler: şekil β (ilk 100 bileşen), ifade ψ (ilk 20, güçlü düzenlileştirme), çene, odak f.
  - Görünüm başına: R ve t.
  - Kayıp: Huber reprojeksiyon kaybı, yüz boyutuyla normalize edilir.
  - Ağırlıklar: burun ×3, göz ve dudak ×1,5, kontur ×0,5.
  - Kameraya arkası dönük konturdaki noktalar maskelenir (normal·görüş < 0).
- **Yedek gözlem:** MediaPipe bir görünümde yüz bulamazsa (çoğunlukla ±90° profil) YOLO-pose'un 18 burun noktası düşük ağırlıkla kullanılır.
  - Etiketleri MediaPipe'tan üretildi (damıtma). Bu yüzden MediaPipe'ın başarılı olduğu görünümlerde ek bilgi taşımaz.
  - Akışa ancak dev sette profil kontur hatasını düşürdüğü ölçülürse girer.
- **Ölçek ve hizalama:**
  - Metrik ölçek iris çapıyla (11,7 mm) kalibre edilir.
  - Kanonik hizalama: göz hattıyla roll, orta düzlemle yaw, yaklaşık Frankfort düzlemiyle pitch.
- **Çıktı:** 5023×3 vertex (metre) ve görünüm başına kameralar (K, R, t).

#### Burun ince ayarı (`fitting/nose_refine.py`, Ayhan)

- **Değişkenler:** Burun maskesi içinde vertex ofsetleri δ.
  - 2 halka yumuşak geçiş, sınırda sıfır.
  - Düzenlileştirme: Laplace pürüzsüzlüğü + küçük büyüklük cezası.
- **Kayıp terimleri:**
  - Tüm görünümlerdeki yoğun burun noktaları.
  - ±90° profil silüeti:
    1. Kişi segmentasyonu yapılır.
    2. Alından çeneye ön kontur çıkarılır.
    3. Nasion ile subnasale (iki yerel minimum) arasındaki burun parçası alınır.
    4. Bu parça ile mesh'in izdüşen dış hattı arasında chamfer mesafesi hesaplanır. Dış hat, satır bazında soft-max ile bulunur.
  - Profil kamerası önce burun hariç alın/dudak/çene üzerinden 2D benzerlik ICP'si ile hizalanır.
  - Ön ve alt görünümde YOLO-seg `nose` maskesinin konturu: kanat genişliği ve burun deliği hattı (A4). Ağırlık yoksa atlanır.
- **Silüet kaynağı:** profil silüeti kişi segmentasyonundan gelir. YOLO-seg çoğunlukla önden çekilmiş CelebAMask-HQ yüzleriyle eğitildi; profildeki başarısı ölçülmeden silüet kaynağı yapılmaz.
- **Deney:** VGGT derinliği ek kayıp terimi olarak (§1, karar 6).
- **Ölçüt:** Profil kontur hatası (mm). Benchmark'ta ve slaytta kullanılır.

#### Doku (`texture/`, Eren)

- **Bir kerelik ön hesap:** FLAME UV'si için 2048² UV raster (her texel → üçgen + barycentric). UV FLAME paketinde yoksa `xatlas` ile kendi UV'mizi üretiriz.
- **Her iş için:**
  1. Texel 3D noktaları ve normalleri hesaplanır.
  2. Her görünüm için izdüşüm yapılır.
  3. Görünürlük: Open3D ışın izleme ile. nvdiffrast ve pytorch3d kullanılmaz; gerekirse PyTorch ile basit bir z-buffer yazılır.
  4. Ağırlık = görünürlük × max(0, n·v)^k × aşındırılmış ten maskesi × kenar sönümü.
     - Ten maskesi üç maskenin birleşimidir: YOLO-seg teni ∪ MediaPipe face-skin ∪ MediaPipe body-skin (`Masks.face_skin`, `Masks.mp_face_skin`, `Masks.body_skin`). YOLO-seg teni `skin` + `nose` + `eyebrow` + `eye` + `lip` sınıflarıdır; saç ve gözlük pikselleri çıkarılmıştır. Birleşim yalnız mesh'in izdüştüğü bölgede kullanılır. Saç, kıyafet ve arka plan dokuya girmez.
     - Neden birleşim: kulak ve boyun YOLO-seg'de yok (CelebAMask-HQ'da ayrı etiketler, hiçbir sınıfa eşlenmedi). 300 CelebAMask-HQ görüntüsünde ölçülen kapsama: yalnız YOLO'lu `face_skin` ile boyun %3, kulak %3; birleşimle boyun %95, kulak %63. Kulağın kalanını MediaPipe saç sayar; orası komşu tenden doldurulur. body-skin el ve kolu da içerebilir; izdüşüm kısıtı bunları dışarıda tutar.
     - YOLO-seg ağırlığı yoksa YOLO terimi düşer: MediaPipe face-skin ∪ body-skin kullanılır.
  5. Renk `cv2.remap` ile örneklenir.
- **Harmanlama:**
  - Renk eşitleme: her görünümün kanal kazancı örtüşen bölgelerde ön görünüme göre ayarlanır (L*a*b* uzayında).
  - Ön görünüm kilidi: kaş, göz ve dudak UV bölgelerinde yalnız ön görünüm kullanılır. Hayalet izini (çift görüntü) önler.
  - v1: ağırlıklı ortalama (w⁴).
  - v2: Laplacian piramidi ile çok bantlı harmanlama (dikişsiz).
- **Dolgu:**
  - Görülmeyen bölgeler push-pull ile doldurulur.
  - Kafa derisi saç rengiyle doldurulur.
  - Adalar 8 px genişletilir (padding).
- **Çıktı:** JPEG q≈90, GLB içine gömülü.

#### Dışa aktarma (`export.py`, Eren)

- **Dosyalar:**
  - `model.glb`: düzenlenmemiş, dokulu, metre cinsinden, kanonik çerçevede.
  - `metadata.json`.
  - `export.zip`: GLB + OBJ/MTL/PNG.
- **vertex_map zorunlu.** UV dikişleri vertex'leri çoğaltır; `vertex_map` (GLB vertex → FLAME vertex) olmadan deformasyon dikişlerde yırtılır.

#### Deformasyon motoru (`features/deform/`, Anıl, TypeScript)

- **Her araç iki alandan oluşur:**
  - Ağırlık alanı w(v) ∈ [0,1]: çekirdek bölge + FLAME grafında Laplace difüzyonuyla yumuşak düşüş, bölge sınırında 0.
  - Yön alanı: öne, yana, burun ekseni boyunca, pivot etrafında dönme veya orta hatta doğru.
- **Birim tamlığı:**
  - En büyük yer değiştirme tam olarak kaydırıcı değerine eşittir.
  - Genişlik araçlarında toplam genişlik değişimi = değer (her tarafa değer/2).
- **Uygulama:**
  - `pos = base + Σ değer·D`. Dönme aracında Rodrigues formülü kullanılır.
  - Hesap FLAME vertex'lerinde yapılır, sonra `vertex_map` ile GLB vertex'lerine dağıtılır.
  - Normaller FLAME topolojisinde hesaplanır (dikiş artefaktı olmaz).
  - Kaydırıcı başına <2 ms.
- **PDF §6.3 kuralları:**
  - Bölge kenarına doğru yumuşak azalma.
  - Simetrik araçlar iki tarafı eşit etkiler (eğrilik düzeltme hariç).
  - Aralık sonunda anatomik olarak makul bir burun kalır. Örnek: kemer azaltma kök–uç çizgisinin altına inmez.
- **vitest birim testleri:**
  - En büyük yer değiştirme = değer ±%1.
  - Ayna çiftleri simetrik.
  - Bölge dışında hareket yok.
  - Komşu vertex'ler arası fark sınırlı (basamak yok).

#### Ölçümler, fark haritası ve bindirme (Anıl)

- **Landmark'lar:** FLAME vertex indeksi + yerel arama ile bulunur: glabella, nasion, rhinion, supratip, pronasale, kolumella noktası, subnasale, labrale superius, alare (sağ/sol), alar crease (sağ/sol).
- **Ölçümler:**

  | Görünüm | Ölçüm |
  |---|---|
  | Profil | Alın–burun açısı (glabella–nasion–pronasale) |
  | Profil | Burun–dudak açısı (kolumella tegeti ile üst dudak arasındaki açı) |
  | Profil | Uç çıkıklığı (alar crease→pronasale mesafesi, mm + Goode oranı) |
  | Profil | Burun uzunluğu (nasion→pronasale) |
  | Ön | Orta hat, kanat genişliği, sırt genişliği, uç genişliği |
  | Alt | Kanat tabanı, kolumella |

- **Gösterim:**
  - Ölçümler SVG çizgi + etiket olarak çizilir.
  - Panelde "Öncesi → Sonrası (Δ)".
- **Fark haritası:**
  - Her vertex için |sonrası − öncesi| (mm).
  - Normal yönüne göre işaretli: dışa doğru kırmızı, içe doğru mavi.
  - 0–5 mm lejant, her görünümde açılıp kapanabilir.
- **Bindirme:**
  - Fotoğrafı olan görünümlerde kamera `metadata.cameras` değerlerinden kurulur.
  - Fotoğraf yarı saydam arka plan olarak gösterilir; opaklık kaydırıcıyla ayarlanır.

#### Karşılaştırma ve pafta (Arda, Anıl'ın render API'siyle)

- **Karşılaştırma:**
  - Kameraları senkron iki canvas kullanılır (aynı kamera).
  - Yan yana görünüm.
  - Perde görünümü: iki canvas üst üste; CSS `clip-path` ve sürüklenebilir çizgiyle.
  - "ÖNCESİ" / "SONRASI" etiketleri her zaman görünür.
- **Pafta:**
  - 6 görünüm × öncesi/sonrası offscreen render edilir.
  - Izgara yanına başlık, tarih, değişiklik tablosu ve ölçümler eklenir.
  - PNG olarak; jsPDF ile A4 yatay PDF olarak indirilir.

### Süre (demo makinesi)

6 Aralık 02:00: bütçe kaldırıldı, kalite önceliklidir. Tek kesin sınır yarışmanın kişi başına 10 dk kuralıdır. Aşağıdaki tablo ilk tasarımın bütçesidir; artık yalnız ölçümlerle karşılaştırmak için referanstır.

| Aşama | İlk bütçe (referans) |
|---|---|
| Yükleme + EXIF + yeniden boyut | ≤2 sn |
| MediaPipe + YOLO-seg (5 foto + ~12 video karesi) | ≤3 sn |
| FLAME oturtma | ≤6 sn |
| Burun ince ayarı | ≤4 sn |
| Doku | ≤6 sn |
| GLB yazma + indirme + ilk kare | ≤3 sn |
| **Toplam** | **≈24 sn** |

Ölçüme dahil olmayan ön hazırlık:
- MediaPipe/torch ısınması, YOLO ağırlıklarının yüklenmesi ve UV raster yüklemesi sunucu açılışında yapılır.
- Video ~720p'de çözülür. Zaman ekseni 24 dilime bölünür, her dilimden en net kare aday olur (`BURUN_VIDEO_MAX_FRAMES`). Adaylardan yaw açı kutusu başına en net olanı seçilir; oturtmaya en çok 7 kare girer.
  - Çözme üst sınırı 60 sn (`BURUN_VIDEO_DEADLINE_S`). 6 Aralık'a kadar 12 kare ve 6 sn idi; 6 sn'de 4K60 videonun yalnız ~%58'i çözülüyordu.
  - Kutular: 0°, ±25°, ±45°, ±75°. Yer kalırsa ±15° ve ±60° eklenir.
  - ±25° kareleri ön ile çapraz arasındaki doku boşluğunu (yanak–burun kanadı dikişi) kapatır.

### Sözleşmeler (16:00 kickoff'ta dondurulur; `docs/api.md`, `docs/conventions.md`)

**API uçları**

```
GET    /api/health                → {status, device, version}
POST   /api/validate   (file)     → {detected_view, yaw, pitch, issues:[{code, severity, message}]}
POST   /api/reconstruct (front, right45, left45, [right90], [left90], [video]) → {job_id}
GET    /api/jobs/{id}             → {status, stage, progress, elapsed_s, timings, warnings, error?}
GET    /api/jobs/{id}/model.glb | /metadata.json | /export.zip
DELETE /api/jobs/{id}             → kişisel veriyi sil
```

**metadata.json alanları**
- `units: "m"`
- `frame`
- `vertex_map[]`
- `cameras[{view, K, R, t, width, height}]` (OpenCV konvansiyonu)
- `pivot`
- `inputs_used{…, video_frames}`
- `timings`
- `warnings`

**Koordinat ve görünüm kuralları**
- Eksenler: +Y yukarı, +Z ileri (yüzün baktığı yön), +X kişinin solu (ön görünümde ekranın sağı). Model metre, arayüz mm gösterir.
- Yaw işareti: + = kameranın kişinin sağında olması ("Sağ çapraz +45°", "Sağ profil +90°"; PDF çizimleriyle aynı).
- Görünümler (azimut, yükseklik): ön (0°, 0°), sağ çapraz (+45°, 0°), sağ profil (+90°, 0°), sol çapraz (−45°, 0°), sol profil (−90°, 0°), alt (0°, −65°).
- Görüş açısı (FOV) ve mesafe sabittir; öncesi ve sonrası aynı kamerayla çizilir.

**Değişiklik JSON'u (`docs/change_json_schema.md`)**

```json
{
  "schema_version": "1.0",
  "subject": "kisi1",
  "created_at": "2026-12-06T12:41:05+03:00",
  "base_model": "kisi1_original.glb",
  "units": {"length": "mm", "angle": "deg", "ratio": "%"},
  "generation_time_s": 23.4,
  "changes": [
    {"tool": "dorsal_hump", "label": "Burun sırtı kemeri", "value": -2.0, "unit": "mm", "range": [-4, 2], "reference_view": "right90"}
  ],
  "measurements": {"nasofrontal_angle_deg": {"before": 128.4, "after": 131.0}},
  "history": [{"t": "…", "tool": "dorsal_hump", "from": 0, "to": -2.0}]
}
```

**Araç tablosu (`frontend/src/config/tools.ts`, PDF §6 ile birebir)**

| id | Araç | Referans görünüm | Birim, aralık | Seviye |
|---|---|---|---|---|
| dorsal_hump | Burun sırtı kemeri | Profil | mm, −4 / +2 | Temel |
| tip_projection | Burun ucu çıkıklığı | Profil, alt | mm, ±4 | Temel |
| tip_rotation | Burun ucu kalkıklığı | Profil | derece, ±15 | Temel |
| tip_width | Burun ucu genişliği | Ön, alt | mm, −3 / +1 | Temel |
| alar_base_width | Kanat tabanı genişliği | Ön, alt | mm, −4 / +2 | Temel |
| dorsum_width | Burun sırtı genişliği | Ön | mm, ±2 | Temel |
| radix | Burun kökü | Profil | mm, ±3 | Ek |
| nose_length | Burun uzunluğu | Profil | mm, ±5 | Ek |
| columella | Delikler arası köprü | Profil, alt | mm, ±3 | Ek |
| alar_flare | Kanat açıklığı | Alt, ön | mm, ±2 | Ek |
| deviation | Eğrilik düzeltme | Ön | %, 0–100 | Ek |
| supratip | Uç üstü çukurluğu | Profil, çapraz | mm, ±2 | Ek |

"Profil" varsayılan olarak sağ profil (+90°) demektir. Birden fazla görünüm yazan araçlarda ilk görünüm birincildir.

---

## 4. Klasör ve dosya yapısı

Köşeli parantez içindeki isim, o klasörün sahibidir.

```
3d-model-hackathon/
├── PLAN.md                    # bu plan                                         [Eren]
├── README.md                  # teslim: kurulum, donanım, modeller+lisanslar, mimari [Eren]
├── CLAUDE.md                  # kodlama asistanı kuralları: pull/push, veri, sahiplik
├── THIRD_PARTY_LICENSES.md    # tüm model/kütüphane lisansları; ticari olmayanlar işaretli
├── Makefile                   # setup | dev | check | build | demo | purge
├── .gitignore  .gitattributes  .editorconfig  .env.example
├── .claude/settings.json      # SessionStart/Stop git uyarı kancaları
├── backend/                   # Python 3.11 · FastAPI · PyTorch
│   ├── pyproject.toml  uv.lock                                                  [Eren]
│   ├── app/
│   │   ├── main.py  config.py                                                   [Eren]
│   │   ├── api/               # routes_*.py, schemas.py (sözleşme)              [Eren]
│   │   ├── core/              # jobs.py, timing.py, errors.py (TR mesajlar)     [Eren]
│   │   └── pipeline/
│   │       ├── orchestrator.py  io.py                                           [Eren]
│   │       ├── texture/       # uv_raster.py, projection.py, blending.py        [Eren]
│   │       ├── export.py                                                        [Eren]
│   │       ├── landmarks.py  quality.py  segmentation.py                        [Ayhan]
│   │       ├── flame/         # model.py, embedding.py                          [Ayhan]
│   │       └── fitting/       # multiview_fit.py, nose_refine.py, losses.py     [Ayhan]
│   └── tests/                 # test_api, test_texture, test_fitting_smoke …
├── frontend/                  # Vite · React · TS · three.js (R3F) · Mantine
│   ├── package.json  package-lock.json  vite.config.ts  index.html              [Arda]
│   ├── public/poses/          # örnek poz çizimleri (SVG)                        [Arda]
│   └── src/
│       ├── app/  api/  state/  i18n/  styles/  components/                      [Arda]
│       ├── features/upload/ editor/ compare/ export/ pafta/                     [Arda]
│       ├── features/deform/ measure/ heatmap/ overlay/                          [Anıl]
│       ├── three/             # HeadViewer, kamera ön ayarları, malzemeler       [Anıl]
│       ├── config/tools.ts    # 12 araç tablosu                                  [Anıl]
│       └── dev/RegionPicker.tsx  # vertex seçici (yalnız geliştirme)             [Anıl]
├── shared/flame_regions.json  # burun alt bölgeleri, ölçüm landmark'ları, ayna eşlemesi [Anıl]
├── ml/                        # Ultralytics: README, seg/pose veri hazırlama betikleri, configs/ [Ayhan]
├── assets/                    # flame/ (gitignored), mediapipe/, weights/ (gitignored), precomputed/
├── notebooks/                 # experiments/ (çıktısız; Colab yedeği kesildi)     [Eren]
├── scripts/                   # git_guard.sh, git_sync.sh, hooks/pre-commit, download_models.sh,
│                              # benchmark_pipeline.py [Ayhan], run_demo.sh, purge_data.sh [Eren]
├── docs/                      # architecture, api, conventions, change_json_schema, jury_qa,
│                              # report/ (proje raporu), presentation/ (yüz içeren dosyalar gitignored)
├── data/                      # ⚠ TAMAMI gitignored: dev/ test/ team/ runtime/ (kişisel veri)
└── submission/                # ⚠ gitignored: teslim edilecek modeller, JSON'lar, kayıtlar
```

---

## 5. Görev dağılımı

| Kişi | Rol | Puan payı |
|---|---|---|
| **Eren** | Kaptan · backend & entegrasyon · doku · dışa aktarma · teslim · sunum lideri | A2, D, hız |
| **Ayhan** | ML & 3D rekonstrüksiyon: Ultralytics, MediaPipe, FLAME oturtma, burun ince ayarı, fotoğraf kontrolü, benchmark | A, video, hız |
| **Arda** | Frontend uygulama kabuğu: yükleme, düzenleme paneli, karşılaştırma, dışa aktarma, pafta, responsive, metinler | F1/F2 UI, C |
| **Anıl** | Frontend 3D motoru: görüntüleyici, kamera/görünümler, burun araçları, ölçümler, fark haritası, bindirme | B, C |

**Uyku rotasyonu.**

| Grup | Kişiler | Saat |
|---|---|---|
| A | Ayhan + Arda | 02:30–05:00 |
| B | Eren + Anıl | 05:00–07:30 |

Böylece backend'de ve frontend'de her an bir kişi uyanık kalır.

### Eren
| Saat | İş |
|---|---|
| 15:00–15:45 | Plan onayı. Claude repo iskeletini push eder. Organizasyona soruları sor (§1-5). Takımın laptop listesi → demo makinesini seç. |
| 15:45–16:30 | Kickoff: sözleşmeleri dondur. FastAPI iskeleti (health/validate/reconstruct/jobs) + frontend için sahte yanıt. |
| 16:30–17:30 | `io.py`: EXIF döndürme, HEIC, yeniden boyut, OpenCV ile video kare çıkarma. |
| 17:30–19:00 | Doku v0 (ortalama FLAME + ön fotoğraf) + GLB v0 → **CP1 uçtan uca iskelet**. |
| 19:00–22:00 | Doku v1: UV raster, çok görünümlü izdüşüm, görünürlük, ağırlıklı harmanlama, dolgu. |
| 22:00–00:00 | Export v1 (vertex_map, metadata, OBJ zip). Orkestratörde yedek yollar. Ayhan'ın oturtmasını entegre et. |
| 00:00–01:00 | **CP3 MVP** entegrasyonu. Demo makinesinde ilk süre ölçümü. `v0.5-mvp` etiketi. Nerede koşacağımıza karar. |
| 01:00–05:00 | Doku v2: renk eşitleme, çok bantlı harmanlama, saç/kafa derisi, segmentasyon maskesi. Isınma. ~~Colab notebook (yedek)~~ kesildi (04:50). |
| 05:00–07:30 | Uyku |
| 07:30–10:30 | README, THIRD_PARTY_LICENSES, proje raporu. Provaları yönet. Performans. |
| 10:30–12:30 | Sunum (Arda ile), `docs/jury_qa.md`, 12:00 RC, 12:25 `v1.0.0` etiketi. |

### Ayhan
| Saat | İş |
|---|---|
| 15:00–15:30 | **FLAME 2023 Open'a kaydol ve indir** (CC-BY-4.0, kayıt gerekiyor; ilk iş bu). Ultralytics hesabı aç, CelebA indirmesini Colab'da başlat. MediaPipe `face_landmarker.task` dosyasını indir. |
| 15:30–16:00 | Takım fotoğraf çekimi, kickoff. |
| 16:00–17:00 | `landmarks.py` (478 nokta + blendshape + yaw/pitch/roll). Dev seti `data/dev/<kisi>/{front,right45,left45,right90,left90}.jpg, video.mp4` düzenine getir. |
| 17:00–18:00 | YOLO-seg ve YOLO-pose eğitimlerini izle (veri hazır, §8; Arda ve Anıl'ın hesabı gerekmez). Dev setini `data/dev/` düzenine getir: FEI + AxonData (§9). Sağ/sol eşlemesini yaw işaretiyle sayısal doğrula. |
| 18:00–19:00 | `flame/model.py` (chumpy saplaması → npz; şekil + ifade + çene LBS) + MediaPipe→FLAME gömme. Anıl'a FLAME şablonunun GLB'sini ve gömmeden çıkan burun landmark vertex önerilerini (nasion, rhinion, pronasale, subnasale, alare…) ver. |
| 19:00–22:00 | Çok açılı oturtma v1 + kanonik hizalama + iris ölçeği → **CP2**: Eren'in dokusuna gerçek mesh. |
| 22:00–23:30 | `quality.py` + YOLO-seg entegrasyonu: gözlük, alın ve burun kapalı (`NOSE_OCCLUDED`) kontrolleri, sentetik maske testleri; ten maskesi Eren'in dokusuna. |
| 23:30–02:30 | Video karelerini oturtmaya ekle (**+5**). Burun ince ayarı v1 (profil silüeti). `scripts/benchmark_pipeline.py` (süre + bindirme görselleri + kontur hatası); FEI dev setinin tamamında koşar. |
| 02:30–05:00 | Uyku |
| 05:00–08:00 | Burun ince ayarı tuning. Dayanıklılık: MediaPipe başarısız olursa yedek yol (YOLO-pose, ölçülürse). Dev setteki herkes için kalite turu. Zaman kalırsa VGGT deneyi (§1, karar 6). |
| 08:00–10:30 | Hız ayarı, provalar, teknik slayt, jüri cevapları (S2/S4). |
| 10:30–12:30 | Yalnız hata düzeltme, prova. |

### Arda
| Saat | İş |
|---|---|
| 15:00–15:45 | Ultralytics hesabı aç. Node/npm hazır. 15:30 takım fotoğraf çekimini organize et (iyi ışık, düz fon, gözlüksüz). |
| 15:45–17:00 | Frontend iskeletini tamamla (Mantine, R3F, zustand). Lockfile'ın sahibi Arda. Sayfa akışı: Yükleme → Düzenleme ↔ Karşılaştırma. Sahte veriyle çalışan `api/client.ts`. İstemci tarafında fotoğraf küçültme. |
| 17:00–19:00 | Yükleme ekranı v1: 3 etiketli alan + poz çizimleri, isteğe bağlı profil/video alanları, uyarılar, ilerleme + geçen süre → CP1. |
| 19:00–22:00 | Düzenleme ekranı: model ortada, araç paneli (12 kaydırıcı, değer/birim, Temel/Ek grupları), görünüm düğmeleri, sıfırla/geri al/ileri al. |
| 22:00–01:00 | Karşılaştırma ekranı (yan yana + perde, etiketler). Dışa aktarma paneli (orijinal GLB, değişiklik JSON'u, düzenlenmiş GLB). |
| 01:00–02:30 | **Toplu bırakma**: tüm dosyalar tek seferde bırakılır, açılar otomatik tanınıp alanlara yerleştirilir. Boş ve hata durumları ("Henüz fotoğraf yüklenmedi" vb.). |
| 02:30–05:00 | Uyku |
| 05:00–08:00 | Pafta PNG/PDF. Süre rozeti + başlıkta canlı saat (kayıt için). Responsive (mobilde alt panel). |
| 08:00–10:30 | Cila (büyük, net kontroller). Slayt ekran görüntüleri. **Demo videosu** (takım üyesinin yüzüyle, 2–3 dk). |
| 10:30–12:30 | Hata düzeltme, slayt görselleri. |

### Anıl
| Saat | İş |
|---|---|
| 15:00–15:45 | Ultralytics hesabı aç. three.js/R3F hazırlığı. |
| 15:45–17:00 | `HeadViewer`: sahne, ışık, doku/kil modu, OrbitControls (dokunmatik dahil). Örnek GLB ile çalışır. |
| 17:00–18:00 | 6 standart görünüm + yumuşak kamera geçişi (tween) + araca göre referans görünüm. |
| 18:00–19:30 | `RegionPicker`: FLAME şablonunda vertex seç → `shared/flame_regions.json` (burun alt bölgeleri, landmark'lar, ayna eşlemesi). |
| 19:30–23:30 | Deformasyon motoru: 6 temel araç + vitest testleri + vertex_map ile dağıtım + FLAME topolojisinde normaller. |
| 23:30–01:00 | Arda'nın paneliyle entegrasyon. Karşılaştırma için öncesi ve sonrası mesh'leri. |
| 01:00–05:00 | 6 ek araç. Ölçüm çizgileri. Fark haritası. |
| 05:00–07:30 | Uyku |
| 07:30–10:30 | Pafta için offscreen render API'si. **Fotoğraf–model bindirme**. Performans. |
| 10:30–12:30 | Hata düzeltme. Canlı demoyu Anıl sürer; prova. |

**Esneklik kuralı:** Must'larını erken bitiren, §2'deki listeden en yüksek puan/efor oranlı işi Eren'e haber vererek alır. Öncelik sırası: hız → ek kişi dayanıklılığı → video → ek araçlar → bindirme → ölçüm/fark haritası/pafta → responsive.

---

## 6. Zaman çizelgesi ve kontrol noktaları

| Saat | Faz / kontrol noktası | Bitti sayılması için |
|---|---|---|
| 15:00–15:45 | F0 Kurulum | Repo push edildi, herkes klonladı. FLAME indirildi. 3 Ultralytics hesabı açıldı. Takım fotoğrafları çekildi (`data/team/`). Organizasyona sorular soruldu. |
| **15:45** | **Kickoff** (15 dk) | API, metadata, JSON, koordinat ve araç tablosu donduruldu. Kurallar okundu. |
| **19:00** | **CP1: uçtan uca iskelet** (`v0.1`) | 3 foto yükle → ortalama FLAME + ön doku GLB → görüntüleyici → 1 kaydırıcı çalışıyor. |
| **22:00** | **CP2** | Gerçek oturtma + çok görünümlü doku v1 görüntüleyicide. 6 temel araç ilerliyor. |
| **01:00** | **CP3: MVP** (`v0.5-mvp`) | **F1–F12 tamam.** Demo makinesinde süre ölçüldü. Test günü ortamına karar verildi. |
| 05:00 | CP4 (uyku devri) | Durum ve engeller devredildi. |
| 07:30 | CP5 | Ekstraların durumu. Neyin kesileceğine karar. |
| 08:30 | Prova R1 | 3 dev-set kişisiyle tam protokol + süreler. |
| **10:30** | **ÖZELLİK DONDURMA** | Bundan sonra yalnız hata düzeltme. Merge yalnız Eren'den. |
| 10:45 / 11:45 | Prova R2 / R3 | Kayıt ayarlarıyla; R3, RC sürümüyle. |
| 12:00 | `v1.0.0-rc` | README, lisanslar, rapor ve sunum taslağı hazır. |
| **12:25** | **`v1.0.0` etiketi + push** | Demo makinesi etikete geçti. Uygulama yeniden başlatıldı, ısınma yapıldı. |
| 12:30–13:00 | Test üretimi | Bkz. §10 |
| 13:00–13:30 | Teslim + sunum son hâli | Panel kapanmadan her şey yüklendi. |
| 13:30–16:00 | Sunum | 5 dk |

Kısa ayakta toplantılar (en fazla 10 dk) kontrol noktalarında yapılır. Herkes üç soruyu cevaplar: ne bitti, ne yapıyorum, engel var mı.

---

## 7. Git çalışma kuralları (çakışma önleme)

### Senkron ritüeli: her güncellemeden önce ve sonra

```bash
# 1) ÖNCE: her oturum/görev başında
git switch main && git pull --rebase origin main
git switch -c feat/<alan>-<is>          # mevcut dalda isen: git fetch origin && git rebase origin/main

# 2) ÇALIŞIRKEN: her 30–60 dk
git add <yalnız kendi dosyaların>
git commit -m "feat(texture): görünürlük testi eklendi"
git push -u origin HEAD

# 3) PR ÖNCESİ
git fetch origin && git rebase origin/main   # çakışmayı KENDİ makinende çöz
make check                                   # testler + tip kontrolü
git push --force-with-lease                  # sonra PR aç, gruba "PR #N hazır" yaz

# 4) MERGE SONRASI: grupta "main güncellendi → herkes pull" duyurusu
git switch main && git pull --rebase origin main
```

### Kurallar

**Dal ve commit**
- Dal adı: `feat|fix|docs/<alan>-<is>`. Alanlar: `api, fitting, texture, quality, ml, ui, viewer, deform, measure, compare, export, infra`.
- Commit mesajı Conventional Commits biçiminde, açıklama Türkçe. Örnek: `feat(deform): burun ucu çıkıklığı aracı`.
- Commit mesajlarında ve PR açıklamalarında Claude imzası olmaz (`Co-Authored-By: Claude…` yok). `scripts/hooks/commit-msg` bu satırları otomatik siler.

**PR ve merge**
- PR'lar küçük olur (en fazla 2–3 saatlik iş). Herkes en az 2–3 saatte bir merge eder.
- PR'ları Eren merge eder, squash ile.
- Eren'in PR'larını Ayhan inceler. 05:00–07:30 arası merge eden Ayhan'dır.
- `main` her zaman çalışır durumda olmalı.

**Paylaşılan dosyalar**
- Bu dosyalar değişmeden önce gruba duyurulur ve sahibinden onay alınır:

  | Dosya | Sahip |
  |---|---|
  | `docs/api.md`, `backend/app/api/schemas.py`, `pyproject.toml`, `uv.lock`, `PLAN.md`, `README.md` | Eren |
  | `shared/flame_regions.json`, `config/tools.ts` | Anıl |
  | `package.json`, `package-lock.json` | Arda |

- Yeni bir bağımlılık gerekirse lockfile sahibine söylenir. Lockfile çakışmaları en sık görülen çakışmadır.

**Asla commit edilmeyecekler**
- `data/`, `submission/`, `assets/flame/`, model ağırlıkları, `.env`.
- Yüz fotoğrafları/videoları ve gerçek kişilerden üretilmiş GLB'ler.
- Notebook çıktıları.
- `scripts/hooks/pre-commit` (`make setup` ile `core.hooksPath` olarak etkinleşir) `data/` altındaki dosyaları ve fotoğraf/video uzantılarını reddeder.

**Etiketler:** `v0.1` (19:00), `v0.5-mvp` (01:00), `v1.0.0-rc` (12:00), `v1.0.0` (12:25). 12:30'dan sonra hiçbir değişiklik yapılmaz.

**Claude Code otomasyonu** (herkes Claude Code kullandığı için):
- `CLAUDE.md`:
  - Asistan her görevin başında `git fetch` + `git status -sb` çalıştırır; geride kalınmışsa **pull** uyarısı verir.
  - Görev sonunda **commit + push (+ PR)** hatırlatır.
  - Başkasının klasörüne dokunmadan önce uyarır.
  - `data/` altındaki yüz fotoğraflarını **asla açmaz** (asistana göstermek = internete yüklemek).
- `.claude/settings.json` kancaları `scripts/git_guard.sh` dosyasını çağırır:
  - SessionStart: geride, ayrışmış ya da commit edilmemiş değişiklik varsa uyarır.
  - Stop: commit ya da push edilmemiş iş kaldıysa uyarır.

---

## 8. Ultralytics ve Colab kullanımı

### Ultralytics (Ayhan; kritik yolda değil)

- **Durum (20:00):** iki model Ultralytics platformunda YOLO26s ile eğitildi (seg 80 epoch, pose 90 epoch, ikisi de 512 px, batch 64) ve `best_seg.pt` / `best_pose.pt` adıyla `assets/weights/` altına kondu. Seg doğrulaması: maske mAP50 0,94, mAP50-95 0,67. Pose doğrulama metrikleri sızıntı yüzünden iyimser (aşağıda). Planlanan iki YOLO-cls sınıflandırıcısının (gözlük, alın) yerini seg modeli aldı. Arda ve Anıl'ın hesapları yalnız yedek.
- **Modeller:**

  | Model | Görev | Eğitim verisi | Etiket kaynağı | Akışta kullanımı |
  |---|---|---|---|---|
  | `best_seg.pt` (YOLO26s-seg, 512 px) | 7 sınıf: `0 skin, 1 nose, 2 eyebrow, 3 eye, 4 lip, 5 hair_hat, 6 eyeglasses` (`skin` yalnız yüz derisi; kulak ve boyun hiçbir sınıfta yok) | CelebAMask-HQ'dan 2.412 görüntü (212'si gözlüklü) | CelebAMask-HQ'nun elle çizilmiş maskeleri | F2 gözlük/alın uyarısı, dokuda ten maskesi, önden burun konturu |
  | `best_pose.pt` (YOLO26s-pose, 512 px) | 18 burun/yüz noktası, `kpt_shape: [18, 3]` | AFLW2000-3D + FEI + AxonData kareleri, 2.667 görüntü (1.131'inde \|yaw\| ≥ 22°) | MediaPipe'ın 478 noktasından seçilen 18 nokta (**damıtma**) | Yalnız MediaPipe'ın yüz bulamadığı görünümde yedek; ölçülmeden açılmaz |

- **18 nokta (MediaPipe indeksi):** 0 nasion (168), 1 rhinion (6), 2 orta sırt (197), 3 supratip (195), 4 pronasale (4), 5 infratip (1), 6 subnasale (2), 7–8 kanat tabanı (98, 327), 9–10 kanat kavisi (129, 358), 11–12 burun deliği (79, 309), 13–14 göz dış köşesi (33, 263), 15–16 dudak köşesi (61, 291), 17 menton (152).
  - Eğitim betiğindeki "sol/sağ" adları görüntüye göredir: 7, 9, 11, 13 ve 15 numaralı noktalar kişinin **sağ** tarafıdır. Kodda kişiye göre adlandırılır (+X = kişinin solu, `docs/conventions.md`).
  - Bu noktaların hepsi MediaPipe'ın 478 noktası içinde var. MediaPipe çalışıyorsa akış doğrudan onları kullanır.
- **Kabul ölçütü:**
  - Seg: doğrulama setinde görüntü düzeyinde gözlük var/yok doğruluğu ≥ %95. Takım üyelerinin gözlüklü ve gözlüksüz fotoğraflarıyla elle test edilir.
  - Pose: MediaPipe'a göre nokta hatası raporlanır. Akışa girmesi için dev sette profil kontur hatasını düşürmesi gerekir.
- **Veri ve gizlilik:**
  - Eğitim verisinde katılımcı yüzü yoktur; yalnız kamuya açık araştırma setleri kullanıldı. Takım ve test fotoğrafları platforma yüklenmez (§9).
  - **Sızıntı:** FEI ve AxonData kareleri pose eğitiminde de var. Bu kişilerle ölçülen YOLO-pose başarısı geçerli sayılmaz; FLAME oturtma ölçümleri bundan etkilenmez.
- **Hesaplar ve bütçe:**
  - Ücretsiz planda hesap başına 3 eşzamanlı iş çalışabilir.
  - H100 ≈ 2,9–3,3 $/saat. Hesap başına 5 $ ≈ 1,5 saat; 20 dakikalık bir iş ≈ 1 $.
  - Yedek: aynı eğitim Ayhan'ın RTX 4060'ında yerelde de çalışır (seg 35 epoch, pose 50 epoch, batch 16).
- **Çıktı:**
  - `.pt` ya da ONNX → `assets/weights/` (gitignored, takıma elden paylaşılır).
  - CPU ve GPU süreleri entegrasyonda ölçülür; MediaPipe aşamasının süresine dahildir.
- **Lisans:**
  - Ultralytics AGPL-3.0'dır; ticari kullanım için Enterprise lisansı gerekir.
  - CelebAMask-HQ, AFLW2000-3D ve FEI yalnız ticari olmayan araştırma içindir. AxonData örnek setinin lisansı doğrulanacak.
  - Bu yüzden README'de **"ticari değil"** olarak işaretlenir. Modeller `BURUN_ENABLE_CLASSIFIERS=false` ile kapatılabilir; çekirdek akış onlara bağımlı değil.

### Colab (2 Pro hesabı, ~400 CU)

- **Rolü:**
  1. Takımın **kendi** fotoğraflarıyla GPU denemeleri yapmak (Ayhan'ın RTX 4060'ı yetmezse).
  2. ~~Yedek backend olmak.~~ 6 Aralık 04:50'de kesildi; test yerelde koşar.

  Veri hazırlığı için Colab'a gerek kalmadı; veri Ayhan'ın makinesinde hazırlandı.
- **GPU seçimi:**

  | Donanım | Yaklaşık tüketim | Not |
  |---|---|---|
  | **L4** (varsayılan) | ~1,7–1,9 CU/saat | 24 GB, uyumluluk sorunsuz |
  | A100 | ~5,4–7,5 CU/saat | Ağır deneyler için; bazen müsait olmuyor |
  | T4 | ~1,2 CU/saat | En ucuz ama yavaş |
  | G4 (RTX PRO 6000 Blackwell) | ~8,7–10 CU/saat | Yeni mimari; derlenen paketlerde uyumsuzluk riski |
  | TPU v5e/v6e | — | PyTorch/MediaPipe/OpenCV akışımıza uygun değil; **kullanmayın** |

- **Bütçe:** 400 CU ≈ L4 ile 200 saatten fazla. Asıl risk kredi değil, oturumun kopması. Bu yüzden notebook tek hücrede ayağa kalkar:
  1. Repoyu klonlar.
  2. Bağımlılıkları kurar.
  3. FLAME'i Drive'dan kopyalar (FLAME CC-BY lisanslıdır, kişisel veri değildir).
  4. Sunucuyu başlatır.
  5. cloudflared URL'sini yazdırır.

---

## 9. Kişisel veri ve lisanslar

### Veri kuralları
- Dev ve test setleri **yalnız yerel diskte** durur (`data/`, gitignored). GitHub, Drive, Colab ve Ultralytics'e yüklenmez; ChatGPT/Claude gibi asistanlara gösterilmez.
- Demo, slayt ve videoda **takım üyelerinin kendi fotoğrafları** kullanılır.
- **Geliştirme verisi (kamuya açık araştırma setleri):** Ayhan'ın makinesinde, repo dışındaki hazırlık klasöründe durur.
  - FEI çok açılı portreler: 88 kişi × 9 açı (0°, ±22°, ±45°, ±67°, ±90°). ±22° ve ±67° kareleri video karelerinin yerine de geçebilir.
  - AxonData: 22 telefon kafa dönüş videosu ve 58 selfie (F13 video yolu ve telefon fotoğrafı testi).
  - BIWI baş pozu dizileri: yaw tahmini ve `WRONG_POSE` eşiklerinin doğrulaması.
  - Katılımcı yüzü değildir ama aynı kurallar geçerlidir: asistana gösterilmez, repoya girmez.
  - Dosya adları bizim düzene çevrilir: `front_0, right_45, left_45, right_90_profile, left_90_profile` → `front, right45, left45, right90, left90`. Sağ/sol eşlemesi `landmarks.py`'nin yaw işaretiyle sayısal olarak doğrulanır, görsele bakılarak değil.
- Uygulama yüklenen dosyaları `data/runtime/` altında geçici tutar. "Verileri sil" düğmesi (`DELETE /api/jobs/{id}`) vardır.
- Etkinlik sonunda `make purge` / `scripts/purge_data.sh` çalıştırılır.
- Sunumdaki cümle: "Fotoğraflar cihazdan çıkmaz, yerelde işlenir, etkinlik sonunda silinir."

### Lisans tablosu (README + slayt)

| Bileşen | Lisans | Ticari kullanım |
|---|---|---|
| MediaPipe Face Landmarker / Image Segmenter | Apache 2.0 | ✔ |
| FLAME 2023 Open | CC-BY-4.0 (atıf gerekli) | ✔ |
| FLAME maskeleri, doku uzayı, hazır landmark gömmesi (kullanılırsa) | Ticari olmayan / kontrol edilecek | ✖ işaretli |
| PyTorch, NumPy/SciPy | BSD | ✔ |
| FastAPI, trimesh, Open3D, three.js, React, R3F, Mantine, zustand, jsPDF | MIT | ✔ |
| OpenCV | Apache 2.0 | ✔ |
| Ultralytics YOLO26 (seg + pose, kendi eğittiğimiz) | AGPL-3.0 | ✖ işaretli (Enterprise lisansı gerekir) |
| Eğitim ve geliştirme verisi: CelebAMask-HQ, AFLW2000-3D, FEI, BIWI | Yalnız ticari olmayan araştırma | ✖ işaretli |
| AxonData selfie ve video örnekleri | Doğrulanacak | ✖ (doğrulanana kadar) |
| VGGT (yalnız deney; kullanılırsa) | Kod: VGGT License (ticari kullanıma açık, askerî hariç). Ağırlık: VGGT-1B ✖, VGGT-1B-Commercial ✔ (başvuruyla) | Kullanılan ağırlığa göre |

---

## 10. Test günü protokolü ve teslim

### Demo makinesi ve kayıt
- **Demo makinesi:** Takımın en güçlü laptop'u (kickoff'ta seçilir, CP3'te ölçülür). İkinci bir makine aynı etiketle yedekte hazır bekler.
- **Ekran kaydı:**
  - OBS, 1920×1080 veya 1440×900, 30 fps, ~2500 kbps, MP4. 30 dk ≈ 550 MB eder; dosya sınırı 2 GB, takım toplamı 6 GB.
  - macOS menü çubuğu saatinde **saniyeleri aç**. Uygulama başlığında da canlı saat görünür.

### Akış
1. 12:25 kaydı başlat. 12:30'da gelen verileri `data/test/kisi1..3` klasörlerine kopyala.
2. **Kişi 1:**
   1. Tüm dosyaları toplu bırak; açılar otomatik tanınır.
   2. Oluştur. Model gelince süre rozeti görünür.
   3. 2–3 araç uygula.
   4. Orijinal GLB, değişiklik JSON'u ve pafta dosyasını dışa aktar.
3. **Kişi 2 ve Kişi 3:** aynı adımlar.
4. ~12:50'de kaydı durdur. Dosyaları `submission/` altında topla (gitignored).

### Teslim
- 13:00: kayıt ve modeller hackathon.prosicht.com adresine, takım koduyla yüklenir. Ağ sorununa karşı telefondan hotspot yedeği hazır olur.
- 13:00–13:25: sonuçlar slaytlara işlenir. Sunum ve proje raporu yüklenir (panel kapanmadan!).
- Repo jüriye açılır (public). Önce geçmişte kişisel veri olmadığı doğrulanır.

### Teslim kontrol listesi
- [ ] Repo linki
- [ ] README (kurulum, donanım, modeller + lisanslar, mimari)
- [ ] Her test kişisi için GLB (+ doku) ve JSON
- [ ] Üretim kaydı
- [ ] Demo videosu (2–3 dk)
- [ ] Sunum (5–7 slayt, PDF/PPTX)
- [ ] Proje raporu (PDF)

---

## 11. Sunum (5 dk, 7 slayt) ve jüri soruları

### Slaytlar
1. Problem + tek cümlelik çözümümüz + öncesi/sonrası görseli.
2. Akış ve mimari + aşama süreleri ("uçtan uca X sn, donanım: …").
3. Kişiye özgü burun ve doku: çok açılı noktalar + profil silüeti + video; bindirme görseli; kontur hatası (mm).
4. 12 araç + mm doğrulaması (testler, ölçüm Δ = kaydırıcı değeri) + ölçüm çizgileri, fark haritası, pafta.
5. Gizli test sonuçları: Kişi 1–3 süreleri ve ekran görüntüleri.
6. Lisanslar + donanım + kişisel veri koruması.
7. Sınırlar ve sonraki adımlar: saç hacmi, dokuya gömülü ışık, iris ölçek varsayımı ±%5, fotometrik ince ayar.

### Sunum akışı
- ~90 sn canlı demo. Yedek olarak demo videosu hazır.
- Görev paylaşımı: anlatım Eren, demo Anıl, teknik sorular Ayhan, görseller Arda.
- Kronometreyle prova: 11:00 ve 13:15.

### Jüri soruları
`docs/jury_qa.md` dosyasında PDF'teki 8 soruya kısa cevaplar hazırlanır:
- **Hangi model, hangi adım:** MediaPipe (noktalar/segmentasyon), FLAME 2023 Open (şablon), YOLO26s-seg (çekim koşulu + ten maskesi), YOLO26s-pose (yedek burun noktaları). Oturtma, doku, araçlar ve karşılaştırma bizim kodumuz.
  - YOLO-pose etiketlerinin MediaPipe'tan damıtıldığını açıkça söylüyoruz.
- **Neden bu yol:** hız, sabit topoloji, lisans. VGGT ve Skullptor'u yalnızca "değerlendirdik" diyoruz; "denedik" diyebilmek için gerçekten denemiş olmamız gerekir. VGGT deneyi yapılırsa (§1, karar 6) ölçümüyle birlikte "denedik" deriz.
- **mm doğruluğu:** metrik ölçek (FLAME metre + iris), birim testleri, ölçüm aracı ve fark haritası ile kanıt.
- **Verinin korunması:** yerelde işleme, bulut yok, etkinlik sonunda silme.

---

## 12. Riskler ve B planları

| Risk | Önlem / B planı | Sahip |
|---|---|---|
| FLAME kaydı/indirme gecikir | İlk 15 dk içinde kaydol. Gecikirse yedek: ICT-FaceKit (MIT, tam kafa, UV'li). | Ayhan |
| **FLAME dosyası resmi kaynaktan değil.** Hazırlık klasöründeki `generic_model.pkl` bir Hugging Face aynasından (Skywork/SkyReels-A1) indi. Adı FLAME 2020 paketindeki dosyayla aynı; FLAME 2020 ticari değildir ve yeniden dağıtılamaz. | Akışta ve sunumda kullanılmaz. Resmi siteden FLAME 2023 Open indirilip `assets/flame/` altına konur. Lisans tablosundaki CC-BY-4.0 satırı ancak böyle doğru olur. | Ayhan |
| Windows'ta uv, PyPI'dan CPU'lu torch kurar (RTX 4060 boşa gider) | `pyproject.toml`'a PyTorch cu128 indeksi eklenir (§13). Sistem Python'undaki torch'a dokunulmaz; uv kendi venv'ini kullanır. | Eren |
| YOLO-seg profilde zayıf kalır (CelebAMask-HQ çoğunlukla önden) / YOLO-pose MediaPipe'tan damıtıldığı için ek bilgi taşımaz | İkisi de kritik yolda değil. Profil silüeti kişi segmentasyonundan gelir; pose yalnız ölçülürse açılır. | Ayhan |
| Fotoğraf kontrolü yanlış alarm verir ve Kişi 1'in üretimini durdurur | Uyarılar üretimi kilitlemez. Üretimi yalnız zorunlu dosyanın eksik/okunamaz olması ya da ön fotoğrafta yüz olmaması durdurur. Eşikler FEI dev setindeki yanlış alarm oranıyla ayarlanır. | Ayhan + Eren |
| Yarışmadan önce yazılmış kod çekirdek akışa girer | Hazırlık klasöründeki video/renk modülü (14:40) kopyalanmaz; fikirleri (açı kutuları, renk eşitleme) `io.py` ve `texture/` içinde yeniden yazılır. Bu modül mediapipe 1.x'te olmayan `mp.solutions` API'sini kullanıyor; kurulu ortamda yaw hep 0 çıkar. | Ayhan + Eren |
| **Kişi 1 modeli çıkmaz (sıfır puan)** | Her aşamada try/except ve yedek yol (profil/video atlanır, yalnız landmark ile oturtulur). Akış asla çökmez. 3 prova yapılır. İkinci makine aynı etiketle hazır. | Eren |
| Süre 10 dk sınırına yaklaşır | Isınma, doku 1024'e düşürme, iterasyon azaltma. Her merge'de ölçüm (bilgi için). | Eren + Ayhan |
| Doku dikişleri / hayalet görüntü | İyi oturtma, segmentasyon maskesi, renk eşitleme, çok bantlı harmanlama. | Eren |
| MediaPipe profilde başarısız olur | Profilde landmark yerine silüet; video karelerinden ara açılar. | Ayhan |
| HEIC / EXIF / HEVC video / büyük dosya | `io.py` dönüştürür. Takımın telefonlarıyla (iPhone + Android) test edilir. | Eren |
| Git çakışmaları | Klasör sahipliği + ritüel + kancalar + küçük PR'lar. | Herkes |
| Colab / tünel kopması | Colab kullanılmıyor (04:50'de kesildi); test yerelde. | Eren |
| Kişisel veri ihlali | `data/` gitignored + pre-commit kancası + bulut yok + asistana yüz gösterme yok + silme scripti. | Herkes |
| Yükleme paneli / ağ | Kayıt ≤600 MB, hotspot, erken yükleme. | Eren |
| Yorgunluk | Uyku rotasyonu, 10:30 özellik dondurma. | Eren |
| 8 GB RAM'li M1 | Demo en güçlü laptop'ta yapılır (aday: Ayhan'ın RTX 4060'lı laptop'u), gereksiz uygulamalar kapatılır. | Eren |

---

## 13. Başlangıç: klonlama ve kurulum (herkes, ilk 15 dk)

1. **Araçlar:**
   - uv: macOS'ta `brew install uv`. Windows'ta `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`.
   - Node.js 20.19 ya da üstü.
   - Git kimliği: `git config --global user.name "<Adın>"`. E-posta olarak GitHub noreply adresini kullan.
   - Windows'ta `make` yoksa Git Bash ile çalış ya da Makefile'daki komutları elle çalıştır.
   - **Windows + NVIDIA GPU (Ayhan):** `backend/.python-version` 3.11 olduğu için uv kendi Python 3.11'ini ve kendi venv'ini kullanır. Sistemdeki Python 3.12 ve torch 2.11+cu128 kurulumuna dokunulmaz; `pip install torch` çalıştırılmaz. Ancak PyPI'daki Windows torch paketi CPU'ludur. CUDA için Eren `pyproject.toml`'a PyTorch indeksini ekler (lockfile Eren'de):
     ```toml
     [[tool.uv.index]]
     name = "pytorch-cu128"
     url = "https://download.pytorch.org/whl/cu128"
     explicit = true

     [tool.uv.sources]
     torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'win32'" }]
     ```
     `ml` ekstrası (Ultralytics) kullanılacaksa `torchvision` da doğrudan bağımlılık olarak aynı indeksle eklenir; aksi hâlde CPU'lu torchvision gelir.
2. **Klonla ve kur:**
   ```bash
   git clone https://github.com/erenkendir722/3d-model-hackathon.git
   cd 3d-model-hackathon
   make setup            # git kancaları + veri klasörleri + backend (temel) + frontend
   make setup-pipeline   # yalnız Eren ve Ayhan: torch, mediapipe, open3d...
   make models           # MediaPipe model dosyaları
   make check            # testler yeşil mi?
   ```
3. **Oku:** `CLAUDE.md` (git, sahiplik ve veri kuralları), `docs/conventions.md`, `docs/api.md`.
4. **Claude Code:** repoyu kök klasörden aç. Oturum başında git senkron kontrolü, her tur sonunda push hatırlatması otomatik çalışır (`.claude/settings.json`). Klasöre güven onayı istenirse onayla.
5. **İlk işler:** saat tabloları §5'te. En acil olanlar:
   - **Ayhan:** FLAME 2023 Open kaydı (`assets/flame/README.md`).
   - **Eren:** organizasyona sorular (§1, madde 5).
   - **Arda ve Anıl:** Ultralytics hesapları.
   - **Herkes:** takım fotoğraf çekimi. Fotoğraflar yalnız yerelde, `data/team/` altında durur.

## 14. Doğrulama (kontrol listesi)

- [x] Backend: `make test-backend` geçiyor, `/api/health` 200 dönüyor.
- [x] Frontend: `make test-frontend` ve `make build` hatasız.
- [x] Gitignore: `git check-ignore -v data/dev/x.jpg submission/a.glb assets/flame/flame2023_Open.pkl Hackathon_3D_Burun_Yarisma_Raporu.pdf` komutunda dördü de yok sayılıyor.
- [x] Pre-commit kancası `data/` altındaki dosyaları ve fotoğraf/video/model uzantılarını reddediyor.
- [x] `scripts/git_guard.sh` `start` ve `end` modlarında geçerli JSON üretiyor.
- [ ] `git ls-remote origin` çıktısında `refs/heads/main` görünüyor.
- [ ] Herkes klonladı; `make setup` ve `make check` yeşil.
- [ ] Yeni bir Claude Code oturumunda SessionStart git uyarısı görünüyor.
- [ ] GitHub'da PLAN.md tabloları düzgün görünüyor.
- [ ] Kapsam: F1–F19, tüm teslimler, 3 bonus ve 8 jüri sorusunun (`docs/jury_qa.md`) her birinin §2/§5'te bir sahibi ve hedef saati var.

## 15. Değişiklik günlüğü

### 6 Aralık 04:50 (Eren): Colab yedeği kesildi

- Test günü akış yalnız yerel makinede koşar. `notebooks/colab_backend.ipynb` yazılmayacak.
- **Neden:** kişisel veri kuralı ve ağ riski. FLAME'li makinede kişi başına süre ~10 sn; 10 dk sınırı için uzak GPU gerekmiyor.
- **Kalan:** `VITE_API_BASE` her uzak backend için çalışmaya devam eder (ör. başka makinedeki Docker, `docs/docker.md`).

### 5 Aralık 17:00 (Ayhan): ML ve veri hazırlığı plana işlendi

Ayhan'ın repo dışında, başka bir asistanla yaptığı ön hazırlık (veri setleri, iki YOLO eğitimi, mimari önerisi, fotoğraf giriş kapısı kuralı) bu planla karşılaştırıldı.

**Alınanlar**

| Nerede | Değişiklik |
|---|---|
| §1 karar 4, §8 | İki YOLO-cls (gözlük, alın) yerine **YOLO26s-seg** (7 sınıf) + **YOLO26s-pose** (18 burun noktası). Eğitildi (20:00); Arda ve Anıl'ın Ultralytics işi kalktı. İkisi de kritik yolda değil. |
| §1 karar 6 (yeni) | VGGT yalnız CP3 sonrası deney; CUDA + bayrak + ölçüm şartı. |
| §3 quality | Gözlük ve alın uyarısı YOLO-seg maskelerinden (`GLASSES`, `FOREHEAD_COVERED`). |
| §2 F2, §3 quality | **Yeni:** burun kapalı kontrolü (`NOSE_OCCLUDED`): maske yok/küçük, parçalı, solidity < 0,80 ya da orta bantta > %18 tanımsız piksel. Gözlük eşiği: güven ≥ 0,25 ya da yüz alanının ≥ %0,8'i. |
| §3 quality (hata politikası) | **"Uyar ama kilitleme":** uyarılar üretimi durdurmaz, ek onay penceresi yok. Üretimi yalnız zorunlu dosyanın eksik/okunamaz olması ya da ön fotoğrafta yüz olmaması durdurur. Diğer hatalarda yedek yol: en büyük yüz, otomatik sağ/sol değişimi, poz ne olursa oturtma, yüzsüz yan görünüm atlanır. Diğer ajanın son güncellemesiyle aynı ilke; biz yan görünümde yüz yoksa durdurmak yerine o görünümü atlıyoruz. |
| §3 fitting | FLAME pkl için chumpy saplaması → npz. YOLO-pose yalnız MediaPipe'ın yüz bulamadığı görünümde, ölçülürse. |
| §3 nose_refine | Ön/alt görünümde YOLO-seg burun konturu (A4). Profil silüeti kişi segmentasyonundan kalır. |
| §3 doku | Ağırlıkta kişi maskesi yerine ten maskesi (saç ve kıyafet dokuya girmez). YOLO-seg kulak ve boynu kapsamadığı için oralarda MediaPipe face-skin/body-skin. Kaş, göz ve dudakta ön görünüm kilidi. nvdiffrast/pytorch3d yok. |
| §3 süre | Video kareleri açı kutularından: 0°, ±25°, ±45°, ±75°. |
| §0, §12, §13 | RTX 4060'lı laptop demo adayı. Windows'ta CUDA'lı torch için uv indeksi. FLAME dosyasının kaynağı riski. |
| §9 | Dev setine FEI (88 kişi × 9 açı), AxonData (22 video) ve BIWI eklendi; lisans satırları. |

**Alınmayanlar**

| Öneri | Neden |
|---|---|
| `1 sahne birimi = 1 mm` | Sözleşmemiz metre (`docs/conventions.md`, `metadata.units = "m"`). Değişmez. |
| `backend/core/{multi_view_fitter, nose_refiner, uv_texture_baker, generate_3d_head}.py` | Karşılıkları zaten var: `pipeline/fitting/` (Ayhan), `pipeline/texture/` ve `orchestrator.py` (Eren). Klasör yapısı ve sahiplik değişmez. |
| Backend'in 12 araç için vertex ağırlığı JSON'u üretmesi | Ağırlıklar sabit FLAME topolojisinde bir kez `shared/flame_regions.json`'da tanımlanır ve frontend motorunda (Anıl) hesaplanır. Backend yalnız `metadata.json` (vertex_map, pivot, kameralar) verir. |
| Ölçek için göz dış köşeleri arası mesafe | Bu mesafe kişiden kişiye fazla değişir. İris çapı (11,7 mm) kalıyor. |
| Yan görünümleri ön fotoğrafın L*a*b* ortalamasına eşitleme (görüntü ortası kırpıntısıyla) | Her açıda kırpıntı farklı bir yüz bölgesine düşer. Örtüşen UV bölgesinde kazanç eşitlememiz kalıyor, L*a*b* uzayında. |
| `pip install` ve Python 3.12 varsayımı | Paketleri uv ile yalnız Eren ekler; kod 3.11 uyumlu kalır. |
| Kapıyı `src/data_prep/strict_gatekeeper.py` + `generate_3d_head.py` olarak eklemek | Karşılığı `pipeline/quality.py` (Ayhan); `/validate` yüklemede, orkestratör üretimde çağırır. Yeni dosya açılmaz. |
| Hazırlık klasöründeki video/renk modülünü olduğu gibi almak | 15:00'ten önce yazıldı ve kurulu mediapipe 1.3.0'da çalışmıyor (`mp.solutions` yok). Fikirleri alındı, kodu alınmadı. |

**Eren'in onayı ya da takibi gereken**
- `pyproject.toml` + `uv.lock`: Windows için PyTorch cu128 indeksi (§13).
- `THIRD_PARTY_LICENSES.md` + README lisans tablosu: YOLO26 seg/pose, CelebAMask-HQ, AFLW2000-3D, FEI, BIWI, AxonData. Ağırlıklar akışa girdiği PR'da güncellenir.
- `docs/architecture.md` ve `docs/jury_qa.md`: YOLO-cls → YOLO-seg/pose.
- `config.py` ve `.env.example`: `BURUN_ENABLE_CLASSIFIERS` açıklaması. VGGT denenirse `BURUN_ENABLE_VGGT`.
- Demo makinesi kararı (CP3).
- Yeni uyarı kodu `NOSE_OCCLUDED` (warning): `core/errors.py` + `docs/api.md` (Eren), `i18n/tr.ts` metni (Arda). Sözleşme değişikliği; aynı PR'da yapılır.
- Hata politikası: `/reconstruct` yalnız `MISSING_PHOTO` ve `UNSUPPORTED_FILE` için 400 döner. Ön fotoğrafta yüz bulunamazsa (`FACE_NOT_FOUND`) akış yedek yolla sürer ve uyarı verir; diğer hatalar da yedek yolla `warnings`'e düşer. `docs/api.md` ve `docs/architecture.md` (Eren). Arayüzde "Oluştur" düğmesi uyarılarla kilitlenmez (Arda).
