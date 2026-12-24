# Benzerlik planı: Burun 3D için en yüksek benzerlik

- **Sahip:** Eren (tek kişi).
- **Amaç:** portföy, ürün değil.
- **Başlangıç:** 8 Aralık 2026.
- **Ortak hafıza:** bu dosya, Mac ile laboratuvardaki RTX 3090'lı makine arasındaki ortak hafızadır. Claude'un belleği makineler arasında taşınmaz. Her faz sonunda **Durum** bölümü ve `docs/sonuclar/` güncellenir.

## Bir bakışta

| Faz | Ne | Makine | İş günü | Çıkış |
|---|---|---|---|---|
| 0 | Toparlama ve ölçüm altyapısı | Mac | 2–3 | Başlangıç sayıları ve puan kartı |
| 1 | Kalıcı kazançlar ve güvenlik ağı | Mac → **3090** | 3–5 | `v1.1` |
| 2 | Videodan tarama ve FLAME kaydı | **3090** | 7–12 | `v1.2` |
| 3 | Fotometrik ince ayar ve ayrıntı | **3090** | 4–7 | `v1.3` |
| 4 | Uygulamaya bağlama | Mac ya da 3090 | 4–6 | `v2.0` |
| 5 | Portföy paketi | Mac | 2–3 | README, demo videosu |
| | **Toplam** | | **22–36** | |

**3090'a geçiş 9 Aralık'ta, Faz 1 sürerken** (Eren'in kararı; plan Faz 2'nin başını öngörüyordu, §9). Faz 0, 1.2 ve 1.3 Mac'te yapıldı. Faz 1 10 Aralık'ta 3090'da kapandı (`v1.1`); fazlar sırayla 3090'da sürer.

## Durum

- [x] Faz 0: Toparlama ve ölçüm altyapısı (8 Aralık, etiket `faz-0`)
- [x] Faz 1: Kalıcı kazançlar ve güvenlik ağı (10 Aralık, etiket `v1.1`)
- [ ] Faz 2: Videodan tarama ve FLAME kaydı
- [ ] Faz 3: Fotometrik ince ayar ve ayrıntı
- [ ] Faz 4: Uygulamaya bağlama
- [ ] Faz 5: Portföy paketi

**15 Aralık: tarama kaydı (2.7, 2.8, 2.7b) geri alındı (Eren); main yine Yol 1'de ve aşağıdaki son ölçüm (v1.1) geçerli. Ayrıntı: Durum, 15 Aralık: geri alma.**

**22 Aralık: saç katmanı (2.8) yüz kaydı olmadan geri geldi: `BURUN_SCAN_DIR` verilince v1.1'in kafasının üstüne eklenir, başın saç altındaki arka köşeleri içeri alınır. Yüz ve doku aynı; Set B'de yalnız ±90° IoU değişti (0,917 → 0,919). Eren son hâli onayladı. Ayrıntı: Durum, 22 Aralık: saç katmanı.**

**22 Aralık: burun dokusunda dikiş düzleme (`texture/seam_level.py`): burnun UV parçaları arasındaki keskin ton basamakları kalktı. Videodan gelen açık-mavi ton da düzeldi. Geometri aynı; Set B'nin genel renk ölçüsü değişmedi (ΔE 5,533 → 5,543, göreli 5,380 → 5,401), burnun ΔE'si yedi görünümün altısında azaldı. Eren onayladı. Ayrıntı: Durum, 22 Aralık: burun dokusu.**

**22 Aralık: dikiş düzleme burundan bütün yüze genişledi: alın, yanak, dudak ve şakakta keskin ton basamağı kalmadı, göz çevresinde yalnız kirpik dibindeki kaldı. Kulak, yan saç ve boyun dışarıda; geometri ve saç aynı. Set B: ΔE 5,543 → 5,611, göreli 5,401 → 5,332. Akış 23,5 → 26,2 sn. Eren onayladı. Ayrıntı: Durum, 22 Aralık: yüz dokusu.**

**22 Aralık: ikinci çekim (`eren_2`, saç uzadı): hiçbir ayar değişmeden biçim ölçüleri tuttu (burun profili 1,229 → 1,185 mm). ±90° kameraların yanlışı bulundu ve ortak çekim halkasıyla azaltıldı; başın arkası ve kulaklar taramadaki yerine gidiyor. Yeni saçlı model `eren_2/20261222-164627_yeni-sac`: burun profili 0,725 mm (gerçek kamera; aracın kamerasıyla 1,126), ±90° IoU 0,954. Eren onayladı (23 Aralık). Ayrıntı: Durum, 22 Aralık: ikinci çekim.**

**23 Aralık: tarama tek komutta: `make scan KISI=<kisi>` videodan hazır tarama klasörünü çıkarıyor. Başın arkasını ve turları videodan kendisi buluyor, yarıda kalırsa kaldığı adımdan sürüyor, eksik çekimde Türkçe uyarıyor. Elle yapılan taramaya göre yeni çekimde saç yüzeyi medyan 0,7 mm farklı, ilk çekimde başın dış hattı 2,66 → 2,12 mm; yüz aynı, Set B aynı, 0 kusur. Süre 51 ve 100 dk. Yalnız Eren'in iki videosunda denendi. Eren onayladı. Ayrıntı: Durum, 23 Aralık: tarama tek komutta.**

**23 Aralık: uygulama taramayı yüklenen videodan tanıyor (`scan/run.py`, `find_scan`): videonun kendi taraması varsa saç kendiliğinden eklenir, `.env` ayarı gerekmez. Taraması olmayan videoda model saçsızdır; kimseye başkasının saçı takılmaz. `BURUN_SCAN_DIR` yalnız deneme için kaldı. Ayrıntı: Durum, 23 Aralık: tarama videodan tanınıyor.**

**23 Aralık: saçın gerçek dokusu, düzgün saç çizgisi; kulağın biçimi ve dokusu taramadan. Saçın dokusu ve kulağın kıvrımları taramanın 4K karelerinden geliyor; kulağın yüzeyi taramadan 0,3–0,5 mm uzakta (önce 1,0–2,7). Yüz yerinden oynamadı, Set B'de yüz ölçüleri aynı, 0 kusur (sayaç düzeltildi). Eren'in ilk gözle kontrolünden sonra ("genel renk sorunları var ve dışarıda duruyor … en tepede beyaz bi bölge var") tepedeki beyazlık, saçtaki lekeler, alındaki siperlik ve ensedeki açık çizgi düzeltildi. İkinci kontrolden sonra (24 Aralık: "yine saçta renk farklılıkları var. bu sefer boyunda da bozulmalar çıktı.") fotoğrafın ışığı saçın dokusundan çıkarıldı (sık saç her yerde tek renk) ve boynu bozan ense dokusu kaldırıldı. Süre 47 → 63,5 sn (yeni çekim; uygulamada 48 → 71). Eren yeni hâline gözle baktı ve onayladı (24 Aralık: "evet beğendim"). Ayrıntı: Durum, 23 Aralık: saç ve kulak.**

**24 Aralık: model üretme süresi yarıdan aza indi, model bayt bayt aynı. Uygulamada taranmış videoyla 67–71 → 28–29 sn, ilk çekimde 50 → 27, taraması olmayan videoyla 33 → 25, videosuz 20 → 13. Saç oyu ve videonun kareleri taramanın yanında saklanıyor; saç ve doku adımları yan yana, çekirdeklere bölünerek yürüyor. Eren onayladı. Ayrıntı: Durum, 24 Aralık: süre.**

**Son ölçüm (10 Aralık, 1.4 sonu + burun deliği açıklığı fotoğraflardan + doku GPU'da + ayrıntı dengeleme: 300 şekil bileşeni, gömme v4, göz bölgesi kaydırma, yeni ölçüm tanımı; gerçek Set B, açı başına 3 kare, burun ince ayarı kapalı, video ağırlığı 0,15; `make eval`, 3090; akış ~23 sn):**
- Sayılar: profil burun konturu 1,23 mm, ±90° IoU 0,917, burun genişliği 1,11 mm, kanat konumu 1,12 mm, ΔE2000 5,53 (göreli 5,38), keskinlik 0,954 (sol 45° 0,932, sağ 45° 0,954), yüz noktası hatası 1,63 mm, göz açıklığı IoU 0,727 (göz ekseninde +1,89 mm), kapak açıklığı farkı 0,43 mm, burun deliği IoU 0,568 (alan oranı 1,48, merkez farkı 1,71 mm), sırt sapması 1,16 mm, 0 kusur.
- Faz 0 modeli (`ab3b186`) aynı tanımla: profil 2,99 mm, ±90° IoU 0,894, burun genişliği 2,41 mm, kanat 2,10 mm, ΔE 6,61 (göreli 8,13), keskinlik 0,826, yüz noktası 2,85 mm, göz açıklığı IoU 0,652, burun deliği IoU 0,523, sırt 1,46 mm, 24 sivri (burun 10, dudak 6, göz çevresi 4).
- 1.4'ten önce (`37dd581`): profil 1,24 mm, IoU 0,915, burun genişliği 0,95 mm, kanat 1,25 mm, ΔE 5,52 (göreli 5,38), keskinlik 0,891, yüz noktası 1,68 mm, göz açıklığı IoU 0,726, burun deliği IoU 0,531, sırt 1,19 mm.
- Göz bölgesi kaydırmasından önce (gömme v4, `e921fe4`): göz açıklığı IoU 0,693 (+2,47 / −0,02 mm), yüz noktası 1,96 mm, profil 1,32 mm, burun genişliği 1,77 mm, kanat 1,72 mm, sırt 1,18 mm, ΔE 5,72 (göreli 5,59), keskinlik 0,88.
- **Ölçüm tanımı değişti (gömme v4, 1.8):** Set B kamerası PnP'yi gömme noktalarıyla kurar; göz noktaları bu kümenin yarısıdır. Aşağıdaki eski sayılar yanlış göz noktalarıyla ölçüldü, karşılaştırmada kullanılmaz. Gömme v4'ten önceki main (`8f938bf`) yeni tanımla: yüz noktası 2,60 mm, kapak açıklığı 2,95 mm, göz açıklığı IoU 0,45, burun genişliği 2,16 mm, kanat 1,82 mm, sırt 1,69 mm, profil 1,18 mm, ±90° IoU 0,918, göreli ΔE 6,21, keskinlik 0,88.
- Ön, ±45° ve ±90° her biri 3 karenin ortalaması; alttan ve üstten tek kare.
- Puan kartı (Faz 0 başlangıcı) 9,0 / 20: A1 3,0 · A2 2,5 · A3 1,0 · A4 0,5 · A5 2,0. Yeniden puanlama Faz 1 sonunda.
- Başlangıç kaydı: `docs/sonuclar/`.
- **Eski tanımla (gömme v3) ölçülenler, tarihçe:**
  - 1.7 sonu (`8f938bf`): profil burun konturu 1,12 mm (sabit kamerayla 1,02; 1.1 bloğu), ±90° IoU 0,927, ΔE2000 5,38 (göreli 5,14), keskinlik 0,89, yüz noktası hatası 1,63 mm, göz kapağı açıklığı farkı 0,57 mm, kanat konumu 0,68 mm, burun genişliği 0,70 mm, sırt sapması 0,59 mm, 0 kusur.
  - Doku kusurlarından (1.7) önce (`9d7f187`): ΔE 5,37 (göreli 5,16), keskinlik 0,82; öbür ölçüler aynı.
  - Tek kareli eski ölçümle (profil 1,35 mm, IoU 0,941 …) karşılaştırılmaz.
  - Kapaklardan önce (`054e07b`): profil 1,02 mm (işaretli −0,13; sağ 1,21, sol 0,83), IoU 0,927, ΔE 5,46, keskinlik 0,82, yüz noktası 1,82 mm, kapak açıklığı 2,97 mm, kanat 0,94 mm, genişlik 0,83 mm, sırt 0,53 mm, 0 kusur.
  - Aynı ölçümde ince ayar açıkken (`3cab691`'in varsayılanı): profil 2,25 mm, yüz noktası 1,60 mm, kanat 0,76 mm, genişlik 0,74 mm, 12 sivri.
  - Daha eski sayılar (profil 1,69 mm, ΔE 4,28, yüz noktası 1,45 mm …) kopya Set B'de, yani modelin kendi girdisinde ölçülmüştü.

**9 Aralık, 3090: Set B'nin beş ana fotoğrafı Set A'nın kopyası çıktı.**
- `front`, `right45`, `left45`, `right90` ve `left90` Set A'dakilerle bayt bayt aynı (aynı md5, çekim saati 14:26–14:27). Gerçekten ayrık olanlar yalnız `below` ve `above` (14:37).
- Mac'teki ölçüm açıları 3090'dakilerle 0,6° içinde aynı; yani Mac'te de böyleydi. 0.6'daki "Set A'nın 45°'leri ~31°, Set B'de 35° ve 21°" farkı fotoğraftan değil, akışla ölçümün açı tanımlarının farklı olmasından geliyordu.
- Sonuç: Faz 0–1'deki sayılar bu beş görünümde modelin kendi girdisinde ölçüldü. Silüete oturtulan kazançlar (1.3'te profil konturu 4,42 → 1,69 mm) aşırı uyum içerebilir.
- ✔ 9 Aralık: Set B'nin beş açısı yeniden çekildi (11:33–11:36; arka kamera 2×, 53 mm, 16:9, Set A ile aynı). Açı başına 3 kare çekildi; seçimde yalnız çekim kalitesine bakıldı (açı, keskinlik, kırpma, ifade), modelle örtüşmeye bakılmadı. MediaPipe açıları: 45°'ler +50° ve −37° (Set A'da +34° ve −16°).
- **Gerçek Set B'de başlangıç (3090, cuda):**

  | Ölçü | Faz 0 (`ab3b186`) | main (`3cab691`) | main, ince ayar kapalı |
  |---|---|---|---|
  | Profil burun konturu (mm) | 3,39 | 1,75 | 1,35 |
  | Bantta en büyük (mm) | 10,79 | 4,13 | 3,70 |
  | İşaretli kontur (+ = model önde, mm) | +2,52 | −2,24 | −0,35 |
  | ±90° IoU | 0,913 | 0,941 | 0,941 |
  | Burun genişliği (mm) | 0,70 | 0,97 | 0,94 |
  | Kanat konumu (mm) | 0,73 | 0,75 | 0,92 |
  | ΔE2000 medyanı | 5,02 | 5,35 | 5,35 |
  | Keskinlik | 0,75 | 0,82 | 0,81 |
  | Yüz noktası (mm) | 2,16 | 1,66 | 1,84 |
  | Burun sırtı yanal (mm) | 0,86 | 0,84 | 0,86 |
  | Sivri çıkıntı | 24 | 12 | 0 |

  - Faz 0 modeli `ab3b186`'nın akışıyla (worktree) üretildi, bugünkü ölçüm koduyla ölçüldü.
  - main, Faz 0'dan açıkça iyi. Ama burun ince ayarı ayrık profillerde burnu ~2 mm fazla geri çekiyor ve 12 sivrinin hepsi ondan geliyor. Önden ölçülere (yüz noktası, kanat) ise yarıyor.
  - ΔE özeti 5,02 → 5,35 kötüleşmiş görünüyor, ama görünüm × bölge hücrelerinin çoğunda main eşit ya da iyi. Özet bölge medyanlarının medyanı olduğu için, yanak düzelince ortanca dilim dudağa kaydı. Asıl renk sorunu ışık: profillerde model 8–18 L* koyu (dudak, burun, göz çevresi).
- Eren'in kararı (9 Aralık): önce burun ince ayarı (1.3) gerçek Set B ile yeniden ele alınır, sonra 1.1, 1.4, 1.6.

**9 Aralık: burun ince ayarı (1.3) gerçek Set B ile yeniden ölçüldü. Ayrık veride ince ayarsız burun daha iyi; ince ayar varsayılan olarak kapatıldı.**
- **Yöntem:**
  - Oturtma bir kez yapıldı ve önbelleğe alındı. 13 varyantta yalnız ince ayar değişti; burun dışı geometri birebir aynı.
  - Profil, Set B'nin 6 profil karesinin hepsinde ölçüldü (açı başına 3 kare). Her kare iki kamerayla ölçüldü: her modelin kendi kamerası (eval'in yöntemi) ve ince ayarsız modelden kurulan sabit kamera.
  - Tek karelik ölçüm kararı taşımıyor: kareler arası SS 0,4 mm. Örneğin seçilen `right90` karesi, ince ayarsız model için altı karenin en kötüsüydü.
- **Sonuç (Set B, 6 kare, sabit kamera; dilimler işaretli, + = model önde):**

  | Varyant | Kontur (mm) | Üst | Orta | Alt | Yüz noktası (mm) | Kanat (mm) | Genişlik (mm) | Sivri |
  |---|---|---|---|---|---|---|---|---|
  | İnce ayar kapalı | **1,02** | +0,39 | −0,86 | −0,07 | 1,84 | 0,92 | 0,94 | 0 |
  | main | 2,23 | −2,26 | −2,75 | +0,88 | 1,66 | 0,75 | 0,97 | 12 |
  | Silüetsiz (yalnız burun noktaları + kanat) | 1,84 | +0,10 | −2,70 | +0,60 | 1,68 | 0,73 | 0,81 | 2 |
  | Silüetsiz, yalnız ön + 45° gözlem | 1,87 | −0,40 | −2,86 | +0,65 | 1,67 | 0,60 | 0,93 | 2 |
  | Uç terimi yok | 1,69 | −1,80 | −1,42 | +0,96 | 1,67 | 0,75 | 0,85 | 9 |
  | Silüet ağırlığı yarım | 1,88 | −1,42 | −2,50 | +0,89 | 1,64 | 0,71 | 0,91 | 2 |
  | 6 tur düzleştirme | 1,96 | −1,90 | −2,33 | +0,83 | 1,64 | 0,75 | 0,96 | 2 |

  - Yüz noktası, kanat, genişlik ve sivri sütunları standart ölçümden (`make eval`).
  - Her ince ayar varyantı ayrık profili kötüleştiriyor; burun sırtı 1,5–2 mm geriye gidiyor.
  - Önden ölçülerdeki kazanç yalnız burun noktalarından geliyor; göz değişmiyor, dudak kötüleşiyor.
- **Neden 1: Set A profillerinde arka plan beyaz.**
  - Burun sırtında ten ile arka plan neredeyse aynı tonda (gri ~214 ve ~220). Bu yüzden kenar yok ve segmentasyon sırtı 3–5 mm kesiyor. İnce ayar bu kesik silüete oturuyor.
  - İnce ayarın maskesi (yalnız MediaPipe) ile eval'in maskesi (MediaPipe ∪ YOLO) burun kökünde 1,7–3,3 mm ayrışıyor.
  - Set B'de arka plan koyu (gri ~70, ten ~200). Kenar maske konturunda keskin, iki maske aynı.
  - Set A profilleri ince ayarsız burnu sırtta +3,3 / +5,2 mm önde ölçüyor; Set B'nin altı karesi aynı burnu yerinde buluyor.
- **Neden 2: 45°'de MediaPipe sırt noktaları.**
  - Silüet kullanılmasa da burun noktaları sırtı ~2 mm geri itiyor. 45°'de MediaPipe'ın sırt noktası burnun yanağa teğet görünen kenarına oturuyor, orta hatta değil. Gömme onu orta hat noktası saydığı için sırt geri çekiliyor.
  - Aynı sapma Set B'de de olduğu için MediaPipe tabanlı ölçü (45°'de burun noktası 2,9 → 2,0 mm) kendini doğruluyor. Keskin silüet ise tersini gösteriyor.
- **Sivri çıkıntılar:**
  - Burundaki 10 sivri silüet teriminden geliyor; silüet ağırlığı yarıya inince ya da 6 tur düzleştirmeyle kayboluyor.
  - Glabella çevresindeki 2 sivri, burun noktaları kullanılan her varyantta kalıyor.
  - Kanat terimi kaldırılınca sivri sayısı 17'ye çıkıyor.
- **İnce ayarın kendi emniyet denetimi de güvenilmez:** kontur kötüleşmesini Set A profillerinde ölçüyor. Yalnız ön gözlemli varyant bu yüzden reddedildi.
- **Karar:** `BURUN_ENABLE_NOSE_REFINE` varsayılanı `false`. `make doctor` artık yalnız açıldığında not düşüyor. Kod yerinde ve ağırlıkları adlandırıldı (`nose_refine.py`).
- **Bedel:** alttan kanat ve genişlik kötüleşiyor (0,56 / 0,40 → 0,91 / 1,10 mm). Önden genişlik ise iyileşiyor (1,53 → 0,78 mm).
- **İnce ayarı yeniden açmanın yolu:**
  - Set A'nın iki profili koyu arka planla yeniden çekilir.
  - Silüete kenar kontrastı denetimi eklenir: kenarı görüntüde doğrulanmayan satır kullanılmaz.
  - 45° görünümlerde orta hat sırt noktaları bırakılır.
  - Bunlar gerçek Set B'de 6 kareyle yeniden ölçülür.
- 3090'da kopya Set B ile ilk ölçüm (cuda): profil 1,635 mm, IoU 0,874, ΔE 4,70, keskinlik 0,865, yüz noktası 1,435 mm, kanat 0,744 mm, genişlik 0,622 mm, sırt 0,316 mm, 12 sivri.
  - Mac'e göre ΔE farkı (4,28 → 4,70) platformdan geliyor: bölge medyanlarının medyanı kırılgan, burun bölgesinin medyanı 4,28 → 4,75 oynadı.
  - İki cuda çalıştırması aynı geometriyi veriyor; ΔE ±0,001 oynuyor. YOLO CPU'da çalışınca profil konturu 1,635 → 1,556 mm oluyor. Karşılaştırmalar yalnız aynı makinede ve cuda ile yapılır.
- Göz tanısı (bütün görünümlerde, ayrık `below` ve `above` dahil): modelin kapak açıklığı fotoğraftakinden 2,4–4,2 mm büyük; fark üst kapakta, alt kapak doğru. 1.1'in kapak maddesi bunu hedefler.

**9 Aralık: göz kapakları (1.1). Kapak açıklığı artık fotoğraflara uyduruluyor; varsayılan açık.**
- **Neden açıktı:** oturtma çıktıyı nötr ifadede üretir (ψ = 0) ve kapakları ifadeyle de kapatmıyordu (|ψ| ≈ 0,01; ifade düzenlileştirmesi). Kapaklar FLAME şablonunun geniş açıklığında kalıyordu.
- **Yöntem (`fitting/eyelids.py`, oturtmadan hemen sonra, `BURUN_ENABLE_EYELID_FIT`):**
  - Göz başına iki kapak modu: üst kapağın orta noktaları 1 mm iner ya da alt kapağın orta noktaları 1 mm çıkar. Modlar FLAME ifade uzayından (100 bileşen) çözülür, sonra göz çevresine maskelenir; göz küresi oynamaz.
  - Modda köşeler, öbür kapak ve öbür göz yerinde kalır (ağırlık 10); maskenin geçiş bölgesi de (kaş altı, yanak üstü, burun kökü) kımıldamaz (ağırlık 1). Bu koşul olmadan ifade uzayı kapakla birlikte kaşı ve yanağı da oynatıyordu: geçiş bölgesi kapağın 1,6 katına kadar.
  - Genlikler fotoğraflardaki MediaPipe kapak noktalarına, oturtmanın kameralarıyla uydurulur (Huber). Görünüm başına göze bir kayma da çözülür; köşeler bu kaymayı sabitler. |yaw| > 60° görünümler ve kameraya dönük olmayan göz sayılmaz.
  - Kapak inerken göz küresine giren vertex dışarı itilir: ifade uzayında 3 mm inişte 7–17 vertex küreye ~1 mm giriyordu.
  - Eren'in çekiminde üst kapaklar 2,99 / 2,88 mm indi, alt kapaklar 0,54 / 0,30 mm aşağı kaydı (sağ / sol). Köşe kayması ≤ 0,19 mm, küreye giren vertex yok. Akış süresi değişmedi (~54 sn).
- **Sonuç (Set B, 3 kare):**

  | Ölçü | Önce | Sonra |
  |---|---|---|
  | Göz kapağı açıklığı farkı (mm) | 2,97 | **0,57** |
  | İşaretli (+ = model daha açık) | +2,97 | +0,52 |
  | Üst kapak (+ = modelde yukarıda) | +2,24 | +0,19 |
  | Yüz noktası (mm) | 1,82 | 1,63 |
  | Kanat konumu (mm) | 0,94 | 0,68 |
  | Burun genişliği (mm) | 0,83 | 0,70 |
  | ΔE2000 medyanı | 5,46 | 5,37 |
  | Keskinlik | 0,82 | 0,82 |
  | Profil burun konturu (mm) | 1,02 | 1,12 |
  | Sırt sapması (mm) | 0,53 | 0,59 |
  | Kusur | 0 | 0 |

  - Göz noktası hatası her görünümde düştü (ön 1,57 → 1,13, üst 1,32 → 0,66 mm). Göz çevresi ΔE'si yedi görünümün hepsinde iyileşti (özet 5,7 → 5,5). Kalan en büyük fark `right45`'te: açıklık +1,16 mm, alt kapakta.
  - Kanat ve genişlikteki kazanç burun şeklinden değil, ölçümün kamerasından geliyor. Kapak noktaları artık oturduğu için PnP doğrulaşıyor: ön görünümde pitch −18,7° → −16,2°.
  - Profil konturu ve sırt sapmasındaki kötüleşme de ölçümden. Burun geometrisi oynamadı (en büyük 0,11 mm, burun kökünde). Sabit kamerayla altı profil karesi birebir aynı ölçülüyor (1,02 ± 0,39 mm). Fark tek karede (`right90` 1. kare, 1,82 → 2,34 mm): kontur hizasının ölçeği 0,983 → 1,000'e kaydı. Profil hizası göz bölgesine duyarlı (Sırada).
  - ΔE özetinde alın 3,5 → 3,9 ve burun 7,1 → 7,4 tek görünümden (`right45`) geliyor; bölge medyanlarının medyanı bu görünümle kaydı.
- **Denenip alınmayan:** köşe ağırlığı 1, geçiş bölgesi 0,3. Açıklık biraz daha iyiydi (0,51 mm), ama dış köşeler 0,7–0,9 mm kaydı. Göz köşeleri bağla kemiğe tutunur, kapakla oynamaz.
- **Bakış yönü maddesi bırakıldı:** FLAME göz küresi tam küreye 0,26 mm içinde uyuyor (kornea çıkıntısı yok, ön kutup +0,04 mm). Döndürmek yüzeyi değiştirmez; iris zaten dokudan geliyor.
- **Gözle kontrol (Eren):** kapakların şekli; özellikle iç ve dış köşe çevresi ile kaş altı.

**9 Aralık: doku kusurları (1.7). Görülmeyen boyun tek alandan doluyor; yanak ve şakaklarda video kareleri yerine fotoğraflar baskın.**
- **Neden:** 1.1'in gözle kontrolünde Eren'in ekran görüntülerinde şunlar vardı: boyun tabanında düz renkli bloklar ve kırık kenar, sağ kulakta parçalı doku, alında ve şakakta açık renk dikdörtgen leke, tepede çizgi ve koyu yama. Faz 1 çıkış kapısı A2 ≥ 3 ve A5 ≥ 3 istiyor.
- **Yöntem:** doku tanı aracı (yalnız sayı). Akış Set A ile çalışır, `bake_texture`'ın ara dizileri yakalanır: texel başına kaynak (görünüm, bölge dolgusu, kafa arkası dolgusu, push-pull), baskın görünüm ve son renk. Bölge başına sınıf oranı, L* dağılımı ve 2 mm vokselde komşu |ΔL*| (dikiş) ölçülür. Üst yüzde 5 mm hücrede son dokunun en iyi fotoğraftan (en yüksek ağırlıklı) sapması lekeyi verir.
- **Boyun tabanı:**
  - Hiçbir görünüm görmüyor. Önü ayrı bir dolguyla (en yakın görülen boyun derisi, 15 mm'den uzakta onun medyanı) düz L* 36'ya, arkası kafa arkası dolgusuyla L* 46'ya boyanıyordu. Buluştukları yerde 10 L* dikiş vardı.
  - Artık görülmeyen bütün boyun kafa arkası dolgusunun harmonik alanından ve ayna ayrıntısından doluyor (`hair_fill.NECK_Y`). Taban L* 44/46/48 (p10/50/90), dikiş yok. Eski dolgu yalnız yedek.
  - Kenarın kırıklığı geometride değil: alt halka 30 vertex, kenar ~20 mm, yükseklik açıyla düzgün değişiyor (önde −179, yanlarda −115 mm). FLAME'in kaba konturu; topoloji sabit olduğu için dokunulmadı.
- **Şakak lekesi:**
  - Sol şakakta 25 × 56 mm'lik dikey bir şerit en iyi fotoğraftan 10 L* açıktı; hücrelerinin %70'ini `video_1` dokuyordu.
  - Video kareleri tek bir ton eğrisinden geçiyor, ama otomatik pozlamaları kare başına ±6 L* oynuyor (`video_1` +6). Kareler fotoğraflardan da bulanık.
  - Video ağırlığı 0,3 → 0,15 (`VIDEO_VIEW_WEIGHT`). Artık yüzeye ~50°'ye kadar eğik bakan fotoğraf, dik bakan video karesine baskın geliyor.

  | Video ağırlığı | Keskinlik | Leke std (L*) | Göreli ΔE | Göreli yanak | Göreli burun |
  |---|---|---|---|---|---|
  | 0,3 (önce) | 0,82 | 4,06 | 5,16 | 3,85 | 6,40 |
  | 0,2 | 0,87 | 2,96 | 5,15 | 4,04 | 6,13 |
  | **0,15** | **0,89** | 2,35 | 5,14 | 4,19 | 6,02 |
  | 0,08 | 0,90 | 2,10 | 5,14 | 4,28 | 6,17 |

  - Leke std: üst yüzde 5 mm hücrelerde son doku − en iyi fotoğraf.
  - Yanaktaki göreli artış tek görünümden (`left90` 3,85 → 4,19): sol yanak artık 45° fotoğraftan geliyor. Set A'da kamera sola gittikçe sol yan daha parlak görünüyor (`left45` +2,8, `video_1` +6 L*); hangisinin doğru olduğu belirsiz.
- **Ölçüme göreli renk farkı eklendi (`make eval`, "göreli"):** görünüm başına tek kanal kazancı (doğrusal RGB; pozlama ve beyaz dengesi) modelden fotoğrafa uydurulur, kalan fark ölçülür. Set B koyu arka planla çekildiği için telefon yüzü Set A'dakinden parlak tutuyor; mutlak ΔE daha parlak dokuyu ödüllendiriyordu. Göreli 5,14, mutlak 5,38: renk farkının çoğu genel pozlama değil, bölgesel.
- **Sonuç (`make eval`):** keskinlik 0,82 → 0,89, ΔE 5,37 → 5,38, göreli ΔE 5,16 → 5,14. Geometri ölçüleri aynı, akış 54 sn.
- **Denenip alınmayanlar:**
  - Renk eşitleme (`texture_equalize`; bütün görünümler ön fotoğrafa): her bölge ~2 L* koyulaştı. Alın ΔE 3,9 → 5,6, yanak 4,3 → 5,2, keskinlik 0,82 → 0,77.
  - Yalnız video karelerinin pozlamasını fotoğraflara uydurmak (kare başına L*a*b*): şeridi kısalttı ama göreli ΔE'de yanak 3,85 → 4,69 ve alın 3,21 → 3,60 kötüleşti (burun 6,40 → 5,47 iyileşti). Yalnız L ile de benzer. Video ağırlığı 0,15 ile birlikte kazancı kalmıyor.
  - Kulak başına tek görünüm (o kulağı en çok gören fotoğraf): 45°'den kulak ΔE iyileşti (4,9 → 4,3), 90°'den kötüleşti (6,3 → 6,8).
- **Açık:**
  - Kulak: %73'ü 90° profillerden, sağ kulağın %18'i `right45`'ten geliyor; ikisinin buluştuğu yerde 4,4 L* dikiş var (kulak içinde 2,4). FLAME kulağı gerçek kulağa oturmadığı için iki açı aynı kulağı farklı yere yapıştırıyor. Kalıcı çözüm geometride (Faz 2).
  - Tepe: dolgu ile görülen saç arasında L* sıçraması yok (sınırın 8 mm içinde iki yan da medyan 9–10). Ayna ayrıntısı saçta %92 isabet ediyor. Görüntüdeki çizgi ve koyu yama sayıyla yakalanamadı.
  - Burun ucundaki parlama dokuya işlenmiş (Faz 3).
- **Gözle kontrol (Eren):** boyun tabanı, şakaklar, yanaklar ve tepe.

**9 Aralık: gözde ve kulakta "üst üste binme" ve göz çevresi gömmesi (1.8). Kaynak video değil: gözde gömme, kulakta geometri.**
- **Neden:** Eren gözde ve kulakta çift görüntü gördü; videodan mı diye sordu. Tanı doku tanı aracıyla yapıldı, yalnız sayıyla.
- **Kulak:**
  - Video payı sağda %0,6, solda %4. Sağ kulak %69 sağ 90°, %31 sağ 45° fotoğraftan geliyor.
  - İki fotoğraf kulakta hiç örtüşmüyor (sıfır kaymada NCC ≈ 0). FLAME kulağı gerçek kulağa oturmadığı için iki açı kulağı farklı yere yapıştırıyor (1.7'deki açık). Kalıcı çözüm Faz 2.
- **Göz, tanı:**
  - Modelde önden görünen göz küresi fotoğraftaki gözden 5,1 mm dışa, 2,0 mm yukarı kayıktı ve 3 mm basıktı (Set B, yeni ölçü `eye_opening_iou` 0,28).
  - Fotoğrafın gözü kapak derisine boyanıyordu. Kürenin ön fotoğrafın açıklığı dışında kalan bandı (%37–49) başka görünümlerden boyanıyordu: %68–85'i video karelerinden. Video karelerinin açıklık maskesi yok, göz bölgeleri ön fotoğrafa göre 1–3,5 mm kayık.
  - Kök neden MediaPipe → FLAME gömmesinin 16 göz noktası. Şablonda alt kapak noktaları kapak kenarının 4,3–4,6 mm altında, kapak derisindeydi. Dış köşe 3 mm içeride ve aşağıda, 246 alt kapakta, iç köşe ve 173 göz ekseninin ~5 mm altındaydı.
  - Kalibrasyon (`ml/calibrate_mp_embedding.py`) oturtmanın kendi yüzeyine ışın çarptırdığı için oturtmanın hatasını öğrenmişti. Oturtma ve Set B ölçümü aynı noktaları kullandığı için model kendi kendini doğruluyordu.
  - 1.1'deki "üst kapak 3 mm iniyor" ve "açıklık farkı 0,57 mm" bu yanılgıydı; doğru noktalarla fark 2,95 mm.
  - Video tamamen çıkarılınca (oturtma + doku) gözdeki kayma pek değişmiyor (sol köşe 2,8 → 2,1 mm). Geometri ölçüleri kötüleşiyor: yüz noktası 1,63 → 1,73 mm, profil 1,12 → 1,21 mm.
  - Video yalnız dokudan çıkarılınca bandı sol 45° dolduruyor. Göreli ΔE göz çevresinde 5,58 → 5,74, boyunda 4,57 → 4,79.
- **Yöntem:**
  - Gömme v4 (`embedding.flame_eye_contour_targets`): 16 göz noktası FLAME'in gerçek göz açıklığının kenarında. Açıklık, şablona önden ortografik bakışta görünen göz küresinin sınırı (0,1 mm ızgara).
  - Dış köşe kürenin dış ucunda. İç köşe kürenin iç ucundan 4 mm içeride: FLAME'de kürenin iç ucuyla köşe arasında ~8 mm'lik gömük bir göl var, gerçek gözde gözyaşı eti ~4 mm.
  - Kapak noktalarının göz boyunca dağılımı eski kalibrasyondan; o MediaPipe'ın kendi düzeni.
  - Yeni ölçü `eye_opening_iou` (`docs/sonuclar/README.md`): çizimde görünen küre ile fotoğraftaki MediaPipe göz konturunun örtüşmesi, merkez farkı, kaplanmayan ve taşan pay.
- **Sonuç (Set B; iki model, iki ölçüm tanımı; eski gömme bellekte yeniden kurularak):**

  | Ölçü | main, eski tanım | v4, eski tanım | main, yeni tanım | v4, yeni tanım |
  |---|---|---|---|---|
  | Göz açıklığı IoU | 0,275 | 0,333 | 0,453 | **0,693** |
  | Merkez farkı, eksen / dik (mm) | +5,1 / −2,0 | +4,2 / −2,5 | +3,3 / +0,1 | **+2,5 / 0,0** |
  | Kapak açıklığı farkı (mm) | 0,57 | 3,04 | 2,95 | **0,44** |
  | Yüz noktası (mm) | 1,63 | 1,82 | 2,60 | 1,96 |
  | Burun genişliği (mm) | 0,70 | 0,89 | 2,16 | 1,77 |
  | Kanat konumu (mm) | 0,68 | 0,72 | 1,82 | 1,72 |
  | Sırt sapması (mm) | 0,59 | 0,40 | 1,69 | 1,18 |
  | Profil burun konturu (mm) | 1,12 | 1,09 | 1,18 | 1,32 |
  | ±90° IoU | 0,927 | 0,925 | 0,918 | 0,915 |
  | Göreli ΔE | 5,14 | 5,39 | 6,21 | 5,59 |
  | Keskinlik | 0,89 | 0,91 | 0,88 | 0,88 |

  - Göz açıklığı iki tanımda da iyileşiyor. Doğru tanımla v4 profil dışında her ölçüde önde. Eski tanımda burun genişliği (+0,2 mm) ve renk (+0,25) kötü görünüyor; o tanımın göz noktaları yanlış.
  - Kapak oturtması artık kapağı neredeyse hiç indirmiyor: 0,1–0,7 mm (önce 3,0–3,2). Önden görünen küre fotoğrafın açıklığını dikeyde dolduruyor; küredeki video payı %33 → %23.
  - Akış süresi aynı aralıkta (54–66 sn; farklar paralel çalıştırmalardan). Gömme önbelleği bir kez yeniden kurulur.
- **Kalan:**
  - Gözler ~2,5 mm dışa kayık ve kantal eğim tutmuyor. Set A ön görünümünde iki göz 2,6–3,9 mm dışa kayık; iç köşe ~1,6 mm yukarıda, dış köşe ~1,5 mm aşağıda.
  - Ön kamerada model fotoğraftan %3,7 büyük izdüşüyor. Benzerlik dönüşümünden sonra da gözde 2,2 mm artık kalıyor: FLAME şekil uzayı bunu burnu bozmadan veremiyor.
  - 300 şekil bileşeni denendi; göz kayması değişmedi (1.4'te ayrıntı).
- **Kapak modları:** köşeler artık gerçek göz köşesinde. Kapak 1 mm oynayınca köşe en çok 0,25 mm kıpırdıyor (eskiden < 0,1). Köşe ağırlığı 30'da bu 0,06'ya iniyor ama alt kapak modunda bir vertex 2,3 mm oynuyor; ağırlık 10'da kaldı. Genlikler 0,7 mm'nin altında olduğu için etkisi ≤ 0,2 mm.
- **Denenip alınmayanlar:**
  - Göz kutusu yalnız ön fotoğraftan, bant kapak rengiyle: göz çevresi göreli ΔE 5,58 → 5,51, ama küre ΔE 5,49 → 5,78.
  - Göz bölgesinde görünüm başına doku hizalaması (kapak ve köşe noktalarından kayma). Gömme v3'te göz çevresi 5,58 → 5,44, burun 6,02 → 5,55. v4'ün üstünde keskinlik 0,88 → 0,91, burun 5,92 → 5,53, ama göz çevresi 6,63 → 7,46.
  - Video dokudan ya da tamamen çıkarıldı (yukarıda).
- **Gözle kontrol (Eren, 9 Aralık):**
  - Önden ve 45°'den ciddi düzelme var. 45°'de gözler hâlâ farklı yöne bakıyor gibi.
  - Gözlerin yeri (kalan 2,5 mm) hafifçe fark ediliyor, ama genel iyi.
  - Burunda fark yok; alttan burun delikleri sorunlu (1.6). Kulak değişmedi.
- **Göz bölgesi kaydırma (9 Aralık, `fitting/eyelids.py`):**
  - Kapak oturtmasına göz başına üç geometri modu eklendi: yüz düzleminde x ve y kaydırma (mm), göz merkezi çevresinde dönme (derece, kantal eğim). Kapak genlikleri ve görünüm başına kaymalarla birlikte çözülür.
  - Öncül: geometri 0,02, görünüm kayması 0,05. Bütün görünümlerde ortak kalan kayma geometriye geçer, görünüme özgü kalan kamerada kalır. Sentetik sahnede (3 görünüm) kaymanın %85–89'u, dönmenin %96'sı geri bulunuyor; kapak genlikleri 0,03 mm içinde.
  - Ağırlık: göz küresi katı taşınır. Çevre göz merkezi çevresinde elipsle söner (kapak maskesinin elipsi, oran 1 → 2,2). Göz çukuru küreyle birlikte taşınır (merkezin 12 mm gerisine kadar tam, 20 mm'de sıfır). Orta hatta doğru da söner (iç köşede tam, orta hatta sıfır): iki göz içe kayınca burun sırtı ezilmez.
  - Kusur zarfı (şablon, iki göz içe ve zıt dönme): kapak maskesiyle ±3 mm / 4°'de 2, ±4 mm / 6°'da 17 sivri çıkıyordu. Bu ağırlıkla 0 ve 4. Sınırlar kusursuz zarf: kayma ±3 mm, dönme ±4°. Testte sınırların köşesi denetlenir.
  - Eren'in çekiminde sağ göz 0,9 mm içe, 0,85 mm aşağı, −3,0°; sol göz 2,0 mm içe, 0,6 mm aşağı, +2,5°. Kapak noktası hatası 0,93 → 0,82 mm.
  - Set A ön görünümünde göz köşesi artığı sağda 2,8 → 2,1 mm, solda 4,0 → 2,0 mm; dikte 1,7 → 0,3–0,7 mm. Benzerlik dönüşümünden sonra göz artığı 2,2 → 1,4 mm.

  | Set B (yeni tanım) | Gömme v4 | + göz bölgesi kaydırma |
  |---|---|---|
  | Göz açıklığı IoU | 0,693 | **0,726** |
  | Merkez farkı, eksen / dik (mm) | +2,47 / −0,02 | +1,88 / −0,19 |
  | Yüz noktası (mm) | 1,96 | **1,68** |
  | Burun genişliği (mm) | 1,77 | **0,95** |
  | Kanat konumu (mm) | 1,72 | **1,25** |
  | Profil burun konturu (mm) | 1,32 | **1,24** |
  | Sırt sapması (mm) | 1,18 | 1,19 |
  | ±90° IoU | 0,915 | 0,915 |
  | Göreli ΔE (genel / göz çevresi / burun) | 5,59 / 6,63 / 5,92 | **5,38 / 5,63 / 5,69** |
  | Keskinlik | 0,88 | 0,89 |
  | FLAME'den en büyük sapma (mm) | 0,20 | 0,84 |

  - Belirgin kötüleşen ölçü yok, kusur 0. Akış süresi aynı (58 sn).
  - Denenip alınmayanlar: görünüm kayması öncülü 0,2 (geometriye daha çok kayma): IoU 0,731, burun genişliği 0,76 mm, ama 1 sivri çıkıntı (diğer bölge) ve sırt 1,24 mm. Kapak maskesiyle aynı ağırlık: sayılar aynı, profil 1,31 mm, FLAME'den sapma 1,29 mm.
  - Gözle kontrol (Eren, 9 Aralık): gözler düzelmiş. Kaşlar kaymaya eşlik ettiği için hafifçe kayık.

**10 Aralık: burun deliği ölçüsü (1.6).**
- **Neden:** Faz 0 puan kartında A4 0,5'ti ("burun delikleri yanlış"). Eren 9 Aralık'ta alttan burun deliklerini yine sorunlu gördü.
- **Ölçü:** modelin burun deliği cebi (dokudaki ortam örtmesi ölçütü, ağırlık > 0,5) çizimde 3 mm genişletilir. Bu bölgede fotoğraf ve model çizimi kendi Otsu eşiğiyle delik ve deri diye ayrılır; ortak eşik kullanılmaz, çünkü alttan fotoğrafın burun tabanı gölgede (deri L* 28–34), modelinki aydınlık (50–52).
- **Doğrulama (görüntüye bakmadan):** iki görüntüde de kolumellanın iki yanında birer leke çıkıyor. Alanlar 36–82 mm²; ön görünümün üç karesinde tutarlı. İlk denemedeki "deriden 20 L* koyu" eşiği alt bakışta ışık farkı yüzünden iki görüntüde farklı anlama geliyordu. Burun tabanının tamamında Otsu ise burun altı gölgesini de alıyordu (550–760 mm²).
- **Taban (main, `37dd581`):**

  | Burun deliği | Önden (3 kare) | Alttan | Ortalama |
  |---|---|---|---|
  | IoU | 0,618 | 0,444 | 0,531 |
  | Alan oranı (model / foto) | 1,57 | 1,31 | 1,44 |
  | Merkez farkı (mm) | 1,42 | 2,35 | 1,88 |
  | Karşıtlık farkı (deri − delik, L*, model − foto) | +1,1 | +7,3 | +4,2 |

  - Modelin delikleri %30–57 büyük ve 1,4–2,4 mm kayık. Fotoğrafta delik içi L* 3–14, modelde 18–20.
  - En koyu eşikte (deriden 30 L*) model deliklerinin her biri iki parçaya bölünüyor, fotoğrafta tek parça.
- **Mekanizma (10 Aralık, 1.4 sonrası modelde):** geometrik cep çizimde tamamen koyu (cep piksellerinin %90–96'sı), ama modelin koyu delik alanının yalnız %32–40'ı cepte. Kalanı cebin çevresindeki kanat ve kolumella derisine boyanmış fotoğraf deliği. Fotoğraftaki deliklerin %15–27'si (önden) ve %55'i (alttan) modelin cebine düşüyor. Gözdeki gibi: boyanan delik ile geometrik cep ~1,4–2,4 mm kayık; koyu alan büyüyor ve bölünüyor.
- **Denenip alınmayan:** cebin 3 mm çevresinde deriden 15 L*'den koyu doku örneklerini deri rengine yumuşatmak. Alttan IoU 0,45 → 0,60, alan oranı 1,26 → 1,04, merkez farkı 2,25 → 1,32 mm; ama önden IoU 0,61 → 0,36, merkez farkı 1,41 → 2,39 mm (önden doku zaten ön fotoğrafın deliğini taşıyordu). Ortalama IoU 0,53 → 0,48. 2 mm / 20 L* hafif sürümü de benzer takas. Kalıcı çözüm cebi geometride fotoğraftaki deliğe hizalamak (fotometrik ince ayar, Faz 3).
- **Cep rengi (10 Aralık, alındı):** cep önceden yalnız ortam örtmesiyle koyulaşıyordu (gri; modelde delik içi L* 18–20, fotoğrafta 3–14). Artık rengi fotoğraftan: cebin 4 mm çevresinde görünümlerden gelen texel'lerin en koyu %5'inin medyanı (`NOSTRIL_HOLE_*`). Örtme 0,45 → 0,75 arasında taban renginden bu renge geçilir. Texel başına eski örtme rengiyle bunun koyusu alınır.

  | Burun deliği | Önden (3 kare) | Alttan | Ortalama |
  |---|---|---|---|
  | IoU | 0,612 → 0,636 | 0,453 → 0,421 | 0,532 → 0,529 |
  | Alan oranı (model / foto) | 1,59 → 1,41 | 1,26 → 1,05 | 1,42 → 1,23 |
  | Merkez farkı (mm) | 1,41 → 1,15 | 2,25 → 2,61 | 1,83 → 1,88 |
  | Karşıtlık farkı (L*, model − foto) | +0,7 → +6,4 | +7,3 → +14,1 | +4,0 → +10,3 |

  "Önce" 1.4 sonrası (300 şekil bileşeni); taban tablosu 1.4'ten öncedir.

  - Geometrik cep artık delik gibi okunuyor; alan oranı 1'e yaklaştı. Kayma (boyanan delik ile cep arası) geometride; yine Faz 3.
  - Karşıtlık farkı büyüdü. Model burun tabanı aydınlık (deri L* 50–52, fotoğrafta alttan 28–34), bu yüzden koyu delik modelde daha karşıt. Ölçü ışığa bağlı, yalnız tanı.
- **Delik açıklığı fotoğraflardan (10 Aralık, alındı).** Eren cep renginden sonra alttan baktı: delikler koyu, ama yanlarında kahverengi bir hilal kalmış.
  - **Tanı (Set A giriş görünümleri, yalnız sayı):** fotoğraftaki delik bütün görünümlerde modelin görünen cebinden 1–3 mm aşağıda ve 2–4 kat büyük; birçok görünümde cep deliğin içinde kalıyor. Cep yanlış yerde değil, fazla derinden başlıyor. FLAME'in sığ çukurunun girişi gerçekte deliğin parçası; model orayı cilt saydığı için fotoğrafın koyuluğu girişe boyanıyordu. Cep sınırı (örtme eşiği) taranınca 10 görünümün 20 ölçümünün hepsinde en iyi eşik 0,23–0,30 çıktı (eski 0,55).
  - **Yöntem (`texture/nostril.py`):** eşik her işte o kişinin giriş görünümlerinden, yan başına seçilir; Set B bu adıma girmez, sabit bir sayı ayarlanmadı. Görünüm başına fotoğraftaki delik, varsayılan cebin görünen kısmının 3 mm çevresinde Otsu ile ayrılır. Model deliği, cebin derin kısmından örtmesi eşiğin üstünde kalarak ulaşılan yüzeydir (en geniş yol) ve derin cepten en çok 6 mm taşar. Bağlantı ve erişim şartı olmadan kanat oluğu (örtme ~0,26, derin cepten 6,6–11,6 mm) da yarı koyu boyanıyordu. Bütün görünümlerde toplanan IoU en yüksek olan eşik seçilir. Delik rengi fotoğraftaki lekelerin medyanı (L* ~8). Kanıt yetersizse (yan başına 3 görünüm) eski kural kalır.
  - Set A'da seçilen eşik iki yanda 0,25. Toplanan IoU sağda 0,19 → 0,60, solda 0,15 → 0,48. Fotoğraftaki deliğin model deliği dışında kalan payı %79–82 → %21–33, model/foto alanı 0,35 → 1,10.
  - **Set B:**

    | Burun deliği | Önden (3 kare) | Alttan | Ortalama |
    |---|---|---|---|
    | IoU | 0,636 → 0,619 | 0,421 → 0,516 | 0,529 → 0,567 |
    | Alan oranı (model / foto) | 1,41 → 1,60 | 1,05 → 1,35 | 1,23 → 1,48 |
    | Merkez farkı (mm) | 1,15 → 1,23 | 2,61 → 2,19 | 1,88 → 1,71 |

  - Set A'da hiç olmayan alt bakışta iyileşiyor (IoU +0,10, kayma −0,4 mm): yöntem girdiye ezber değil, genelleşiyor. Önden delik büyük kalıyor: FLAME çukurunun şekli gerçek delikten farklı, tek eşik bütün açıları dengeliyor (Set A'da ön fotoğrafta model/foto 1,7–2,0, yandan bakan görünümlerde 0,9–1,2). Şekli ve kalan ~1,7 mm kaymayı düzeltmek geometri işi (Faz 3).
  - Gözle kontrol (Eren, 10 Aralık): baya düzelmiş; yalnız delikler biraz büyük görünüyor. Ölçüyle uyumlu: Set B'de alan oranı önden 1,60, alttan 1,35.
  - Öteki ölçüler aynı (ΔE 5,51, göreli 5,37). Keskinlik medyanı 0,894 → 0,901, ama bu medyanın görünüm değiştirmesinden: görünüm başına değerler 0,006–0,017 düştü (delik çevresindeki fotoğraf ayrıntısının yerini düz renk aldı); sol 90° 0,894 → 0,901. Süre değişmedi (eşik seçimi < 0,1 sn).

**10 Aralık: şekil (1.4). 300 şekil bileşeni alındı; kameraları nötr mesh'e göre yeniden çözmek alınmadı.**
- **Şekil:** oturtma FLAME'in 300 şekil bileşeninin hepsini kullanıyor. Öncül bileşen başına toplamla yazıldı (β ~ N(0, 1)); 100 bileşende eskisiyle birebir aynı sonucu verir (denetlendi). Oturtma hatası 6,92 → 6,32 px, süre ~0,2 sn uzar.
- **Nötr mesh'e göre kamera:** çıktı nötr mesh (ψ = 0, çene kapalı), kameralar ise ifadeli mesh'le birlikte bulunuyor. Set A'da |ψ| ≤ 0,006, çene ≤ 0,016 rad; fark ihmal edilebilir.
  - Adam ile yeniden çözmek (150 tur) ve görünüm başına Levenberg–Marquardt PnP iyileştirmesi (yalnız ağırlıklı hata düşerse) denendi.
  - İkisi de Set B'de burun ve yüz noktası ölçülerini iyileştirdi (LM: burun genişliği 1,11 → 0,67 mm, sırt 1,16 → 0,65 mm, yüz noktası 1,63 → 1,58 mm, burun deliği IoU 0,53 → 0,58). Ama görünümler arası doku tutarlılığını bozdu: keskinlik 0,894 → 0,824, göreli ΔE göz çevresi 5,64 → 6,21, burun 5,48 → 6,10.
  - Burun ölçülerindeki büyük oynama burunun değiştiğini göstermiyor: şekil aynı. Kameralar değişince göz bölgesi kaydırması da değişiyor (sağ göz 2,0 → 2,5 mm); Set B kamerası da PnP'de göz noktalarına yaslandığı için buna tepki veriyor. Burun genişliği bu yüzden kameraya çok duyarlı (Sırada, Ölçüm).
- **Sonuç (Set B):**

  | Ölçü | 100 bileşen | 300 bileşen | 300 + nötr kamera (LM) |
  |---|---|---|---|
  | Yüz noktası (mm) | 1,68 | **1,63** | 1,58 |
  | Profil burun konturu (mm) | 1,24 | **1,23** | 1,27 |
  | ±90° IoU | 0,915 | **0,917** | 0,917 |
  | Burun genişliği (mm) | 0,95 | 1,11 | 0,67 |
  | Kanat konumu (mm) | 1,25 | **1,12** | 1,01 |
  | Sırt sapması (mm) | 1,19 | **1,16** | 0,65 |
  | Göz açıklığı IoU | 0,726 | 0,727 | 0,733 |
  | Burun deliği IoU | 0,531 | 0,532 | 0,577 |
  | Göreli ΔE | 5,38 | 5,38 | 5,44 |
  | Keskinlik | 0,891 | **0,894** | 0,824 |
  | Kusur | 0 | 0 | 0 |

**10 Aralık: süre ve GPU.** Eren sordu: akış ~55 sn, GPU kullanılıyor mu? Sonra: "GPU'ya taşınmalı, 50 sn çok fazla."
- **Önce (Set A, 3090):** doku 47,6 sn, dosya okuma 4,9 sn (HEIC ve video kareleri), oturtma ~2 sn, dışa aktarma 1,7 sn; toplam 55,9 sn. Doku içinde çok bantlı harmanlama 16–18 sn (OpenCV piramitleri, 4096², 12 görünüm), görünüm ağırlıkları 12 × ~1,25 sn ≈ 15 sn, kafa arkası dolgusu 5,7 sn. GPU yalnız YOLO'da ve FLAME katmanındaydı; doku baştan sona CPU kütüphaneleriyle.
- **Yapılan** (`BURUN_TEXTURE_GPU`, varsayılan açık; CUDA yoksa ya da GPU adımı hata verirse aynı adım CPU'da):
  - Çok bantlı harmanlama torch/CUDA'da (`multiband_gpu.py`). Piramit ve push-pull OpenCV'yle aynı yöntem; konvolüsyon cuDNN'siz, belirlenimci. Harmanlama 15,7 → 1,0 sn.
  - Görünüm ağırlığı GPU'da (`projection_gpu.py`): izdüşüm, bakış açısı, kenar sönümü ve maskeler torch'ta; ışın izleme yine Open3D Embree'de, yalnız aday texel'lere (12 görünümde 0,3 sn). Görünüm başına 1,2 → 0,19 sn. Ağırlık ve piksel konumu CPU yoluyla bit düzeyinde aynı.
  - v1 ağırlıklı ortalama yalnız gerektiğinde hesaplanıyor (çok bantlı kapalıysa, eşitleme açıksa ya da hata olursa): 2,6 sn. Dikiş ölçüsü yalnız DEBUG günlükte: 2 sn.
  - Görünüm baskınlığında üs yalnız sıfır olmayan ağırlıklarda alınıyor (sonuç aynı): 1,8 → ~0,5 sn. Atlas dolgusu GPU'da: 1,05 → 0,27 sn.
  - Kafa arkası dolgusunda 3B kutu genişletmesi ayrılabilir (sonuç aynı): 5,8 → 5,3 sn.
  - `export.zip`'teki PNG sıkıştırma düzeyi 1: 1,6 → 0,5 sn. Pikseller aynı, dosya ~8 → ~10 MB.
- **Sonuç:** akış 55,9 → 22,5 sn (doku 47,6 → 14,8 sn, dışa aktarma 1,7 → 0,6 sn). Atlas tümüyle CPU yolundakine göre ortalama 0,001, en çok 6 (0–255) farklı; Set B ölçüleri değişmedi.
- **Kalan (Set A, 22,5 sn):**
  - Dosya okuma 4,9 sn. 4K HEVC videonun 1174 karesinin hepsi çözülüyor (CPU ~300 kare/sn). GPU çözücü pip'teki OpenCV'de yok; yeni bağımlılık ister.
  - Kafa arkası dolgusu 5,3 sn: KD ağacı aramaları. GPU'ya taşımak en yakın komşu aramasını yeniden yazmayı ister.
  - Oturtma 2,2 sn, texel kurulumu 1,8 sn, 12 görünüm ~3 sn, çok bantlı adım 1,5 sn, bölge dolgusu 0,7 sn, segmentasyon 0,8 sn.

**Faz 1 kapanışı (10 Aralık, `v1.1`):**
- ✔ Set B'de renk farkı (6,61 → 5,53), keskinlik (0,826 → 0,954), profil kontur hatası (2,99 → 1,23 mm) ve simetri (sırt sapması 1,46 → 1,16 mm) Faz 0'a göre iyileşti; aynı ölçüm tanımıyla, Faz 0 modeli yeniden ölçülerek. Resmi ölçüm `docs/sonuclar/2026-12-10_faz-0-22-g1498933_eren.json`.
- ✔ Ara hedef: profil burun konturu ≤ 3,0 mm (1,23).
- ✔ Ara hedef: renk farkı medyanı ≤ 5,72 (5,53). Hedef Eren'in kararıyla yeniden tanımlandı (10 Aralık, §2.2):
  - Eski hedef ≤ 4, kopya Set B'de (Set A'nın kendisi, aynı ışık) Faz 0'ın 4,62'sinden %13 iyileşmeydi. Gerçek Set B başka gün ve başka ışıkta çekildi; aynı Faz 0 modeli orada 6,61. Aynı oran: 6,61 × 4 / 4,62 = 5,72.
  - Kalan fark iki çekimin ışık farkı (göreli ölçü 5,38). Sayıyı Set B'ye göre zorlamak dokuyu değerlendirme ışığına uydurmak, yani ezberletmek olurdu. Dokudan ışığı ayırmak Faz 3'ün işi; son hedef (≤ 3) orada yeniden değerlendirilir.
- Puan kartı (`docs/sonuclar/2026-12-10_faz-0-21-g9091131_eren_puan.md`): A1 3,0, A2 2,5, A3 3,0, A4 3,0, A5 2,0; toplam 9,0 → 13,5 (A3 +2,0, A4 +2,5).
  - A2: iki puanlayıcı da dokunun sağ ve sol yanı arasında fark gördü. Ölçüyle: dokunun sol yarısında ince ayrıntı sağdakinin ~0,6'sı, çünkü `left45` fotoğrafı `right45`'ten yumuşak (0,4 mm ölçeğinde ayrıntı 0,86 / 1,26; ön fotoğraf iki yanda eşit, 0,93 / 0,91). Tonda sağ/sol farkı küçük (yanak ΔL* 1,5; ön fotoğrafın kendi farkı 4,8). Alının üstündeki koyu bölge saç çizgisi, fotoğraflarda da var. Yapılan: ayrıntı dengeleme (aşağıda). Eren yeniden baktı: "ten dokusu gayet iyileşmiş" (`docs/sonuclar/2026-12-10_faz-0-22-g1498933_eren_puan.md`); ikinci puanlayıcının yeniden puanı yazılı değil.
  - A5: iki puanlayıcı da 2 verdi. Yapay görünen bölgeler kulak, saç hacmi, boyun ve tepe; bunlar Faz 2'nin işleri (kulak geometrisi, saç mesh'i). Eren'in kararıyla (10 Aralık) A5 ≥ 3 şartı Faz 2 kapısına taşındı; Faz 1'de A5 Faz 0'ın gerisine düşmedi (2,0).
- Eren Faz 1'i kapattı (10 Aralık): main'e push ve `v1.1` etiketi.
- Faz 1'de ölçüme eklenenler: açı başına 3 kare (`frames`, `frame_values`), göz açıklığı örtüşmesi (`eye_opening_iou`), göz kapağı açıklığı, burun deliği ölçüsü (`nostril_iou`), göreli renk farkı. Hepsi yalnız tanı; tanımlar `docs/sonuclar/README.md`'de.

**10 Aralık: ayrıntı dengeleme (A2, `texture/detail.py`; alındı). Gözle kontrol (Eren): ten dokusu gayet iyileşmiş.**
- **Neden:** puan kartında iki kişi de dokunun sağ ve sol yanı arasında fark gördü. Fark tonda değil netlikte: dokunun sol yarısında ince ayrıntı sağdakinin ~0,6'sı, çünkü `left45` fotoğrafı `right45`'ten yumuşak çekilmiş. İyi çekim her zaman yakalanamaz (Eren); yöntem sıradan bir çekimde de çalışmalı.
- **Ölçü (UV uzayında, Set A):** ön fotoğrafla yüzeyi benzer açıdan gördükleri texel'lerde (baskınlık öncesi ağırlıklar > 0,2 ve oranları 0,7–1,43; ön kilit, kapsama ve UV ada kenarı dışında) parlaklığın Laplacian bant enerjisi karşılaştırıldı. Aynı ten aynı açıdan görüldüğü için fark netlik farkı. Ön = 1:

  | Seviye | 0 (~0,1 mm) | 1 (~0,2 mm) | 2 | 3 | 4 (~1,5 mm) |
  |---|---|---|---|---|---|
  | `left45` | 0,83 | 0,86 | 0,89 | 0,90 | 0,94 |
  | `right45` | 1,17 | 1,06 | 0,91 | 0,85 | 0,77 |

  İnce iki bantta fark netlik: `right45` en net, `left45` en yumuşak. Kaba bantlarda oranlar iki yanda da aynı yönde; oradaki fark ışık ve gölge.
- **Yöntem:** çok bantlı harmanlamada her fotoğrafın en ince iki bandı, en net fotoğrafın düzeyine çekilir: en çok 1,5 kat, hiçbir fotoğraf zayıflatılmaz, %5'ten küçük fark gürültü sayılır. Video kareleri ve ön fotoğrafla eşleşik texel'i yetmeyen görünümler (90° profiller) dengelenmez. Set B bu adıma girmez. Kapatmak için `BURUN_TEXTURE_DETAIL_EQUALIZE=false`.
- Set A'da kazanç: ön 1,18 / 1,06, `left45` 1,43 / 1,25, `right45` 1.
- **Sonuç:** dokunun sol/sağ ince ayrıntı oranı yanakta 0,61 → 0,75, burunda 0,79 → 0,86. Set B'de keskinlik sol 45° 0,832 → 0,932, sağ 45° 0,933 → 0,954 (sol–sağ açığı −0,10 → −0,02); önden 0,947 → 1,008; medyan 0,901 → 0,954. ΔE 5,51 → 5,53 (göreli 5,37 → 5,38). Öteki ölçüler aynı; süre +0,5 sn.

**11 Aralık, 3090: FLAME taramaya kaydedildi (2.7).** Akış `BURUN_SCAN_DIR` verilince Yol 1 oturtmasını Set A videosunun taramasına kaydeder (`pipeline/scan/register.py`). Varsayılan akış 2.10'a kadar Yol 1'dir.
- **Kurgu:** Önce şekil bileşenleri, sonra vertex ofsetleri. Veri terimi saçsız ve tarama kameralarının gördüğü yüzeyden alınır. Göz bölgesi göz başına bütün olarak taşınır, kulak bölgesi benzerlik dönüşümüyle. Yüz noktaları Yol 1'deki yerlerinde tutulur, derinlikleri taramadan gelir:
  - Gözler ve çene ucu ön fotoğrafın görüntüsünde tutulur (kamera ışını boyunca serbest).
  - Burun ve dudak Yol 1 yüzeyinin teğet düzleminde tutulur (normal boyunca serbest).
  - Ön kamera, ön fotoğrafın Yol 1'in son yüzeyiyle yapılan PnP'sinden alınır.
- **Bulgular:**
  - Yol 1'in ön kamerası kapak ve göz bölgesi adımlarından önce kestirildiği için son yüzeye göre bayat. Set A'da PnP kamerasından 4,7° farklı; gözler kendi kamerasında 1,90 mm, PnP kamerasında 0,82 mm sapıyor.
  - Eğik bakılan noktada ön kameranın ışını yüzeye teğet. Bu yüzden "ışın boyunca serbest" kısıtı dudak köşelerini, burun kanatlarını ve dudak içini yüzeyde 1–2 mm kaydırıyor (Set A'da 15 noktada ışın ile normal arası 60°'den büyük).
  - Yalnız teğet düzlem kısıtında (ağırlık 5) ise şekil bileşenlerinin yan etkisi gözleri 0,6–0,7 mm dışa taşıyor, çene ucu normal boyunca 4,3 mm içeri gidiyor (Set A'nın 45°'lerinde çene ucu hatası 0,6–1,9 → 1,5–3,2 mm).
  - Tarama, Yol 1 normali boyunca: glabella +4,2 mm, burun ucu +1,7 mm, çene ucu −4,5 mm, alt dudak −4,3…−6,6 mm.
  - Set A'nın profil fotoğrafları profil ölçümüne uygun değil: kontur hizası 9° dönme ve 1,10 ölçek istiyor, burun bandı bütün modellerde 3–5 mm çıkıyor.
- **Set B** (`make eval KISI=eren`, açı başına 3 kare; üç kurgu, son sütun kalan):

  | Ölçü | Yol 1 (`v1.1`) | Teğet düzlem, ağırlık 5 | Bütün noktalar ön görüntüde | Gözler ve çene ön görüntüde, burun ve dudak teğet |
  |---|---|---|---|---|
  | Profil burun konturu (mm) | 1,229 | 0,813 | 1,062 | **0,635** |
  | Bantta en büyük (mm) | 2,763 | 1,865 | 2,029 | 1,771 |
  | İşaretli, sağ / sol (+ = model önde) | +0,25 / +0,84 | +0,84 / +0,72 | +1,49 / +1,15 | +0,58 / +0,06 |
  | ±90° IoU | 0,917 | 0,906 | 0,906 | 0,916 |
  | Burun genişliği / kanat konumu (mm) | 1,11 / 1,12 | 0,93 / 1,44 | 1,23 / 0,83 | 1,00 / 1,27 |
  | ΔE2000 (göreli) | 5,533 (5,380) | 5,784 (5,593) | 5,629 (5,367) | 5,654 (5,421) |
  | Keskinlik | 0,954 | 0,963 | 0,962 | 0,966 |
  | Yüz noktası (mm) | 1,632 | 1,775 | 1,712 | 1,670 |
  | Ön / sağ 45° / sol 45° / alt / üst | 1,22 / 2,23 / 2,02 / 1,33 / 1,36 | 1,63 / 2,50 / 1,97 / 1,34 / 1,43 | 1,24 / 2,68 / 2,00 / 1,23 / 1,41 | 1,37 / 2,45 / 1,88 / 1,26 / 1,39 |
  | Kapak açıklığı farkı (mm) | 0,434 | 0,557 | 0,524 | 0,552 |
  | Göz açıklığı IoU (göz ekseninde kayma, mm) | 0,727 (1,89) | 0,695 (2,43) | 0,730 (2,04) | 0,731 (2,04) |
  | Burun deliği IoU | 0,568 | 0,554 | 0,677 | 0,635 |
  | Sırt yanal sapma (mm) | 1,157 | 1,371 | 1,157 | 1,330 |
  | Kusur | 0 | 0 | 0 | 0 |

  - Kalan kurguda göreli ΔE bölge bölge (Yol 1 → kayıt): alın 3,6 → 3,4, yanak 4,0 → 4,2, burun 5,6 → 6,1, dudak 5,4 → 5,9, göz çevresi 5,6 → 5,5, kulak 7,5 → 5,4, boyun 4,9 → 5,4.
  - Burun ve dudakta renk farkının artması bekleniyor: yan fotoğrafların kameraları Yol 1 yüzeyine göre kurulu, yüzey değişince doku kayıyor (2.9).
  - Süre: akış 51 sn (Yol 1 23 sn); kayıt 28 sn, CPU.
  - Set A'da üç ters üçgen sayacı: kulak kıvrımında 8, ağız köşesinde 4 küçük üçgen (0,2 mm²). Pürüzsüz oldukları için ölçümün kusur sayacı saymıyor.
- **Faz 2 kapısına göre:**
  - ✔ Profil ≤ 1 mm.
  - ✖ Yüz noktası 1,670 > 1,632 mm. Fark önde burun ve dudakta (1,22 → 1,37) ve sağ 45°'de.
  - ✖ Renk 5,654 > 5,533.
  - A3, A4, A5 gözle kontrolde.

**12 Aralık, 3090: ağız tanısı (2.7'nin gözle kontrolü).** Eren: "genel olarak iyi; ağız yanlardan biraz farklı duruyor, kendi ağzım gibi değil."
- Videoda farklı ağız duruşu yok: kare başına MediaPipe blendshape'leri nötr (jawOpen ≤ 0,016, mouthPress ≤ 0,15); aynı pitch'te ağız–çene oranı fotoğraflarla aynı (0,54–0,56). Videonun iki yayı (göz hizası, pitch ≈ −3°; üst yay, ≈ +10°) karıştırılınca sahte bir fark çıkıyordu.
- Tarama dudak ve çene konturunu fotoğraflara yaklaştırıyor (Set B profil silüeti, iki yanın ortalaması; + = model önde): alt dudak bandı +1,62 → +0,77 mm, labiomental +1,90 → +0,17 mm, burunsuz kontur hizası artığı 4,30 → 2,41 px. 45°'lerde de: sağ 45°'de dudak altı kıvrımı fotoğrafta 1,9–2,3 mm, Yol 1'de yok (−1,5), kayıtta +0,9 mm.
- Ama kayıt alt dudak noktalarını Yol 1 normali boyunca geri alırken (−4,6 mm) yukarı da kaydırıyor (+2,0 mm; 84/314 +1,2–1,3 mm yukarı, ~1 mm içe): teğet düzlem kısıtı dudakta ön kameradan eğik. Set B'de önden alt dudak (17) dikeyde −0,49 → −1,10 mm (− = model yukarıda), üstten −0,76 → −2,77 mm, sağ 45°'de yatayda −1,32 → −3,02 mm. Ağız köşeleri yalnız 0,4–0,6 mm oynuyor; köşe çevresinde normaller 15–20° (en çok ~100°) dönüyor; 4 ters üçgen. Dudakta taramaya artık 0,0–0,3 mm.
- Doku kayması da var: fotoğraf ve video kameraları kayıtlı yüzeye göre PnP ile yeniden kurulunca (deneme; ön 4,6°, sol 45° 12,5°, sağ 45° 1,2°, video kareleri 0,4–1,9° döndü) göreli ΔE 5,421 → 4,902, dudak 5,90 → 5,42, burun 6,12 → 5,51, keskinlik 0,966 → 0,983; geometri ölçüleri aynı. Alın 3,44 → 4,06'ya kötüleşti.
- Dudak kısıtı denemesi (ışın ile normal arası < 45° olan 8 dudak noktası ön görüntüde: 0, 17, 37, 267, 40, 270, 84, 314; köşeler ve iç dudak teğette): yüz noktası 1,670 → 1,640 mm; önden dudak 1,482 → 1,336 mm (Yol 1 1,295), sağ 45° 2,674 → 2,587, sol 45° 2,121 → 2,023, alt 1,662 → 1,584, üst 1,400 → 1,375; profil 0,647 mm; 1 sivri ("diğer"). Kameralar da yeniden kurulunca (dudaklar PnP dışında) göreli ΔE 4,913.
- Karar (Eren): geometri 2.7b'de, 2.8'den sonra ve 2.9'dan önce; doku kayması 2.9'un kamera yeniden kurulumunda.

**12 Aralık, 3090: saç mesh'i (2.8).** Tarama kullanılınca (`BURUN_SCAN_DIR`) GLB'ye `hair` düğümü eklenir (`pipeline/scan/hair.py`). Ölçüm ve düzenleme yalnız `head` düğümünü okur.
- **Gözlenen saç:** Poisson yüzeyinin (1,03 M vertex) her vertex'ine 3 mm içindeki 8 tarama noktasının saç oyu taşınır. Üç köşesi saç olan üçgenler (%24) alınır; kaş bölgesi (göz elipsinin 1,6 katı) ve toplam alanın %2'sinden küçük parçalar atılır (166 parçadan 1'i kalıyor; kaş bölgesinde saç yüzü 0). 20 bin üçgene sadeleştirilir (Poisson yüzeyinden sapma p99 0,14 mm): 10,5 bin vertex, 461 cm².
- **Kafa derisi saçın altında (Eren'in kararı):** Yol 1'de saçın %28'i FLAME'in içinde kalıyordu (p5 −10,9 mm). Girdiği yer neredeyse yalnız kafanın arkası: yön ±135–180°, yükseklik 0–60°; oradaki saç vertex'lerinin %79–100'ü 3 mm'den derinde. Noktalar başka yerler kadar karede görülüyor (5–6). Yani kafa önden arkaya FLAME öncülünden kısa. Kayda tek yönlü terim eklendi: saç vertex'i en yakın FLAME noktasının en az 1 mm dışında; ağırlık şekil aşamasında 20, ofset aşamasında 3. Set A'da ihlal eden saç vertex'i 2882 (en çok 16,0 mm) → 882 (4,6 mm).
  - Yalnız ofset aşamasında (ağırlık 100) kusur sayacı 117 sivri buldu: kısıt saç yüzeyinin çukurlarını ve veri ile kulak bölgesiyle çatışmayı ofsete basıyor. Denenenler (23–105 sivri): Laplace ×30, kısıt yüzeyini düzleştirme, saç altında düzgün RBF alanı, kayıttan sonra ayrı içeri çekme. Şekil aşamasında 100: 2 sivri, 50: 1, 30 ve 20: 0.
  - Şekil aşamasında kulak Yol 1'e bağlanınca göz çevresi taramadan uzaklaştı (0,39 → 0,65–0,94 mm). Bu yüzden bağlanmadı; kulak ofset aşamasında taramaya daha iyi oturdu (0,71 → 0,64 mm). Yüzü saç terimsiz şekle kilitlemek Set B'de profil 0,930 mm, IoU 0,862 ve 1 kusur verdi; bu da bırakıldı.
- **Kalan giriş:** saç dışarı itilir: 1030 vertex (%9,8), p90 2,7 mm, en çok 13,1 mm (sağ kulak arkası, 12 vertex > 6 mm). Kulak arkasının içbükey kıvrımında itme sallanıyor; orada içeride kalan vertex'e değen üçgenler atılır (1 vertex). Son denetim: içeride vertex yok, FLAME'e en yakın 0,42 mm.
- **Görülmeyen kafa derisi:** FLAME'den ofset kabuk (110 FLAME vertex'i, Loop ×2: 2,3 bin vertex). Kalınlık ve renk gözlenen saçın sınırından harmonik taşınır (gözlenen kalınlık p10/p50/p90 1,0 / 5,2 / 12,4 mm). Ense çizgisi kulak arkasında gözlenen en alt saç, baş merkezi hizasında; kabuk orada 1,5 mm'ye incelir. Altında tarama saç maskesi dışı yüzey görüyor (L* 39–45; yüz derisi 60, saç 26): kısa saç mı deri mi, gözle bakılacak. Şimdilik saçsız; orada FLAME'in dokusu görünür.
- **Renk:** taramanın nokta renkleri (video tonu), doku aşamasının video ton eğrisiyle fotoğraf tonuna getirilir. GLB'de `COLOR_0` (doğrusal); `hair` malzemesi çift yüzlü. `export.zip`'te `hair.ply` (sRGB).
- **Ön yüz:** kafa `head` adıyla bulunur (görüntüleyici, düzenlenmiş GLB, pafta); saç (12,8 bin vertex, kafadan büyük) deforme edilmeden çizilir. 4.1 öne alındı: yoksa görüntüleyici saçı kafa sanıyordu.
- **Set B** (`make eval KISI=eren`, açı başına 3 kare):

  | Ölçü | Yol 1 (`v1.1`) | 2.7 | 2.8 |
  |---|---|---|---|
  | Profil burun konturu (mm) | 1,229 | 0,635 | 0,659 |
  | Bantta en büyük (mm) | 2,763 | 1,771 | 1,828 |
  | ±90° IoU (sağ / sol) | 0,917 (0,942 / 0,893) | 0,916 (0,938 / 0,895) | **0,949** (0,955 / 0,942) |
  | Burun genişliği / kanat konumu (mm) | 1,11 / 1,12 | 1,00 / 1,27 | 1,01 / 1,30 |
  | ΔE2000 (göreli) | 5,533 (5,380) | 5,654 (5,421) | 5,681 (5,493) |
  | Keskinlik | 0,954 | 0,966 | 0,959 |
  | Yüz noktası (mm) | 1,632 | 1,670 | 1,687 |
  | Ön / sağ 45° / sol 45° / alt / üst | 1,22 / 2,23 / 2,02 / 1,33 / 1,36 | 1,37 / 2,45 / 1,88 / 1,25 / 1,39 | 1,41 / 2,46 / 1,90 / 1,26 / 1,40 |
  | Kapak açıklığı farkı (mm) | 0,434 | 0,552 | 0,763 |
  | Burun deliği IoU | 0,568 | 0,635 | 0,604 |
  | Kusur | 0 | 0 | 0 |

  - IoU fotoğrafın saç piksellerini saymıyor. Kazanç, kafa arkasının artık fotoğraftaki baş ve saç silüetinin dışına taşmamasından geliyor.
  - Yüzdeki küçük kayıpların nedeni: şekil aşamasındaki değişim büyüdü (|Δβ| 15,5 → 24,7). Verisi zayıf yerler (kapak, burun deliği içi) bu değişimle oynuyor.
  - Göreli ΔE bölge bölge (2.7 → 2.8): alın 3,44 → 3,35, yanak 4,15 → 4,21, burun 6,12 → 6,09, dudak 5,90 → 5,94, göz çevresi 5,47 → 5,49, kulak 5,37 → 5,63, boyun 5,42 → 5,29. Kulak geometrisi Yol 1'den uzaklaştı (p99 14 mm); kameralar Yol 1'e göre kurulu (2.9).
  - Süre: akış 51 → 59–63 sn (saç yüzeyi ~5 sn, saç mesh'i 0,1 sn).
- **Faz 2 kapısına göre:** ✔ profil (0,659 mm); ±90° IoU artık hedefte (≥ 0,93). ✖ yüz noktası (1,687 > 1,632 mm) ve renk (5,681 > 5,533); bunlar 2.7b ve 2.9'un işi. A3/A4/A5 gözle kontrolde.

**12 Aralık, 3090: saçın gözle kontrolü (2.8).** Eren: "genel olarak iyi"; ortada arkadan öne sivrileşme, yer yer deri görünüyor gibi, arka net değil. Üçünün kaynağı da videonun kapsamı; işleme ikisini büyütüyor. Tanı Set A'nın modeli ve taramasıyla, yalnız sayı.
- **Çekim:** 93 karenin hepsi ön yayda: kulaklar arası merkeze göre yön −86° … +84°, yükseklik −17° … +9° (protokolün "~20° yukarıdan" yayı ~+10°'de kaldı). Arkadan ve üstten kare yok.
- **Sivrileşme:** ön üstte, tepeden saç çizgisine orta çizgi boyunca bir sırt. Saç kalınlığı ortada 15 mm, 5 mm yanında ~12 mm, 10 mm yanında ~10 mm; yüzey ortada ~31° kırılıyor (FLAME'de 10°).
  - Tepe yalnız yandan sıyırarak görülüyor: orta çizgide nokta yoğunluğu yanların ½–¼'ü, noktaların Poisson yüzeyine saçılması tepede 1,0–1,2 mm (yanlarda 0,3–0,4). Poisson sol ve sağ yarıyı buluşana kadar uzatıyor. Sırt taramanın yüzeyinde de var (1,2–2,3 mm yükseklik, 23–32° kırık).
  - Tepenin arkasından enseye orta çizgide ~5 cm genişliğinde şerit hiç taranmamış (merkezi ±15°'nin %80–100'ü boş). Kabuk orayı dolduruyor, ama tepenin arkasında yanındaki gözlenen saçtan 2–4 mm alçakta: kenarları kalkık bir oluk.
  - Tepe yüzeyi buruşuk: vertex normalinin 4 mm çevresinden sapması tepede 22°, ön üstte 28°, yanlarda 3–6°; kenarların %10–21'i 60°'den fazla katlanıyor. Poisson'da tepede 12°, ön üstte 17°'ydi: sadeleştirme iki katına yakın büyütüyor. İtme tepede yok (4912 vertex'ten 16'sı).
- **"Deri gözüküyor":** delik değil, renk.
  - Tepede saç kafa derisinin %95'ini örtüyor (220 / 231 cm²); açık kalan küçük yerlerde koyu doku görünüyor.
  - Taramada tepe saçı noktalarının %62'si neredeyse siyah (L* < 10), %12'si neredeyse beyaz ve renksiz (L* 86, a* ≈ 0, b* ≈ 3; alın derisi a* 18, b* 26). Modelde tepede 38 cm² (%12), ön üstte 29 cm² (%21; bir kısmı saç çizgisinde alın derisiyle karışık) açık leke; en büyüğü 13 cm², ön üstün ortasında. Göz hizasından çekilen videoda tepe hep silüet kenarında: büyük olasılıkla açık arka plan ya da saçtaki ışık yansıması renge karışıyor.
  - Kabuğun dışarıda bıraktığı kulak bandında (flame_ear_region > 0) kepçe dışında açık kalan 131 cm²'nin 123'ünü tarama da saçsız görüyor: kulak maskesi deri görünmesinin nedeni değil.
- **Arka net değil:** arka hiç çekilmedi. Arkadaki saç yan karelerden sıyırarak görülüyor (en dik bakış p50 42°, yanlarda 13–19°). Orta şeritte kabuk: 1–2 mm ince, rengi kenardan harmonik taşınmış, desensiz. Arkada (yön ±120–180°, yükseklik −10° … 50°) kafa derisinin 104 cm²'sinin 48'ini saç örtmüyor (koyu doku görünüyor); taramanın orada saçsız saydığı noktalar da açık renkli (L* 73). Mesh orada kaba: kenar 3,1 mm, kabukta 3,6 mm (gözlenen saçta 2,1).
- **Öneri (Eren'in kararı, 12 Aralık: A; B, A'dan sonra konuşulacak):**
  - A, yeniden çekimsiz: saç yüzeyi FLAME kafa derisi + düzgün kalınlık alanı. Kalınlık taramadan gelir; güvenin düşük olduğu yerde (tepe, arka) az söz hakkı alır; görülmeyen yer kenardan dolar. Sırt, oluk, buruşukluk, gözlenen–kabuk dikişi ve delikler gider; iyi görülen yanlarda taramanın şekli kalır. Kayıp: saç kafadan ayrılıp sarkamaz. Renkte renksiz açık noktalar atılır, yerleri komşulardan dolar. Ölçü: orta çizgi sırtı, tepe ve yanlarda buruşukluk, açık leke alanı, yanlarda taramadan sapma. Arka yine tahmin kalır.
  - B, yeniden çekim: videoya kafanın arkasını dolaşan tam tur ve ~45° yukarıdan tepeye bakan bir yay; koyu arka plan. Tepe ve arka için gerçek veri yalnız bununla gelir. Bedeli yeni yoğun yüzey (~41 dk ya da daha uzun) ve kaydın yeniden çalışması.
  - Saç ölçümde yok, Set B sayıları değişmez. Saçlı ±90° IoU tanı satırı bunu Set B'de ölçebilir: profilde silüetin üst kenarı bu orta çizgidir.

**12 Aralık, 3090: saç katmanı (A).** Saç artık gözlenen Poisson yüzeyinin kendisi değil; kayıtlı FLAME'in kafa derisinin üstünde, taramadan güvenle ağırlıklı düzgün bir kalınlık katmanı (`pipeline/scan/hair.py`). Kayıt değişmedi.
- **Güven (gözlenen saç vertex'i):** cos²(en dik bakış) · σ0² / (σ0² + σ²) (σ: yerel nokta gürültüsü, σ0 = 0,5 mm) · Poisson'un budanmış kenarına uzaklık (8 mm'de tam). Saç etiketinin sınırı (saç çizgisi, renk deliği) kenar sayılmaz. Set A medyanı: yanlarda 0,57, önde 0,21, arkada 0,18, tepede 0,06.
- **Kalınlık:** FLAME kafa derisi Loop ×2. Normali gözlenen saça çarpan vertex'te kalınlık, normal çevresindeki 3 mm'lik silindirde saç noktalarının yükseklik medyanı. Poisson'un ilk çarpması buruşuk yerde iç kıvrımda kalıyordu: medyana göre tepede p90 2,5 mm, yanlarda 8,9 mm alçak.
  - Kalınlık zarı: veri (güvenle) + komşu farkı (3,75). Güvenli yerde ~6 mm, tepede ~25 mm ölçekte düzleşir.
  - Görülmeyen kafa derisi kenardan dolar. Verisiz sınır ensede 1,5 mm'ye, başka yerde 1 mm'ye çekilir; katman kenarında 5 mm içinde kafa derisine iner.
- **Bölgeler:** deri kanıtı yalnız deri renginde (a*, b*) saçsız noktalar; arka ve tepedeki renksiz açık noktalar artık dolguyu engellemiyor. Kulakta yalnız kepçe dışarıda (şablonda kulak kutusu ve en uzun kenarı < 6 mm, 830 vertex); kutunun geri kalanı kulak arkası ve üstündeki kafa yanı.
- **Renk:** saç noktalarından, aynı silindirde medyan yüksekliğe 2 mm yakın olanlar. L*'ı saç medyanını max(20, 2,5 MAD) aşan noktalar atılır (Set A: eşik 65,8; tepedeki saç noktalarının %14,6'sı). Verisiz yer harmonik dolar.
- **Set A, eski → yeni:**
  - Orta çizgi sırtı (ortanın 5–10 mm yanına göre) +3,2 … +6,0 → −0,3 mm; tepenin arkasındaki oluk yok (±0,2 mm).
  - Buruşukluk (vertex normalinin 4 mm çevresinden sapması, p50/p90): tepede 10/44° → 0,1/0,6°, önde 20/68° → 0,2/3,7°, yanda 4,9/19° → 0,3/7,4°.
  - Açık leke (video tonu L* > 50): tepede 20,6 → 0 cm², önde 7,7 → 0. Tepede L* p90 62,9 → 25,4.
  - Örtülmeyen kafa derisi: tepede 10,9 → 0 cm², arkada 48 → 1,4 cm². FLAME'e en yakın 0,99 mm, kenar 1,0 mm.
  - Bedeli: yüzey taramanın gürültüsünden geçmiyor. Saç noktalarına uzaklık p50 tepede 0,32 → 2,05 mm, önde 0,22 → 0,77, yanda 0,13 → 0,72; tepede katman noktaların ~1 mm altında (düzleşme), arkada ~1 mm üstünde (kafa derisine en az 1 mm).
  - 12,8 → 5,7 bin vertex. Süre: gözlenen saç 5,6 sn, katman 0,6 sn.
- **Set B** (`20261212-193231`): kafa ölçüleri 2.8 ile birebir aynı (saç ölçüme girmez, kayıt değişmedi): profil 0,659 mm, IoU 0,949, yüz noktası 1,687 mm, göreli ΔE 5,493, 0 kusur. Akış 55 sn; GLB 2,4 → 2,0 MB.

**15 Aralık, 3090: ağız (2.7b).** Tanı ve geliştirme Set A'da: kayıt girdileri önbellekte, varyantlar repo koduna dokunmadan. Karar ölçümü Set B'de.
- **Asıl neden: kayıt dudak noktalarını Yol 1'in yerinde tutuyor, Yol 1'in dudak hatası kayda geçiyor.**
  - Set A ön fotoğrafında Yol 1'in alt dudak noktaları yukarıda: 84 ve 314 2,6–2,75 mm, 17 1,0 mm. Üst dudağın tepeleri (37, 267) 1,4 mm aşağıda.
  - Yani modelin dudakları gerçeğinden ince: alt dudak yanlarda ~2,7 mm, üst dudak tepelerde ~1,4 mm.
  - Fotoğraftan bağımsız denetim için kayıtlı yüzeyde taramanın nokta renginden (a*) kırmızı dudak–deri geçişi bulundu.
    - Alt dudakta geçiş keskin (8–11 a*/mm). 2.8'de bu geçiş dudak noktalarının 1,6 mm (17) ile 3,6 mm (84, 314) altında.
    - Üst dudakta geçiş zayıf (2,5–6 a*/mm); karar için kullanılmadı.
  - Set A'nın 45° fotoğraflarında da aynı yön var (kayıt bu fotoğrafları kullanmıyor): 84/314 dikeyde 2,5–3,0 mm yukarıda.
- **Köşedeki bükülme:** etkilenen, köşenin ~1 mm içindeki ve yarık boyunca birkaç üçgen.
  - Bu üçgenler Yol 1'de kameraya dönük; veri ağırlıkları tam, taramaya 0,4 mm içinde oturuyorlar.
  - Tarama yarığı ve köşe kıvrımını çözemiyor; düz yüzeye çekilen FLAME kıvrımı katlanıyor.
  - Yarığı veri teriminden çıkarmak (1,5–3 mm) bükülmeyi azaltmadı.
- **Denenenler (Set A):**
  - **m8 (12 Aralık):** ön kameraya dönük dudak noktaları ön görüntüde, hedef Yol 1'in izdüşümü. Önden dudak 1,26 → 1,14 mm; incelik kalıyor.
  - **Hedef ön fotoğrafın yüz noktası:**
    - Önde 0,64 mm. 45°'lerde (sağ/sol) 2,38/1,61 → 1,82/1,03 mm. Alt dudak sınırına uzaklık 0,6–1,2 mm.
    - Ama dudakta 2 sivri. FLAME'in dudak kenarları 2,5–6,5 mm; 2,7 mm uzatma vertex aralıklarını eşitsizleştiriyor.
    - Bu sivriler tümsek değil, yüzeyde kayma: Laplace'ın teğet bileşeni 1,1–1,4 mm, normal bileşeni 0,1–0,5 mm.
    - Ağırlığı düşürmek ve düzeltmeyi harmonik ya da biharmonik yaymak sivriyi gidermedi.
  - **FLAME ifade bileşenleri (100) şekil aşamasında:** dudağı FLAME'in kendi biçimiyle kalınlaştırıyor, sivri 0. Ama şekil ve ifade birlikte çözülünce dudak hedefi bütün kafayı oynatıyor (kulak medyan 1,0–1,3 mm, alın 0,5 mm).
- **Öneri: iki adım.**
  1. **A1:** şekil aşaması 2.8'deki gibi (Yol 1 hedefleri).
  2. **A2:** yalnız alt yüz maskeli ifade bileşenleri (100, Δψ ~ N(0, 1)). Maske subnasale'nin altında tam, göz köşelerine doğru yolun %60'ında sıfır.
     - Bütün dudak noktaları (14) ön fotoğrafın yüz noktasında; kamera ışını boyunca serbest.
     - Işını Yol 1 normaline 45°'den eğik olanlar (köşeler, iç dudak) ışın boyunca Yol 1 derinliğine zayıf bağla (5) tutulur.
  3. **B:** ofset aşaması 2.8'deki gibi; dudak noktaları aynı hedefte, ağırlık 10. 25'te dudakta sınırda bir sivri çıkıyordu (1,02 mm).
  - İfade alt dudağı neredeyse tek başına düzeltiyor (84'te artık 3,31 → 0,77 mm; hiçbir bileşen ±3'e dayanmıyor); ofset kalanı kapatıyor.
  - **Set A:**
    - Alın, göz çevresi, kulak ve boyun 2.8 ile aynı (medyan 0,00–0,01 mm); dudak ~1 mm değişiyor.
    - 45° dudak hatası 2,38/1,61 → 1,73/0,88 mm. Alt dudak sınırına uzaklık 0,45–1,07 mm.
    - Sivri 0; dudakta en büyük Laplace 0,87 mm'nin altında. 2.8'in göz çevresi zaten 0,98 mm, yani eşiğe yakın.
    - Köşede 90°'yi aşan dönme 4+2 → 2+0 üçgen; sağ köşede 45–90° arası dönen üçgen 17 → 23.
  - Ağırlıklar (ışın bağı 5, B'de dudak 10, maske) Set A'da seçildi: sivri payı ve fotoğraf artığı. Set B yalnız varyantlar arasında karar için.
- **Set B** (prototip, `20261215-100627`):

  | Ölçü | 2.8 | Öneri |
  |---|---|---|
  | Yüz noktası (mm) | 1,687 | **1,484** |
  | Dudak: ön / sağ 45° / sol 45° / alt / üst (mm) | 1,51 / 2,66 / 2,14 / 1,67 / 1,41 | 0,80 / 2,16 / 1,69 / 1,21 / 0,75 |
  | Profil burun konturu (mm) | 0,659 | 0,677 |
  | ±90° IoU | 0,949 | 0,949 |
  | Burun genişliği / kanat konumu (mm) | 1,01 / 1,30 | 0,93 / 0,90 |
  | ΔE2000 (göreli) | 5,681 (5,493) | 5,871 (5,586) |
  | Keskinlik | 0,959 | 0,974 |
  | Kapak açıklığı farkı (mm) | 0,763 | 0,697 |
  | Burun deliği IoU | 0,604 | 0,716 |
  | Kusur | 0 | 0 |

  - **Göreli ΔE artışı ölçümün kamerasından geliyor.** Set B'de her fotoğrafın kamerası göz ve dudak noktalarından kuruluyor; dudak oturunca kamera 0,3–1,3° döndü.
    - Modelin göz çevresi değişmedi: geometri 0,000 mm, doku farkı 0,38/255 (alındaki temel farkla aynı).
    - Dudakta göreli ΔE 5,94 → 5,66. Göz çevresinde 5,49 → 5,69, ama göz noktası hatası iyileşti (önde 1,11 → 0,91 mm).
  - **Karşılaştırma:**
    - Şekil ve ifade birlikte (tek adım): yüz noktası 1,437 mm, profil 0,604 mm, ama bütün kafa oynuyor; göreli ΔE 5,683.
    - İfadesiz: 2 sivri.
  - Süre: akış 55 → 62 sn.
- **Eren'in gözle kontrolü (prototip, 15 Aralık):** "dudak önden güzel ama 45 ve 90 da hiç alakası yok. renkte sorun yok."
  - Sorun ağız köşesinde: "fazla geride, çökük". 2.8'de de aynı.
- **Köşe tanısı (Set A):**
  - Taramada köşenin yanındaki yanak Yol 1'den 2,5–4 mm önde, dudaklar 2–5 mm geride. Yol 1'de köşe yanaktan ~3 mm öndeydi; kayıt köşeyi bu ikisinin arasında büküyor.
  - 90°'den bakınca köşe çevresinde (8 mm) arkasını dönen yüz: Yol 1'de 0; 2.8'de sağda 29 (41 mm²), solda 18 (14 mm²).
    - Bu yüzlerin normali yana ve öne bakarken (−0,3, −0,5, 0,85) aşağı dönüyor (0,1, −0,9, 0,4). Yandan bakınca köşenin altı karanlık bir girinti gibi görünüyor.
    - Dönme şekil aşamasında başlıyor (10–11 yüz), ofset aşamasında büyüyor.
  - Tarama bu yüzleri iyi görüyor: 18–24 kamera, en dik bakış ~50°, gürültü 0,5–0,6 mm (başka yerlerle aynı). Ama köşe üçgenleri küçük (1–8 mm²); 0,5 mm'lik gürültü normallerini onlarca derece döndürebilir.
  - Videonun köşeyi kendi tarafından gören kareleriyle üçgenlenen dış köşenin (61, 291) derinliği modelle ±0,7 mm tutuyor.
  - Denenenler:
    - Köşe diskini veri teriminden çıkarmak: sağda 41 → 18 mm², solda değişmedi.
    - Yarığı veri teriminden çıkarmak: etkisiz.
- **Öneriye ek: köşe bölgesi bütün olarak taşınır.**
  - Bölge: köşeye 4 mm içinde tam, 7,5 mm'de sıfır (FLAME şablonunda). Göz bölgesi düzeneğiyle taşınır:
    - aşama A'da bölgenin, çekirdeğinin ortalama hareketinden ayrılması cezalı;
    - aşama B'de yalnız öteleme;
    - veri terimine girmez.
  - Köşe Yol 1'deki biçimini korur; yeri çevresinden ve köşe noktasından gelir.
  - **Set A:**
    - Yandan arkasını dönen köşe yüzü: sağda 41 → 8 mm², solda 14 → 7 mm².
    - Köşenin 10 mm içinde normali 45°'den çok dönen üçgen 26 → 0. Köşe yanağın 3–4 mm önünde, Yol 1'deki gibi.
    - Köşenin yanındaki yanak taramaya 0,4 mm içinde oturuyor.
    - Bölge boyu (3/6, 4/7,5, 5/9 mm) sonucu az değiştiriyor; ortadaki seçildi (Set A'da).
  - **Set B** (`20261215-103945`, dudak + köşe):
    - Yüz noktası 1,687 → 1,468 mm.
    - Dudak hatası önde / sağ 45° / sol 45°: 1,51 / 2,66 / 2,14 → 0,82 / 2,23 / 1,63 mm.
    - Göreli ΔE 5,493 → 5,515. Burun genişliği 1,005 → 1,005; kanat konumu 1,296 → 0,885.
    - Profil 0,659 → 0,673 mm; keskinlik 0,989; 0 kusur. Akış 62,7 sn.
- **Eren'in gözle kontrolü (dudak + köşe, 15 Aralık):** "hala bir düzelme gözükmüyor".
  - Kil modunda da köşe çökük, yani sorun biçimde, dokuda değil. Yol 1'de köşe "hafif geride".
- **Köşede ölçülenler (Set A):** hepsi 1–2 mm'lik ve birbiriyle çelişen işaretler veriyor.
  - Profil silüeti (videonun profil kareleri, baş maskesi, MediaPipe'sız): dudak ve çene burun ucuna göre 0,5–1,3 mm önde; dudak profili doğru.
  - Dokulu çizimle kare karşılaştırması (aynı COLMAP kamerası, MediaPipe ikisinde birden): profile yakın karelerde köşe iki yanda da 1,1–1,7 mm geride. 40–60°'de işaret dönüyor; burun ucunda da ~2,5 mm kayma var.
  - Köşeyi kendi tarafından gören karelerle üçgenleme: dış köşenin derinliği ±0,7 mm.
  - Set A'nın "45°" fotoğrafları önden yalnız 16–28° dönük; köşe derinliği ayrılamıyor.
  - Geniş halka (10–16 mm) düzlemine göre köşe diski modellerde taramadakinden daha çukur: 1 mm'den derin pay 0,25–0,36'ya karşı 0,20–0,26. Yol 1'de de öyle.
- **Köşeyi öne getirme denemeleri** (yanakla dudak arasındaki göreli derinliği en çok 0,5–1 mm oynattı):
  - Köşe bölgesinin derinlik bağını kaldırmak.
  - Köşeyi veriden çıkarıp bölgesiz bırakmak (bükülme geri geliyor).
  - Köşe kıvrımında eğriliği cezalandırmak (yüksek ağırlıkta 7 sivri).
  - Köşenin çevresine göre derinliği şekil aşamasında FLAME'in kendi köşe biçiminden geliyor. Taramada köşede bir çukur var. Videoda köşe ancak sıyırarak görülüyor (kameralar göz hizasında, yükseklik −17° … +9°).
- **Sonuç:** köşe için güvenilir bir hedef yok; elimizdeki veri köşeyi yandan ağız hizasında görmüyor.
- **Karar (Eren, 15 Aralık):** dudak düzeltmesi uygulanır (köşe bölgesi olmadan); köşe ayrı iş (2.7c).
- **Uygulama (`scan/register.py`):** `lip_stage` (dudak terimleri, alt yüz maskeli ifade tabanı) ve `register_stages` (A → A2 → B).
  - Set A'da prototiple birebir aynı (en büyük fark 0,0000 mm).
  - Set B (`20261215-112724`): prototiple aynı. Yüz noktası 1,484 mm, göreli ΔE 5,586, 0 kusur, akış 63 sn.

**15 Aralık, 3090: tarama kaydı geri alındı (2.7, 2.8, 2.7b; Eren).** main yine Yol 1'de; Set B v1.1 ile birebir aynı.
- **2.9 doku (denendi, commit edilmeden geri alındı).** Doku kameraları kayıtlı yüzeyin çerçevesinde kuruldu: video kareleri COLMAP kameralarıyla (8 kare, tam çözünürlük, bozulmasız), fotoğraflar tarama karelerine SIFT + PnP.
  - Set B (`20261215-122554`): ΔE 5,871 → 4,851 (göreli 5,586 → 4,927), keskinlik 0,974 → 0,964; geometri aynı, 0 kusur. Akış 63 → 77 sn. Renk kapısı (≤ 5,533) geçiliyordu.
  - Eren'in gözle kontrolü: "alt çene çok geriye gelmiş"; ardından "SON DEĞİŞİKLİĞİ GERİ ALALIM" (2.9'un tamamı).
  - Yan bulgu: yüksek çözünürlüklü video kaynakları ton eğrisinden geçmiyordu. 2.7b'de ve Yol 1'de etkisiz, çünkü orada dokuya yüksek çözünürlüklü video karesi girmiyor.
- **Çene tanısı (Set A, yalnız sayı).** Çene 2.7'deki kayıttan beri geride; 2.7b ve 2.9 oynatmadı.
  - Burun ucuna göre çene ucu derinliği: Yol 1 −39,2 mm, kayıt −45,1 mm (2.8'de −44,9).
  - Set A profil fotoğrafları (tarama karelerine SIFT ile kurulan kameralar), çene − burun (+ = önde), sağ / sol 90°: Yol 1 +2,0 / +2,0; kayıt −1,84 / −1,75; tarama −3,0 / −3,1 mm. İki yan aynı; kamera hatası değil.
  - Video profil kareleri (18 sağ / 7 sol): Yol 1 +2,8 / +4,3; kayıt −0,9 / +0,1; tarama −1,9 / −0,8 mm.
  - Sebep taramanın çenesi: tarama çeneyi fotoğraflara göre ~3 mm geride kuruyor, kayıt yüzeyi taramaya oturtuyor. Videoda ağız kapalı (iç dudak aralığı 0,2 mm), çenede saç maskesi yok.
  - Set B'de çene için ölçü yok: profil hatası yalnız burun bandında, ölçüm kamerası da çene dahil konturla hizalanıyor.
- **Çene için profil silüet terimi (prototip; repoya girmedi).** Aşama B'de alt dudaktan çene ucuna kadar her kontur örneği için bir yatay görüntü düzlemi satırı. Fotoğraf konturu burun bandının medyan kaymasıyla düzeltildi; Huber 2 mm, ağırlık 10.
  - Set A çene − burun: −1,84 / −1,75 → −0,24 / −0,46 mm; bir yana oturtup öbüründe ölçünce −1,06 / −1,07. Çene ucu +1,7 mm öne; 85 vertex, en çok 2,4 mm.
  - Set B (`20261215-142142`): profil 0,677 → 0,588 mm, ±90° IoU 0,949 → 0,948, yüz noktası 1,484 → 1,473 mm, ΔE 5,871 → 5,784 (göreli 5,586 → 5,450), keskinlik 0,974 → 0,949, burun genişliği 0,925 → 0,895 mm, 0 kusur.
  - Eren'in gözle kontrolü: "yok gene iyi değil. burunu da beğenmedim geri alalım". Burunda beğenilmeyen: profil ya da sırt (yandan sırt veya uç yanlış duruyor).
- **Karar (Eren, 15 Aralık): taramanın tamamı geri alınır.** 2.7 (`b602005`), 2.8 (`22e520e`) ve 2.7b (`a91a49c`) tek bir revert commit'inde; geçmiş yeniden yazılmadı.
  - Giden: `scan/register.py`, `scan/hair.py` ve testleri; `BURUN_SCAN_DIR` (`scan_dir`); `SCAN_NOT_USED` ve `HAIR_NOT_USED`; GLB'deki `hair` düğümü ve `hair.ply`; ön yüzde kafanın `head` adıyla bulunması (4.1).
  - Kalan: 2.1–2.6 (kareler, maskeler, COLMAP, yoğun yüzey, hizalama), `_tarama/bas_maskeli` ve bu planın tarihçesi.
  - 2.9'un yedeği `register.py`'ye bağlı; bu geri almadan sonra olduğu gibi uygulanmaz.
  - Set B (`20261215-143411`, `BURUN_SCAN_DIR` yok): v1.1 ile birebir aynı. Profil 1,229 mm, ±90° IoU 0,917, burun genişliği 1,112 mm, kanat 1,122 mm, ΔE 5,533 (göreli 5,380), keskinlik 0,954, yüz noktası 1,632 mm, burun deliği IoU 0,568, sırt 1,157 mm, 0 kusur. Akış 63 → 23 sn.
  - Faz 2 kapısı yine ✖ (profil ≤ 1 mm; yüz noktası ve renk Faz 1'den iyi olmalı).

**15 Aralık, 3090: çene ve burun bölümü ölçüsü (Set B, tanı; akış ve ana ölçüler değişmedi).** Yeni ölçüler hedefsiz, `make eval` raporunda "Profil biçimi" altında. Doğrulama: v1.1'in çenesi ya da burun ucu 3B'de bilinen miktar oynatıldı ve gerçek Set B'nin altı profil karesinde ölçüldü.
- **Burun bölümleri (`eval/profile.py`).** Modelin ön yolunun (silüet konturu) fotoğraf silüetine işaretli uzaklığı (+ = model dışarıda), FLAME'in anatomik noktalarıyla dört bölümde: kök, sırt, uç, kolumella. Fotoğraf maskesi önce görüntünün kenarına oturtulur (GrabCut; giysi dışarıda).
  - Burun ucu 1,5 mm öne: uç +1,26 ± 0,03 mm, sırt +0,21, kolumella +0,28, kök 0. Çene 1,6–1,8 mm öne: burun bölümleri ≤ 0,2 mm.
- **Çene: çene–burun açısı ∠N'–Prn–Pg'** (nasomental açı; mm karşılığı açı farkı × fotoğrafta |Prn–Pg'|). Noktalar her silüette ayrı bulunur; kamera hizası açıyı değiştirmez.
  - Çene 1,6–1,8 mm öne: +1,75 ± 0,65 mm. Burun ucu 1,5 mm öne: −3,71 ± 0,44 mm. Ölçü çeneyle burnun dengesidir; burun bölümleriyle birlikte okunur.
  - `right90`'ın ilk iki karesinde fotoğrafın çenesi pencerede tepe yapmıyor (çene altına yaka giriyor): sağ yan tek kareden.
  - Denenip bırakılan iki tanım. Hizaya bağlı çene bölgesi: hiza çenedeki değişimin ~%80'ini yutuyor (+0,37 ± 0,21 mm), çünkü PnP çene ucunu, kontur hizası çenenin önünü kullanıyor. Sn köşeli yüz dışbükeyliği: burundan bağımsız (uç 1,5 mm öne: −0,30 ± 0,71 mm) ama Sn'nin derinliğine 1,6 kat bağlı; v1.1'in Sn'si fotoğraftakinden 0,7–2,4 mm sığ olduğu için çeneyi −4,2 mm gösterdi.
- **Profil biçiminin kendi hizası; ana ölçüler değişmedi (Eren, 15 Aralık).** Profil biçimi PnP kamerasını ayrıca hizalar: hizaya çene altı girmez (modelin konturu çene ucunun glabella–çene açıklığının %5'i kadar üstünde biter, `PROFILE_SHAPE_BELOW_CHIN`), giysi (MediaPipe sınıf 4) fotoğrafın kişi maskesinden çıkar. Ana ölçülerin hizası eskisi gibi (çene altı dahil, %10 alta).
  - Neden: aynı model, aynı poz, üç kare. Ana hizanın ölçeği sağda 0,99 / 0,99 / 1,05, solda 1,05 / 1,08 / 1,08 oynuyor; burun konturu da onu izliyor (sağda 2,21 / 1,68 / 0,79 mm). Fark fotoğrafların çene altından (yaka, boyun); `right90` 2. karede çene bölgesinin %44'ü giysi. Çene altısız hizada v1.1'in ölçeği altı karede 0,98–1,00.
  - Bu hiza ana ölçüye alınsaydı (v1.1 / kayıt): profil 1,229 / 0,677 → 2,297 / 1,125 mm (yalnız giysi çıkınca 1,364 / 0,634; yalnız çene altı çıkınca 2,447 / 1,335), ±90° IoU 0,917 / 0,949 → 0,958 / 0,965, YOLO profil noktası (tanı) 4,798 / 4,602 → 4,442 / 4,299 mm.
  - Kayıtlı modelde çene altısız hizada da ölçek 1,01–1,05 oynuyor ve burun konturu onu izliyor (`right90` 1. kare 2,34 mm, 2. kare 1,00 mm).
  - Set B (son hâl): v1.1 (`20261215-164451`) ve kayıt (`20261215-164525`) ana ölçülerde öncekiyle birebir aynı (v1.1: profil 1,229 mm, ±90° IoU 0,917, ΔE 5,533).
- **İki model, profil biçimi** (model − foto, mm, sağ / sol; çenede sağ yan tek kare):

| | v1.1 | kayıt (2.7b) |
|---|---|---|
| Çene, burun ucuna göre | +5,08 / +5,44 | −2,05 / −1,65 |
| Burun kökü | +2,09 / +1,40 | +1,77 / −0,09 |
| Burun sırtı | +1,34 / +1,92 | +1,31 / +0,03 |
| Burun ucu | −1,18 / −1,00 | +0,91 / −0,05 |
| Kolumella | −2,51 / −2,63 | −1,72 / −0,74 |

- v1.1'in burnu yandan basık: kök ve sırt dışarıda, uç ve kolumella içeride. Çene açısındaki +5,3 mm'nin büyük kısmı burundan; uçtaki −1,1 mm tek başına ~+2,7 mm getirir.
- Kayıtlı modelde çene iki yanda ~2 mm geride (Eren: "alt çene çok geriye gelmiş"). Burun sağdan kök, sırt ve uç boyunca 0,9–1,8 mm dışarıda, soldan yerinde.
- Set A'daki çene tanısıyla (yukarıda, başka tanım) yön aynı: kayıt orada −1,84 / −1,75 mm; Yol 1 orada +2,0, burada +5,3 mm.
- **Eren'in gözle kontrolü (v1.1, 15 Aralık):** "kil gayet okey de doku sanki biraz bozuluyor". Burun bölümleri burnu basık ölçüyor, göz basık görmüyor; beğenilmeyen kayıtlı modelin burnunu da ölçü v1.1'den iyi sayıyor. Burun bölümleri gözle doğrulanmadı. Çene açısı kayıtlı modelde göze uyuyor.
- **Karar (Eren, 15 Aralık):** ana ölçü eski hâliyle kalır; çene açısı ve burun bölümleri raporda tanı olarak, burun "gözle doğrulanmadı" notuyla. Hizanın oynaması Ölçüm notlarında.

**15 Aralık, 3090: doku tanısı, burun (yalnız sayı; akış değişmedi).** Eren, v1.1 için: "doku sanki biraz bozuluyor". Ekran görüntüsünde burnun sol yan duvarında kenarı keskin, açık bir yama ve kanadın kenarında açık mavi-beyaz bir leke var. Akış Set A'dan yeniden çalıştırıldı ve harmanlamanın girdileri burnun alt bölgelerinde ölçüldü (`shared/flame_regions.json`).
- Burun dokusu ön ve iki 45° fotoğraftan, bir de videodan 7 kareden harmanlanıyor; profiller yalnız yanak arkasını dokuyor. Renk eşitleme kapalı (9 Aralık'ta açılınca her bölge ~2 L* koyulaşmıştı).
- Video kareleri fotoğraflardan açık ve mavi: `video_1` ön fotoğraftan +6,6 L* açık, b* −4,4 (sol 45°'ye göre +5,4 L*). Sol kanadın %15'inde ve sol yan duvarın %5'inde baskın kaynak `video_1`; burun ucunun ön fotoğrafın görmediği kenarını (%3) video kareleri dolduruyor. Mavi lekenin adayı bu.
- Fotoğraflar arasında ton farkı var: sol 45° ön fotoğraftan burun kökünde +6,1, yan duvarda +3,0 L* açık; sağ 45° sırtta −3,2. Baskın görünüm değişince fark keskin kenar olur: sol kanadın %31'i geçiş bölgesinde ve oradaki fark medyan 9,5 L* (ön / sol 45°); kolumellada 14,7.
- Konum kayması değil: görünümler yüzeyde birbirine göre medyan ≤ 0,06 mm, p90 ≤ 0,28 mm kayık (UV'de optik akış); kaydırınca fark azalmıyor (5,4 → 5,3 L*). Fark ışık ve pozlamadan.
- Arka plan sızıntısı değil: baskın kaynak piksellerinin doku ön planı kenarına uzaklığı medyan 84–227 px.
- **Video karelerini burundan çekmek denendi, geri alındı (Eren: "abi burun bozuluyo geri al değişiklikleri").** Burunda video kareleri yalnız fotoğrafların görmediği yerde kaldı: FLAME burun bölgesi, dışa 5 mm geçiş; fotoğrafların toplam ağırlığı 0,02'ye çıktıkça video ağırlığı 0'a indi.
  - Sol kanatta video baskınlığı %15 → %1, sol yan duvarda %5 → 0. Burun ucunun alt kenarı (%3) ve kolumella (%1) videoda kaldı; ön fotoğraf oraları görmüyor.
  - Set B (`20261215-165012`): ΔE 5,533 → 5,534 (göreli 5,380 → 5,380), keskinlik 0,954 → 0,954, burun deliği IoU 0,568 → 0,567; geometri aynı.
  - Sol kanatta ön ile sol 45° arasındaki geçişte görünümler arası fark medyan 9,5 → 15,9 L*: video karesi bu geçişi yumuşatıyormuş.
  - Geri almadan sonra Set B (`20261215-165621`): v1.1 ile birebir aynı.

**22 Aralık, 3090: saç katmanı, yüz kaydı olmadan (2.8).** 15 Aralık'ta kayıtla birlikte geri alınan saç katmanı (A) tek başına geri geldi (Eren'in kararı, 22 Aralık). `BURUN_SCAN_DIR` verilince taramanın saçı v1.1'in kafa derisinin üstüne eklenir. Kayıt (2.7), dudak (2.7b) ve `SCAN_NOT_USED` geri gelmedi.
- **Neden ayrılabildi:** katman kayda değil, nokta oylarına ve yüz noktası hizasına dayanıyor. Giriş noktası `scan/hair.py`'de `scan_hair`, oylar `scan/points.py`'de. Kafanın `head` adıyla bulunması (4.1), `hair.ply` ve `HAIR_NOT_USED` de geri geldi.
- **Onaylanan sürüme göre (`20261212-193231`; dış yüzey, medyan / p90):** tepe +0,1 / 0,8 mm, ön üst −0,9 / 3,1 mm, yanlar +0,1 / 2,6 mm. Arkada saç 9,0 / 12,5 mm daha dışarıdaydı (ilk hâl; aşağıda düzeltildi): gözlenen saçın %27,5'i v1.1'in kafa derisinin içinde kalıyor ve katman orada 1 mm'lik en ince hâliyle kafa derisini izliyordu. Renk çok yakın (L* medyanı arkada 27,2 → 26,8, tepede 12,5 → 12,5, önde 31,9 → 35,0).
- **Bulunan ve düzeltilen hata (`column_data`):** bir sütundaki saç noktaları iki ayrı yükseklikte toplanınca medyan aradaki boşluğa düşüyor, renk bandı boş kalıyor ve renk NaN çıkıyordu. NaN dolguyla yayılınca ilk koşuda (`20261222-105304`) saçın %36'sı simsiyahtı (arka %49, tepe %39). Kayıtlı kafada böyle bir sütun yoktu. Renk artık medyana en yakın noktalardan geliyor; testi var.
- **Hiza sınırı 3 mm (`SCAN_ALIGN_MAX_RESIDUAL_MM`):** Set A'nın taramasına Eren'in kafası 2,09 mm, FLAME'in ortalama yüzü 3,33 mm artıkla oturuyor; 200 rastgele FLAME yüzünün %2'si sınırın altında (4 mm'de %44 olurdu). Kesin bir kimlik denetimi değil; tarama modeli çıkarılan kişinin olmalı.
- **Set B, ilk hâl (`20261222-105513`):** v1.1 ile birebir aynı; `head` düğümü ve doku bayt bayt aynı. Akış 23 → 34 sn, GLB 1,8 → 2,1 MB.
- **Eren'in gözle kontrolü (ilk hâl):** "saç çok fazla dışarı çıkmış gibi görünüyor. kaç mm çıkardın?" Eklenen kalınlık (medyan / en çok): tepe 4,5 / 8,0 mm, ön 3,9 / 6,7, yan 1,8 / 5,5, arka 1,0 / 3,6. Fazlalık saçta değil, altındaki kafada: model silüetinin fotoğraf silüetine uzaklığı, başın yönüne göre (Set A ve B, 20 fotoğraf; foto maskesi saç dahil, giysi hariç; kare medyanı, mm, + = model dışarıda):

| Yön (0 ön, 180 arka) | v1.1, saçsız | + saç (ilk hâl) | + arka köşeler içeride | 12 Aralık'ta beğenilen |
|---|---|---|---|---|
| Tepe | −9,3 | −4,1 | −3,9 | −5,8 |
| Ön üst | −1,0 | −1,3 | −1,3 | −1,3 |
| Yan (60–110°) | −8,2 | −5,6 | −4,1 | −3,4 |
| Arka köşe (110–155°) | +5,7 | +6,6 | +0,5 | +2,9 |
| Arka köşe, sol 45° fotoğrafları | +7,5 | +8 | +5 | +6,5 |
| Arka köşe, sağ 45° fotoğrafları | +6 | +7 | +0,5 | +2,5 |
| Arka orta | −0,5 | +0,4 | −0,3 | −3,8 |

Düzeltme (aynı gün): "arka orta" satırı yanlış. Bu ölçüde ±90° kameralar ~12° yanlıştı; gerçek kameralarla arka orta 11–15 mm dışarıda (aşağıda, ikinci çekim).

- **Arka köşeler saçın altına alındı (Eren'in kararı, 22 Aralık; `tuck_scalp`):** kafa derisi yalnız arkada, gözlenen saçın 1,5 mm altına inecek şekilde yumuşak bir alanla kayar (en çok 7,8 mm). Arkanın taranmamış ortası yerinde tutulur (sonra kaldırıldı: ikinci çekim notu). Kulak kepçesi tek parça öteler: sol 2,9, sağ 4,8 mm. Kayma dokudan sonra, dışa aktarımda uygulanır (`HairMesh.head_offset`); saç yazılamazsa kafa da eski hâlinde kalır.
  - Alın, yanak, burun, dudak ve göz çevresi 0,0000 mm; boyun en çok 1,8 mm; doku bayt bayt aynı.
  - Kulak sabit tutulunca (ilk deneme) köşe ancak 4,8 mm'ye indi ve 7 sivri çıktı: en kalın yer kulağın hemen arkası. Bükülme ağırlığı 5'te 2 sivri var ve sağ köşe fotoğrafların ~3 mm içine giriyor; 40'ta 0 sivri. Ağırlık seçilirken Set B silüetlerine de bakıldı (yüz ölçüleri bundan etkilenmiyor).
  - Kalan: sol köşe sol 45° fotoğraflarında hâlâ ~5 mm dışarıda. Video başın sol arkasını az görüyor (135–155°'de 25 kafa derisi vertex'inin 13'ü taranmış, güven 0,18). Kalıcı çözüm arka tur (yeniden çekim, B).
- **Set B, son hâl (`20261222-112739`):** ±90° IoU 0,917 → 0,919, göreli ΔE 5,380 → 5,376; öbür ana ölçüler v1.1 ile aynı (profil 1,229 mm, yüz noktası 1,632 mm, burun genişliği 1,112 mm, ΔE 5,533, keskinlik 0,954), 0 kusur. Kulakta ΔE 8,78 → 8,79. Akış 34 sn.
- **Eren'in onayı (son hâl, 22 Aralık):** "evet, commit edip main'e push et".

**22 Aralık, 3090: burun dokusu, dikiş düzleme (`texture/seam_level.py`).** 15 Aralık'taki doku tanısının devamı (Eren: "evet, burundaki açık yamayı düzeltmeyi dene"). Yalnız burun değişti; geometri, saç ve yüzün kalanı aynı.
- **Keskin kenarın sebebi atlasın parçaları.** xatlas burnu 16 UV adasına bölüyor. Çok bantlı harmanlamanın kaba bantları (en kabası ~8 mm) UV'de bulanıklaşıyor; ada kenarına, yüzeyde komşu olmayan adaların rengi ve görünüm ağırlığı karışıyor. Yüzeyde yan yana duran iki ada farklı bozulunca aralarında keskin bir ton basamağı kalıyor.
  - Ölçü: dikişin iki yanında (0,4 mm) dokudaki basamak eksi aynı iki noktanın görüntülerdeki basamağı. Burundaki 141 mm dikişin 74 mm'sinde 2 L*'dan büyük yapay basamak vardı. En uzun beşi (5–18 mm boyunda, 3,3–6,1 L*) burnun sol yanında; sağ yan duvardan dikiş geçmiyor.
  - Görüntülerin tek tek kendisinde ve texel başına ağırlıklı ortalamada bu basamak yok (~1 L*). 15 Aralık'taki ton farkları gerçek, ama kenarı keskinleştiren onlar değil.
- **Açık-mavi tonun sebebi video.** `video_1` fotoğraflardan açık ve mavi; onu fotoğraflara uyduran çarpan R 0,94, G 0,86, B 0,82 (öbür kareler 0,92–1,02).
- **Önerilen yol tek başına yetmedi:** 45° ve video karelerini burunda ön fotoğrafın tonuna çekmek basamaklı dikişi azaltmıyor (74 → 77 mm). Burnu ayrı harmanlamak 35 mm bırakıyor, ortak tonla birlikte 26 mm; burna tek parça UV haritası ölçeği bozdu.
- **Yöntem:** sonuç = çok bantlı + w · D(başvuru − çok bantlı); w burunda 1, 9 mm dışarıda 0.
  - Başvuru, fotoğrafların texel başına ağırlıklı ortalaması. Video kareleri yalnız fotoğrafların görmediği yerde ve kare başına tek renk çarpanıyla fotoğraflara uydurularak girer. Eşikler 0,005–0,15 arasında dikişte aynı, tonda yakın sonuç verdi.
  - D, her UV adasının kendi içinde maskeli, yerel doğrusal Gauss: bütün burunda σ 2 mm, sonra ada kenarının 1,5 mm yakınında σ 0,5 mm. İnce ayrıntı çok bantlı sonuçta kalır.
  - Hata olursa çok bantlı sonuç kalır (`TEXTURE_DEGRADED`). `BURUN_TEXTURE_SEAM_LEVEL=false` ile doku v1.1'le bayt bayt aynı.
- **Ölçü tuzağı:** ilk sürümde video kareleri başvuruya olduğu gibi giriyordu. Dikişler kalktı, ama burnun 318 mm²'si bütün fotoğraflardan hem açık hem mavi oldu (v1.1'de 37). Set B bunu göstermedi: burun ΔE'si yedi görünümün ortalamasında daha da düşüktü (6,31; v1.1 6,82). Ton, yalnız fotoğraflara göre de ölçülmeli; video karesini "görüntü" saymak lekeyi gizliyor.
- **Set A, son JPEG'de burun (ton satırlarında fotoğrafların gördüğü yer):**

| | v1.1 | dikiş düzleme |
|---|---|---|
| Yapay basamak > 1 L* (141 mm dikişte) | 105 mm | 8 mm |
| Yapay basamak > 2 L* | 74 mm | 4 mm |
| En büyük yapay basamak | 8,4 L* | 2,1 L* |
| Bütün fotoğraflardan açık (> 1 L*) | 138 mm² | 48 mm² |
| Bütün fotoğraflardan koyu (> 1 L*) | 307 mm² | 88 mm² |
| Bütün fotoğraflardan mavi (> 0,7 b*) | 227 mm² | 60 mm² |
| Hem açık hem mavi | 37 mm² | 4 mm² |
| Hiçbir görüntüde olmayan leke (çevresinden > 3 L* farklı) | 28 mm² | 13 mm² |

- **Bedel:** ince ayrıntı dikişe 0,4–1 mm uzaklıkta %0,4 azaldı, daha uzakta aynı. Burnun 9 mm ötesinde yüzde fark en çok 6/255 (JPEG). Doku adımı ~0,4 sn uzadı.
- **Set B, taramasız (`20261222-122945`; v1.1 → yeni):** genel renk ölçüsü değişmedi (ΔE 5,533 → 5,543, göreli 5,380 → 5,401), keskinlik 0,954 → 0,955, burun deliği IoU 0,568 → 0,569; geometri ölçüleri birebir aynı, 0 kusur. Burnun ΔE'si yedi görünümün altısında azaldı (ön 4,51 → 4,33, sağ 45° 6,96 → 6,51, sol 45° 5,13 → 4,92), alttan arttı (8,33 → 8,46); göreli ΔE altısında azaldı, üstten arttı (3,23 → 3,56). Akış 23 sn, değişmedi.
- **Saçlı model (`20261222-122837`; onaylanan `20261222-112739` → yeni):** kafa ve saç bayt bayt aynı, yalnız doku farklı. ΔE 5,533 → 5,543, göreli 5,376 → 5,396, ±90° IoU 0,919. Akış 34 sn, değişmedi.
- **Kalan:** sol kanatta çevresinden 2 L*'dan çok ayrılan, hiçbir görüntüde olmayan leke 51 → 36 mm². Sol yan duvardaki açık leke (> 3 L*) 4,9 → 1,9 mm².
- **Eren'in onayı (22 Aralık):** "evet, commit edip main'e push et".

**22 Aralık, 3090: yüz dokusu, dikiş düzleme bütün yüzde (`texture/seam_level.py`, `level_face`).** Eren: "evet, yüzün kalanında da dene". Yöntem burundakiyle aynı; geometri, saç, kulak ve yan saç dokusu değişmedi.
- **Burundakine eklenen kurallar** (her biri tek tek kapatılarak ölçüldü):
  - **Yer (`face_weight`):** yüzde 1; yanak arkasında (`side_zone`: kulak, yan saç) ve çenenin altında yumuşakça 0. Kulak da düzlenince Set B kulak ΔE'si 9,72 → 9,97, leke 1230 → 1592 mm²: iki açı FLAME kulağına farklı oturuyor, ağırlıklı ortalama orada çift görüntü yapıyor.
  - **Video eşiği:** fotoğrafların toplam ağırlığı 0,005–0,02 arasında video 1 → 0 (burun sürümünde 0,02–0,1). Saç çizgisinde fotoğraflar eğik görüyor; eski eşikle video oraya karışıyordu (alında bütün fotoğraflardan açık alan 641 mm², yeni eşikle 107).
  - **Göz kuralı:** ön kilit bölgesinde (göz, kaş, dudak) fark yalnız ön fotoğrafın gördüğü texel'den ölçülür. Kirpik dibini yalnız 45° görüyor; kural olmadan onun tonu kapağa yayılıyordu. Kapağın ön fotoğraftan farkı (göz küresine 1,5–3 mm): düzlemesiz 1,10, kuralsız 1,13, kuralla 0,26 L*.
- **Set A, son JPEG (onaylanan burun sürümü `20261222-122837` → yeni):**

| | Dikiş | Yapay basamak > 2 L* | En büyüğü (L*) | Bütün fotoğraflardan açık (mm²) | Koyu (mm²) | Hiçbir görüntüde olmayan leke > 3 L* (mm²) |
|---|---|---|---|---|---|---|
| Alın | 249 mm | 90 → 0 mm | 8,7 → 1,2 | 282 → 71 | 398 → 232 | 58 → 42 |
| Yanak | 217 mm | 23 → 0 mm | 4,5 → 0,6 | 55 → 1 | 37 → 11 | 0 → 0 |
| Burun | 141 mm | 4 → 4 mm | 2,1 → 2,0 | 39 → 37 | 92 → 74 | 28 → 24 |
| Dudak | 167 mm | 48 → 0 mm | 8,5 → 1,2 | 142 → 0 | 12 → 0 | 13 → 0 |
| Göz çevresi | 130 mm | 53 → 42 mm | 40 → 40 | 128 → 16 | 61 → 84 | 95 → 70 |
| Çene | 122 mm | 45 → 5 mm | 8,0 → 3,3 | 122 → 113 | 2 → 12 | 24 → 36 |
| Şakak | 43 mm | 4 → 0 mm | 3,0 → 0,4 | 1 → 3 | 98 → 16 | 22 → 3 |
| **Toplam** | 1069 mm | 267 → 51 mm | | 769 → 241 | 700 → 429 | 240 → 175 |

- **En belirgin eski dikişler:** alnın sağında kaştan saç çizgisine dikey çizgi (x −25 mm, y 57–105 mm, 7,8 L*'a kadar), dudakların sol yarısında ağız çizgisi (6,8 L*), sol elmacık kemiği (4,5 L*).
- **Set B, taramasız (`20261222-122945` → `20261222-135518`):** ΔE 5,543 → 5,611, göreli 5,401 → 5,332, keskinlik 0,955 → 0,951; geometri ölçüleri aynı, 0 kusur. Yedi görünümün ortalaması: alın 3,93 → 3,79, yanak 4,87 → 4,73, burun 6,66 → 6,67, dudak 7,81 → 7,86, göz çevresi 6,18 → 6,27. Saçlı model (`20261222-135620`): göreli 5,396 → 5,322, ±90° IoU 0,919; GLB'de yalnız doku farklı.
- **Bedel:**
  - Göz çevresi kendi ön fotoğrafına yaklaştı (Set A ΔE 0,45 → 0,35), Set B'de ise yedi görünümün beşinde biraz arttı, ikisinde azaldı. Büyük olasılıkla iki çekimin ışık farkı; gözle bakılmalı.
  - Keskinlikteki düşüş dikiş çizgilerinden: dikişlerin 0,8 mm yakını çıkarılınca 0,9578 → 0,9572.
  - Akış 23,5 → 26,2 sn. Adalar dört iş parçacığında düzleniyor (akışta OpenCV tek iş parçacığına ayarlı; tek tek işlenince 28,2 sn).
- **Kalan:** kirpik dibinde ~40 mm basamak: ön fotoğrafın görmediği kapak kenarı 45°'den geliyor. Kulaktaki basamaklar da duruyor (1103 mm dikişin 588'i); orada önce geometri oturmalı.
- `BURUN_TEXTURE_SEAM_LEVEL=false` ile doku yine v1.1'le bayt bayt aynı.
- **Eren'in onayı (22 Aralık, `20261222-135620`):** "evet beğendim, commit edip main'e push et".

**22 Aralık, 3090: ikinci çekim (`eren_2`): genelleme, ±90° kameraları, başın arkası ve kulaklar.** Eren: "biz sadece benim yüzüme göre ezberletme yapmıyoruz dimi? yani başkasını çektiğimizde tüm sistem sorunsuz çalışcak". Aynı kişi, yeni çekim: saç daha uzun, ışık farklı; 5 fotoğraf ve 83 sn'lik tek parça video (4K 30, SDR; göz hizasında tam tur, yukarıdan tam tur, ağız hizasında yarım tur). Kontrol fotoğrafı yok: biçim eski Set B'yle ölçüldü (yüz aynı), saç ve renk sayıyla ölçülemiyor.
- **Hiçbir ayar değiştirilmeden (`20261222-145019`, `f3c737f`):** burun profili 1,229 → 1,185 mm, yüz noktası 1,632 → 1,699 mm, 0 kusur (eski çekim → yeni çekim). Biçim ayarları ilk çekime ezberlenmemiş; bu, ikinci bir kişiyle denemenin yerini tutmaz.
- **Fotoğrafların gerçek kameraları.** İki çekimin fotoğrafları kendi taramalarının içine yerleştirildi (COLMAP `image_registrator`; `eren/_tarama/kayit/txt_gm`, `eren_2/_tarama/tur/txt_foto`). Oturtmanın kameraları ön ve 45°'ye göre: ±90° 7–21°, ön 5–6° yanlış. Ölçüm aracının Set B ±90° kameraları da ~12° yanlış.
- **Burun profilinin iki sayısı var.** Aracın kendi kamerasıyla (bugüne kadarki tanım) v1.1 1,229 mm, gerçek kamerayla 0,85 mm. Araç değiştirilmedi: halka fikri orada işe yaramadı. Faz 2 kapısının (≤ 1 mm) hangi sayıya bakacağı Eren'in kararı; ikisi de yazılır.
- **Çekim halkası (`fitting/multiview_fit.py`, `capture_ring`):** beş fotoğraf aynı yükseklikten, telefon yatırılmadan çekilir (kural §3); kameralar bu ortak halkaya yumuşakça çekilir, profil ±90°'de başlar. ±90° hatası 7–21° → 6–8°, ön 5–6° → ~4°. Kurala uymayan çekimde (halkadan 15°'den çok sapma) kullanılmaz.
  - Genişlik Eren'in yüzüyle değil, 16 rastgele FLAME yüzüyle seçildi (yükseklik fotoğraf başına ±4° oynuyor): ±90° hatası medyan 20,1° → 7,1°, ön ve 45° 1,4° → 1,7°, yüz 1,17 → 1,20 mm.
- **Profil silüeti (`segmentation.person_silhouette`):** tek bölütleme açık duvar önünde konturu koparıyordu. Kişi beş ayrı payla kırpılır, aynasıyla bölütlenir, olasılıklar ortalanır: 10 profil fotoğrafının üçündeki 9–32 mm'lik hata 2–3 mm'ye indi.
- **Başın arkası (düzeltme).** Sabahki notta "arka orta silüete uyuyor" yazıyordu; o ölçüde kameralar yanlıştı. Gerçek kameralarla v1.1'in arka ortası fotoğrafların 11–15 mm dışında. Kafa oranı FLAME nüfusu için olağan (boy 200–202 mm, ortalama 203 ± 7,5): fotoğraflar kafanın derinliğini görmüyor, ancak tarama verebilir. `tuck_scalp` artık arka ortayı yerinde tutmuyor; bükülme ağırlığı, kaymanın pürüzü 0,7 mm'nin altına inene dek kendiliğinden artıyor.
- **Kulaklar taramadaki yerine gider (`ear_shift`).** Kulak komşu derinin çekmesine bırakılınca yeni çekimde sağ kulak gerçek yerinden uzaklaşıyordu (6,5 → 14 mm). Kepçe artık taramanın deri noktalarına ötelemeyle oturuyor (artık 0,8–0,9 mm); kulak taramada net değilse (ilk taramanın sol kulağı) eski kural geçerli. Doku kaymış kafaya pişiyor: kulağın Set B ΔE'si 8,31 → 7,38 (yalnız kayma 7,88), göreli 7,56 → 6,66. Yüzün vertex'leri 0,0000 mm, dokusu p99 en çok 9/255.
- **Saç katmanının yüksekliği (`COLUMN_PERCENTILE`):** sütundaki noktaların medyanı yerine %75'i. Tarama yüzeyi fotoğraf silüetine oturuyor (tepe ve ön üst ±1 mm), medyanla katman 2–5 mm altında kalıyordu.
- **Model silüetinin (kafa + saç) fotoğraf silüetine uzaklığı** (mm, + = model dışarıda; gerçek kameralar, kırpma ortalamalı silüet):

| Yön | Eski çekim: onaylanan `20261222-135620` | Eski çekim: şimdi | Yeni çekim: saçsız | Yeni çekim: şimdi |
|---|---|---|---|---|
| Saç çizgisi | −5,1 | −4,6 | −8,3 | −5,3 |
| Ön üst | −4,0 | −3,1 | −17,6 | −3,7 |
| Tepe | −2,2 | −1,9 | −11,2 | −1,0 |
| Arka üst / alt | +11,9 / +13,7 | +8,0 / +6,5 | +5,9 / +9,6 | −1,1 / −0,6 |
| Yan üst, sağ / sol | −1,0 / +0,7 | −1,4 / +1,1 | −8,6 / −2,2 | −2,2 / −2,1 |
| Arka köşe, sağ / sol | +1,4 / −0,2 | +2,8 / +1,1 | −0,4 / +3,6 | −0,8 / +2,8 |
| 13 yönün ortalaması (mutlak) | 3,66 | 2,66 | 6,49 | 2,29 |

- **Set B (eski kontrol fotoğrafları), saçlı modeller.** "Önce": eski çekimde onaylanan model, yenide değişmemiş sistem (saçsız).

| Ölçü | Eski çekim, önce → şimdi | Yeni çekim, önce → şimdi |
|---|---|---|
| Burun profili, gerçek kamera (mm) | 0,849 → 0,812 | 0,847 → 0,725 |
| Burun profili, aracın kamerası (mm) | 1,229 → 1,211 | 1,185 → 1,126 |
| ±90° IoU, gerçek / aracın | 0,898 → 0,933 / 0,919 → 0,940 | 0,902 → 0,954 / 0,920 → 0,956 |
| Çene önde (mm, gerçek kamera) | 5,0 → 3,8 | 7,7 → 4,6 |
| Yüz noktası (mm) | 1,632 → 1,612 | 1,699 → 1,615 |
| Burun genişliği / kanat (mm) | 1,112 / 1,122 → 1,152 / 1,081 | 0,854 / 1,366 → 0,570 / 1,122 |
| Burun sırtı, yanal (mm) | 1,157 → 0,974 | 1,987 → 1,666 |
| ΔE / göreli (aracın kamerası) | 5,611 / 5,322 → 5,455 / 5,361 | ışık farklı, karşılaştırılamaz |
| Kusur | 0 → 0 | 0 → 0 |

- **Yeni tarama (`eren_2/_tarama/yuzey`), tarif.** Betikler şimdilik depoda değil (`yuzey/betikler`; sıra: `tarama3`, `tarama4`, `yuzey_sec`, `yuzey_ana`, `yuzey_ikinci`). Başın arkasının göründüğü saniyeler ve turların sınırı betiklere bu video için elle yazıldı: başka videoda olduğu gibi çalışmazlar. ✔ 23 Aralık: tarif depoda ve tek komutta (`make scan`; aşağıda).
  - Eski kare seçimiyle tarama, kamera başın tam arkasından geçerken kopuyordu. İki sebep: koyu saçta az ve benzer öznitelik, bir de maskenin çökmesi (baş kadrajı doldurunca kişi bulunamıyor).
  - Maske: kare hem olduğu gibi hem çevresine pay eklenerek bölütlenir (`scan/masks.py`, `SCAN_MASK_PAD`). Yüzü görünmeyen 183 karenin 16'sı düzeldi.
  - Kareler: her ~0,185 sn'de en net kare, başın arkasında ~0,085 sn'de bir; 350 kare.
  - Öznitelik: kontrastı artırılmış gri kopyada SIFT (gama 0,6 + CLAHE), 3200 px, eşik 0,002, 10 bin nokta, afin biçim ve alan havuzlama. Eşleme: 1,6 sn içindeki komşular ve turlar arası çiftler (4 sn'den uzak, kabaca ≤ 18° yakın); 4849 çift.
  - SfM: 347/350 kare, 1,27 px; öznitelik ve eşlemeyle ~13,5 dk. Yüzey: 8° aralıkla 128 kare, 1280 px, 50 dk. Birleştirme 3 kare ve 25° (`scan/dense.py`): 1,8 milyon baş noktası.
  - Kaplama (eski → yeni): arka orta %56 → 100, tepe %74 → 100, ense %67 → 78. Yüz noktası hizası 2,50 mm (sınır 3).
  - MediaPipe başın arkasında 6 karede sahte yüz buldu; dünyadaki yönü ters olduğu için atılıyor (`scan/align.py`, `true_faces`).
- **Saç rengi (yeni çekim, kendi fotoğraflarıyla):** L* modelde 17–20, fotoğrafta 14–25; siyah nokta yok.
- **Süre (tek başına, birer ölçüm):** saçsız akış 26,2 → 28,2 sn; saçlı akış eski taramayla 39,6 sn, yeni taramayla 50,4 sn (nokta sayısı 4,5 kat).
- **Kalan:** çene hâlâ 4–5 mm önde. Saç çizgisinde katman fotoğrafın ~5 mm altında (önde kabaran saç kenarda kafa derisine iniyor). Tek kişi, iki çekim: başka yüz ve saçta ölçülmedi.
- **Eren'in onayı (23 Aralık, `eren_2/20261222-164627_yeni-sac`):** "evet, commit edip main'e push et".

**23 Aralık, 3090: tarama tek komutta (`make scan KISI=<kisi> [BASTAN=1]`).** Eren'in isteği: sistem yalnız onun yüzüne göre ezberlenmesin, başkasının videosunda da çalışsın. Girdi `data/capture/<kisi>/A/video.*`, çıktı `data/eval/<kisi>/_tarama/video`. Kod: `scan/run.py` (akış), `scripts/scan_head.py` (komut). Tek bir videoya göre yazılmış saniye kalmadı.
- **Akış:** kareler → maskeler → kamera pozları → yüzey → denetim. Biten adım `scan.json`'a yazılır; yarıda kalan tarama aynı komutla kaldığı adımdan sürer. Videoyu içeriğinin özetiyle (SHA-256) tanır. Başka videonun ya da elle yapılmış bir taramanın üstüne yazmaz.
- **Kareler (`scan/frames.py`, yeniden yazıldı):** 0,25 sn'de, başın arkasında 0,1 sn'de bir en net kare; en çok 450. Kamera başın arkasından geçerken MediaPipe yüzü bir yanda kaybedip öbür yanda bulur (`rough_yaw`). Kısa süren sahte yüzler atılır (`reliable_faces`), kameranın hızı videodan ölçülür (`camera_speed`); video başın arkasından başlayabilir ya da orada bitebilir.
  - Yeni çekimde gerçek kameralara göre: arkadan çekilen 110 karenin 102'si bulundu, yanlış alarm yok; kaba yön hatası medyan 4°, p90 16°. Komutun bulduğu bölümler 13,1–22,5 ve 46,5–53,8 sn; elle yazılanlar 16,3–21,6 ve 47,4–54,6. Video altı ayrı yerden kesilince de arkadaki karelerin en az %85'i bulunuyor.
- **Pozlar (`scan/sfm.py`):** 22 Aralık'taki tarif. Yerleşmeyen kare kalırsa gevşek eşikli ikinci geçiş (`_extend`): ilk videoda kamera yön değiştirirken görüntü bulanıklaşıyor, sonraki 10 sn dışarıda kalıyordu. 123 → 156 / 158 kare, 1,19 → 1,22 px, 30 sn; model bozulursa ilk sonuç kalır. COLMAP rastgele: tablodaki koşuda ilk geçiş de 156 kare yerleştirdi.
- **Yüzey (`scan/dense.py`, `surface_model`):** kamera yolunda 8° aralıkla en net kare (60–150), 1280 px.
- **Denetim ve uyarılar:** karelerin %80'inden azı yerleştiyse, başın çevresinde 45°'den büyük boşluk varsa, tepe yukarıdan görünmüyorsa.

| Elle yapılan tarama → komut | İlk çekim (`eren`) | Yeni çekim (`eren_2`) |
|---|---|---|
| Yerleşen kare | 93/134 → 156/158 | 347/350 → 437/437 |
| Yüzey karesi | 93 → 58 | 128 → 126 |
| Kaplama: arka orta / tepe / ense (%) | 58 / 78 / 71 → 73 / 92 / 75 | 100 / 100 / 81 → 100 / 100 / 78 |
| Saç yüzeyi farkı, medyan / p90 (mm) | 2,1 / 3,9 | 0,7 / 1,3 |
| Başın dış hattının fotoğraftan farkı, 13 yönün ortalaması (mm) | 2,66 → 2,12 | 2,29 → 2,35 |
| Burun profili, gerçek / aracın kamerası (mm) | 0,812 / 1,211 → 0,814 / 1,211 | 0,725 / 1,126 → 0,717 / 1,126 |
| ±90° IoU, gerçek / aracın | 0,933 / 0,940 → 0,948 / 0,950 | 0,954 / 0,956 → 0,958 / 0,957 |
| ΔE / göreli (aracın kamerası) | 5,455 / 5,361 → 5,452 / 5,371 | ışık farklı, karşılaştırılamaz |
| Kusur | 0 → 0 | 0 → 0 |
| Uyarı | başın arkası (183° boşluk) ve tepesi | yok |
| Süre (dk; yüzey adımında ekran kartını paylaştılar) | 51 | 100 |

- **Yüz aynı (0,0000 mm).** Kulakların yeri taramadan geldiği için oynuyor: yeni çekimde 1,2–1,9 mm, ilk çekimde sağ kulak 4,6 mm (kulağın Set B ΔE'si aracın kamerasıyla 8,54 → 8,85, gerçek kamerayla 7,10 → 6,75).
- **Sınırlar:** tek kişi, iki video. İkinci bir kişinin saçı, ışığı ve çekim hızıyla denenmedi. Uygulama taramayı kendisi başlatmıyor (2.10). `BURUN_SCAN_DIR` bütün işlere uygulanıyordu; aynı gün düzeldi (aşağıda).
- **Eren'in onayı (23 Aralık, `eren_2/20261223-115841_tek-komut`):** "evet, commit edip main'e push et".

**23 Aralık, 3090: tarama videodan tanınıyor.** Eren: "evet, uygulama taramayı videodan kendisi tanısın". Önce `BURUN_SCAN_DIR` bütün işlere uygulanıyordu: satır değiştirilmezse başka birinin modeline Eren'in saçı gelebilirdi.
- **Kural:** yüklenen videonun içerik özeti (SHA-256) `data/eval/<kisi>/_tarama/<ad>/scan.json`'dakiyle aynıysa ve tarama bitmişse o tarama kullanılır; birden çoksa en son biten (kök: `BURUN_SCAN_ROOT`). Benzerliğe bilerek bakılmaz: yanlış eşleşme başka birinin saçını takar. Bu yüzden kırpılmış ya da yeniden kodlanmış kopyada model saçsız kalır, uyarı çıkmaz.
- **Çalışan uygulamada denendi (HTTP'den yükleme, ayarsız):** yeni çekim kendi videosuyla saçlı (48 sn; onaylanan `tek-komut` modelinden en çok 0,27 mm farklı), ilk çekim kendi videosuyla kendi saçıyla (36 sn); videosuz ve taraması olmayan videoyla saçsız, uyarısız. Özet çıkarmak 112 ve 243 MB'lık videolarda 0,2–0,5 sn.
- `BURUN_SCAN_DIR` yalnız deneme için duruyor: verilirse videoya bakılmaz. Elle yapılan taramalar (`bas_maskeli`, `yuzey`) durum dosyaları olmadığı için tanınmaz.
- **Kalan (2.10):** uygulama taramayı kendisi başlatmıyor; önce `make scan` çalışmalı.
- **Eren'in onayı (23 Aralık):** "evet, commit edip push et, sonra saçı ve kulağı düzelt".

**23 Aralık, 3090: saç ve kulak (saçın dokusu ve çizgisi, kulağın biçimi ve dokusu; 2.8 ve 2.9'un saç ve kulak parçası).** Eren'in ekran görüntüsünden sonra: "saç neden böyle gözüküyor?", "sonra saçı ve kulağı düzelt". Yeni çekim gerekmedi; hepsi `make scan` klasöründen geliyor.
- **Saçta üç sebep vardı:** renk 3,6 mm'de bir noktaydı (fotoğraftaki 0,3 mm'lik ayrıntının %8'i: başlık gibi); katman üçgen kenarından kesiliyordu (köşelerin %46'sı keskin); şakakta kısa saçın deriyle karışık rengi altındaki net fotoğrafı örtüyordu. Şakakta katmanı kesmek gerekmedi: gerçek doku gelince leke de kalktı.
- **Saçın dokusu (`scan/hair_texture.py`, `scan/views.py`):** başın ortasından tek parça açılım (dikiş yok), kendi JPEG'i (kafanınkinin 0,75'i). Taramanın 4K karelerinden en çok 24'ü seçilir, bozulması giderilir, çok bantlı harmanlanır; tonu fotoğraflardan. Görülmeyen yer, aynı halkanın görülen kenarından yansıtılır.
- **Saç çizgisi:** karelerin saç maskelerinden oylanan olasılığın 0,5 eğrisi; katman 8 mm'lik şeritte saydamlaşarak biter. GLB'de `hair` iki primitive: opak bölüm ve `hair_edge` (`BLEND`). `export.zip`'te `hair.obj` (sözleşme: `docs/api.md`).
- **Kulağın biçimi (`scan/ears.py`):** FLAME'in kulağı herkeste aynıydı. Şimdi önce yeri, eğimi ve boyu (9 başlangıç, insanlardaki yayılımla sınırlı), sonra yumuşak bir kayma alanı taramanın deri noktalarına oturuyor. Kulağın çoğu saçla örtülüyse ya da sonuç güvenilir değilse hazır kulak kalıyor. Ayarlar Eren'in kulağıyla değil 24 yapay kulakla seçildi: yüzey hatası (medyan) 1,74 → 0,18 mm, oturan 23/24; üst dörtte biri saçla örtülüyken 24/24, yarısı örtülüyken 10/24, dörtte üçü örtülüyken 0/24 (doğru: hepsi reddediliyor).
- **Kulağın çevresi (`hair.tuck_scalp`):** çevredeki deri kulağı yumuşakça izliyor. Bükülme ölçüsü düz Laplace'tan "komşuların doğrusal tahmininden sapma"ya geçti, kök sabit değil yumuşak bağlı, boyun zayıfça yerinde tutuluyor. Yüz yine tam yerinde (kayma 0).
- **Kulağın dokusu (`scan/ear_texture.py`):** fotoğraf kameraları yüz noktalarına göre kurulduğu için kulakta 2–29 mm (tipik 4–10) yanlış yere bakıyordu. Doku artık taramanın karelerinden; tonu için kulak her fotoğrafta kıvrımlarından aranıp bulunuyor (taramadaki gerçek kamerayla fark en çok 2 mm, 12 görünüş). Kafanın dokusuna `bake_texture(patch=…)` ile giriyor.
- **Kusur sayacı düzeltildi (`eval/defects.py`), sayılar bu yüzden eskilerle doğrudan kıyaslanmaz:** sayaç modeli konumu en yakın FLAME kafasıyla kıyaslıyordu. Kulak yerine gidince bu kafa kulağa uymak için her yerde dalgalanıyor, düzgün kaymış ensede bile sivri buluyordu (ilk denemede 16 ve 24). İki değişiklik: (1) kusur artık yerel biçimi en yakın FLAME kafasına göre de kusur olmalı (`local_reference`); (2) pürüz, düzgün gerilmeyi saymayan ölçüyle ölçülüyor (`hair.linear_deviation`).
  - Doğru cevabı bilinen sınav (gerçek FLAME kafası + bilinen kayma; 6 kafa): düzgün kaymada (kendi pürüzü ≤ 0,82 mm) yanlış alarm 8–14 → 0; pürüzlü kaymada (en çok 1,4–1,8 mm, 17–47 vertex) 9–31 vertex yakalanıyor. 1,5 mm'lik 128 iğnenin 128'i yakalanıyor, 0,7 mm'lik 0; temiz kafalarda 0.
  - Onaylı modeller iki tanımla da 0. Aynı sayaç kulağın ilk denemesinde gerçek pürüz buluyor (1 ve 6, kulakta ve çevresinde); çevre çözümü bunları giderdi.

| | Yeni çekim: önce → şimdi | İlk çekim: önce → şimdi |
|---|---|---|
| Saç ayrıntısı, fotoğrafa oranı (0,3 / 0,6 / 1,2 mm bantları; 1 = aynı) | 0,08 / 0,13 / 0,32 → 1,68 / 1,12 / 1,18 | — |
| Saçın kapladığı yer, fotoğrafla örtüşme | 0,92 → 0,96 | 0,86 → 0,92 |
| Saç çizgisinin fotoğraftan sapması (mm) | 4,2 → 1,4 | 4,7 → 1,3 |
| Kulak yüzeyi, taramadan (medyan, mm; sol / sağ) | 0,97 / 1,00 → 0,33 / 0,44 | 2,68 / 1,68 → 0,51 / 0,43 |
| Kulak kıvrımlarının fotoğrafla ilintisi | 0,24 → 0,81 | 0,52 → 0,91 |
| Kulağın renk farkı (ΔE) | 5,82 → 2,94 | 6,57 → 4,11 |
| Başın dış hattı (mm, 13 yön, aynı hizayla) | 2,35 → 2,25 | 2,08 → 1,95 |
| Kusur | 0 → 0 | 0 → 0 |

- **Set B (yüz; önce → şimdi):** yüz hiç kaymadı. Yüz noktası (1,615 ve 1,612 mm), burun genişliği (0,57 ve 1,15 mm) ve keskinlik (0,797 ve 0,983) aynı. Gerçek kamerayla burun profili 0,717 → 0,702 ve 0,814 → 0,825 mm, ±90° IoU 0,958 → 0,958 ve 0,948 → 0,956, ΔE aynı (6,638 ve 5,453), göreli ΔE 6,515 → 6,479 ve 5,198 → 5,151. Aracın kendi kamerasıyla burun profili aynı (1,126 ve 1,211 mm); göreli ΔE yeni çekimde 6,543 → 6,753, ilk çekimde 5,371 → 5,316 (yeni çekimin rengi, ışığı farklı olan eski kontrol fotoğraflarıyla güvenilir ölçülmüyor). Çene ölçüsündeki değişim (4,75 → 4,19 ve 4,12 → 3,76 mm) hizadan: yüz oynamadı.
- **Süre (tek başına):** yeni çekim 47,2 → 60,2 sn, ilk çekim 37,4 → 46,7 sn (saç yaklaşık 4–8, kulak 5 sn). GLB 2,2 → 3,7 MB.
- **Bilinen sınırlar:** taramada hiç saç bulunamazsa (kel kişi) tarama katmanı bütünüyle atlanıyor, kulak da hazır kalıyor. Kulağın yarısından çoğu örtülüyse biçimi hazır kalıyor. Gerçek kişi olarak yalnız Eren'in iki çekiminde denendi.
- **Ölçüm notu:** dış hat iki modeli ayrı ayrı hizalıyordu; kulak kayınca hiza da kayıyor ve sahte 3,15 mm çıkıyordu. Karşılaştırma tek hizayla yapılır.
- **Sonraya:** kulak fotoğrafta bulununca gerçek kamera da bulunuyor. ±90° fotoğrafların kalan 6–8°'lik yanlışı bununla düzeltilebilir.
- **Eren'in gözle kontrolü (23 Aralık; `eren_2/20261223-161758_sac-kulak`, beş ekran görüntüsü):** "genel renk sorunları var ve dışarıda duruyor. ss olarak da ekliyorum. en tepede beyaz bi bölge var." Görüntülerde dört kusur vardı; dördünün de sebebi bulundu ve düzeltildi. Yukarıdaki sayılar gösterilen sürümün, aşağıdakiler yenisinin.
  - **Tepedeki beyaz bölge ve lekeler:** dokunun kaba rengi her yerde tek bir karenindi ve saç bakışa göre parlıyor. Tepeyi bütün kareler sıyırarak görüyor (L* 45–57; dik görülen saç 13–20); komşu karelerin sınırında kahverengi, mavimsi ve gri yamalar kalıyordu. Kaba renk artık bakıştan bağımsız: vertex'i dik gören bütün karelerin ortancası, fotoğraf tonuna kanal başına tek doğru (bütün fotoğraflar birlikte), kalanı 30 mm'lik yumuşak bir alan (`hair_texture.coarse_color`, `photo_line`, `hair_target`, `level_tone`). İnce ayrıntı yine karelerin.
  - **Alında ve şakakta siperlik:** kalınlık saç çizgisinde 8 mm'de iniyordu, üstelik modelin alnı taramanın derisinden 2–4 mm içeride olduğu için saç çizgide o kadar yüksek bir basamakla başlıyordu. Geçiş 14 mm oldu (`EDGE_RAMP_M`), kalınlık taramanın derisinden ölçülüyor (`_skin_gap`). Çizginin dışındaki şerit altındaki kafanın rengini alıyor.
  - **Ensede V biçiminde açık çizgi:** kafanın ensesi tahmindi ve saçın hemen altı gerçekten koyuydu (L* 41–47, videoda 52–55). Ense taramanın karelerinden dokundu. **Bu çözüm 24 Aralık'ta kaldırıldı** (aşağıda): boynun önünü ve yanını da bozuyordu.

| | Yeni çekim: gösterilen → şimdi | İlk çekim: gösterilen → şimdi |
|---|---|---|
| Görüntüleyicide açık gri saçın payı (L* > 42), tepeden bakınca | %5–6 → %0 | %0 → %0 |
| Tepenin L*'ı (arka / ön yarı) | 32 / 15 → 23 / 18 | 23 / 7 → 21 / 8 |
| Tepede renk dalgalanması (L*; 3–6 / 6–12 / 12–24 mm) | 1,0 / 1,7 / 2,3 → 0,7 / 0,9 / 0,9 | 0,9 / 1,6 / 2,6 → 0,9 / 1,6 / 2,2 |
| Saçın kaba rengi, fotoğraflardan (ΔE) | 4,9 → 3,5 | 5,4 → 4,9 |
| Alında saçın yüksekliği, çizginin 3–5 mm içinde (mm) ve en dik eğim | 11,3 → 4,6; 59° → 45° | 6,6 → 2,1; 47° → 26° |
| Ense ortası, saç çizgisinin 0–3 / 3–6 / 6–10 mm altı (L*) | 41 / 44 / 47 → 52 / 53 / 55 | eski dolgu |
| Ensenin rengi, çekimin kendi fotoğraflarından (ΔE; dört açının ortancası) | 2,0 → 1,6 | 5,3 → 3,2 |
| Saç çizgisinin fotoğraftan sapması (mm) | 1,3 → 1,4 | 1,9 → 2,3 |
| Başın dış hattı (mm, 13 yön, aynı hizayla) | 2,25 → 2,61 | 3,01 → 3,31 |
| Süre, tek başına (sn) | 60,2 → 67,3 | 46,7 → 49,8 |

  - **Bedeli:** öndeki saç fotoğraflardakinden biraz daha basık (yeni çekimde saç çizgisinde 4,5 → 6,6 mm içeride) ve ilk çekimde saç çizgisi ~0,4 mm daha sapıyor. Siperlik görüntüsüne karşı seçildi.
  - **Yüz ve kulak:** kafanın vertex'leri birebir aynı (0,0 mm). Set B'de biçim ölçüleri, yüz dokusu, keskinlik ve kusur (0) aynı; yalnız boynun rengi değişti (yeni çekimde boyun ΔE 6,65 → 7,35, göreli ΔE 6,479 → 6,690; ilk çekimde 4,36 → 4,33 ve 5,151 → 4,562). Yeni çekimin boynu eski çekimin ışığındaki kontrol fotoğraflarıyla ölçülüyor; kendi fotoğraflarıyla ense daha iyi (tablo).
  - **Denendi, bırakıldı:** her fotoğrafa eşit pay (ön fotoğraf ×2) ilk çekimde kaba rengi bozdu (ΔE 5,4 → 9,2); dar ton alanı (10–20 mm) fotoğraftaki parlamayı saça taşıyıp lekeliyor; görüntüleyicide saça parlamasız malzeme (parlama saça yalnız ~3 L* ekliyor, dokunun kendi tonu ikisinin arasında; değiştirilmedi).
  - **Bulgu, modelin alnı:** iki çekimde de kaş kemeri taramanın derisinden 4,5–7 mm, alın 2–4 mm içeride (yan fotoğrafların silüeti kaş hizasında aynı şeyi söylüyor: 4–6 mm). Orada yüz noktası yok, biçim FLAME'in tahmini. Yüze dokunulmadı; ayrı bir iş ve Eren'in kararı.
- **Eren'in ikinci gözle kontrolü (24 Aralık; `eren_2/20261223-172006_sac-renk`):** "yine saçta renk farklılıkları var. bu sefer boyunda da bozulmalar çıktı."
  - **Boyun, önceki düzeltmenin hatası:** ense bölgesi başın ortasına göre "arka" diye seçilmişti; boyun başın ortasından geride durduğu için bölge boynun önünü ve yanını da kapsıyordu. Oraya videonun yama yama rengi ve tişörtün yakası basılmıştı (boynun altında L* 0–5'e inen lekeler). `scan/nape_texture.py` kaldırıldı. Ensedeki açık çizginin asıl sebebi başka yoldan çözüldü: başın arkasının dolgusu saç çizgisini tahmin ediyor ve 1 cm kadar aşağı iniyordu; çizgiyi artık taramadan alıyor (`hair_fill.fill_back_of_head(hairline=…)`, `HairMesh.distance_to_line`).
  - **Saçta iki sebep:** (1) fotoğrafın ışığı dokuda kalıyordu: önü siyah, arkası gri (tepede L* 14–27). Lekeler 3–24 mm ölçeğinde ölçülmüş, bu daha geniş fark ölçülmemişti. (2) Tellerin karşıtlığı kareden kareye değişiyordu (std 0,8–3,7): net görülen yer canlı, eğik görülen yer düz.
  - **Çözüm (`hair_texture.hair_target`, `even_detail`):** sık saçın hedefi her yerde saçın kök rengi; ışık yalnız orada ölçülüyor. Çizgiye yakın, arasından deri görünen saçta karelerin gördüğü renk, ışığı çıkarılarak kalıyor. Işıkla açıklanamayacak kadar büyük fark (kır, boyalı saç) olduğu gibi kalıyor. Görülmeyen yer, görülen saçın çizgiye aynı uzaklıktaki geçişini alıyor. Tellerin karşıtlığı her yerde aynı düzeye geliyor.

| | Yeni çekim: gösterilen → şimdi | İlk çekim: gösterilen → şimdi |
|---|---|---|
| Boyun, onaylı son modele göre renk farkı (ΔE; %90'lık / %99'luk) | 5,4 / 22,6 → 0,5 / 5,2 | 5,5 / 17,7 → 2,9 / 15,2 (onaylı model 22 Aralık'tan, kameraları eski) |
| Tepede saçın L*'ı (%5 / ortanca / %95) | 14 / 20 / 27 → 19 / 21 / 22 | 4 / 10 / 22 → 11 / 12 / 14 |
| Tepenin çevresi, önde ve arkada (L*, 60–75° halkası) | 14–16 ve 26–27 → 20–22 her yerde | 6–7 ve 22 → 12–18 |
| Sık saçın açıklığı, sekiz yönde ve tepede (L*; çizginin 20 mm'den içerisi) | 15–23 → 20–21 | 6–28 → 12–20 |
| Sık saçta ortanca renkten fark, %90'lık (ΔE; parantezde yalnız ton, a*b*) | 6,5 (2,4) → 3,0 (1,4) | 16,3 (3,8) → 11,3 (3,8) |
| Tellerin karşıtlığı, 0,15–1 mm (std; %5 / ortanca / %95) | 0,8 / 1,6 / 3,7 → 1,4 / 1,7 / 2,4 | 0,2 / 1,4 / 3,0 → 0,9 / 1,4 / 2,0 |
| Saçta dalgalanma, tarama kareleriyle aynı kameradan (L*; 3–6 / 6–12 / 12–24 / 24–48 mm); gerçek saç 1,3 / 2,0 / 2,5 / 2,7 ve 1,8 / 3,2 / 4,5 / 4,4 | 0,8 / 0,9 / 1,4 / 1,7 → 0,8 / 1,0 / 1,3 / 1,4 | 1,1 / 2,0 / 3,4 / 4,0 → 1,5 / 2,4 / 3,2 / 3,2 |
| Saçın kaba rengi, fotoğraflardan (ΔE) | 3,5 → 3,7 | 4,9 → 7,0 |
| Süre, komut satırında tek başına (sn) | 67,3 → 63,5 | 49,8 → 48,4 |
| Süre, uygulamaya yükleyince (sn; tek ölçüm) | 69,2 → 70,8 | ölçülmedi |

  - **Bedeli:** ilk çekimde saç fotoğraflardan daha uzak (ΔE 4,9 → 7,0): orada ışık çok yönlüydü (saç önden L* 10, yandan 27), model ikisinin arasında tek renk. Yanlardaki açık renk gerçek: kısa saçın arasından deri görünüyor (taramada da L* 35–40). Çizginin 2–16 mm içindeki geçiş taramayla uyuşuyor: yeni çekimde alın, şakaklar ve ensede en çok 4 L* fark; ilk çekimde en çok 3, az çekilen ensede 7.
  - **Yüz ve boyun:** kafanın vertex'leri birebir aynı (0,0 mm). Dışarıdan görünen yüz, onaylı `tek-komut` modeliyle aynı (ΔE > 3 olan yer %0,00); fark yalnız ağzın içindeki gizli yüzeyde. Set B (`tek-komut` → şimdi, gerçek kamera): burun profili 0,717 → 0,702 ve 0,814 → 0,825 mm, ±90° IoU 0,958 ve 0,948 → 0,956, yüz noktası 1,615 ve 1,612 mm, burun genişliği 0,57 ve 1,15 mm, ΔE 6,638 ve 5,453, göreli ΔE 6,515 → 6,478 ve 5,198 → 5,147, 0 kusur. Boyun düzelince aracın kamerasıyla ΔE de 7,353'ten 6,709'a döndü (`tek-komut`: 6,699). Yeni çekimde göreli ΔE aracın kamerasıyla 6,543 → 6,758 arttı, gerçek kamerayla azaldı.
  - **Denendi, bırakıldı:** saçın rengini her yerde saç–deri karışımından hesaplamak: alnın çizgisi soluklaşıyordu (çizginin 8 mm içinde L* 37; taramada 26, şimdi 30). Bitmiş modeli taramanın kareleriyle karşılaştırınca ortaya çıktı.
- **Model:** `eren_2/20261224-120152_sac-duz` ve `eren/20261224-120301_sac-duz`. Önceki hâlleri: `eren_2/20261223-161758_sac-kulak`, `eren_2/20261223-172006_sac-renk`. Eren gözle baktı ve onayladı (24 Aralık: "evet beğendim").

**24 Aralık, 3090: süre.** Eren: "gpu üstünden çalışmıyor mu 50 saniye fazla değil mi", "evet, süreyi kısalt". Ölçünce ekran kartının çoğunlukla işlemciyi beklediği görüldü: adımlar tek çekirdekte ve sırayla yürüyordu.
- **Kural:** model değişmeyecek. Her adım, onaylı iki modelin (`sac-duz`) dosyalarıyla bayt bayt karşılaştırıldı; aynı çıkmayan hızlandırma alınmadı.

| Uygulamaya yükleyince (sn; eski ve yeni kod aynı gün, art arda) | Önce | Şimdi |
|---|---|---|
| Yeni çekim, taranmış video | 67,0 (sabah 70,8) | 27,5–29,1 |
| — kareler / oturtma ve saç / doku / dosyalar | 9,2 / 22,1 / 33,1 / 0,8 | 0,2 / 10,4 / 15,3 / 0,8 |
| İlk çekim, taranmış video | 49,7 | 26,5 |
| Yeni çekim, taraması olmayan video | 33,1 | 24,3–25,7 |
| Yeni çekim, videosuz | 20,3 | 13,0 |

  Dört yüklemenin dördünde de eski ve yeni kodun GLB'si bayt bayt aynı.
- **Bir kez hesaplanıp saklananlar (`scan/cache.py`):** nokta başına saç oyu yalnız taramaya, videodan seçilen kareler yalnız videoya bağlı. `make scan` ikisini de sonunda yazıyor; eski taramada ilk model yazıyor ve bir kez ~17 sn uzun sürüyor (44,8 sn). Kaynak dosya değişirse ya da kopya bozuksa yeniden hesaplanıyor. Kopya kişisel veridir, taramanın klasöründe durur.
- **Yan yana yürüyenler:** saç yüzeyinin sadeleşmesi ayrı süreçte (`scan/simplify.py`; Open3D o sırada Python'u kilitliyordu), yanında kulaklar oturuyor. Maskeler, profil silüetleri ve büyük fotoğraflar saç kurulurken hazırlanıyor. Saçın dokusu kafanınkiyle birlikte başlıyor, yalnız son kısmı onu bekliyor.
- **Çekirdeklere bölünenler (`pipeline/parallel.py`):** texel başına hesaplar 8 iş parçacığında; satırlar bağımsız olduğu için sonuç aynı, hız 3–7 kat.
- **Bellek (RAM):** videosuz işte 6,8 → 7,3 GB, taranmış videoyla 9,2 → 11–12 GB; ekran kartında 2,6 → 3,4 GB (videosuz). Uygulama işleri sırayla çalıştırdığı için iki iş üst üste binmez.
- **Denendi, bırakıldı:** daha hızlı kurulan (dengesiz) arama ağacı: UV dikişinde üst üste düşen noktalarda başka komşuyu seçiyor, ilk çekimde 10 milyon texel'in 2'si değişiyordu.
- **Kalan:** en uzun parça kafanın dokusu (12 sn) ve taramasız videonun çözülmesi (8,6 sn, işlemcide).
- **Eren'in onayı (24 Aralık):** "evet, commit edip main'e push et".

**Sırada:**
- Tarama tek komutta: ✔ 23 Aralık (`make scan KISI=<kisi>`; Durum, 23 Aralık), Eren onayladı. Uygulama taramayı yüklenen videodan tanıyor: ✔ 23 Aralık. Sıradaki sınav ikinci kişinin videosu (aşağıda); uygulamanın taramayı kendisinin başlatması 2.10.
- İkinci kişi (yazılı onayla): sistemin hiçbir ayarı değiştirilmeden ölçülmesi. Genelleme ancak böyle görülür.
- Doku, yüz: dikiş düzleme burundan bütün yüze genişledi, Eren onayladı (Durum, 22 Aralık: yüz dokusu). Kulakta aynı yöntem kötüleştirmişti; kulağın biçimi ve dokusu 23 Aralık'ta taramadan geldi (Durum, 23 Aralık: saç ve kulak).
- Süre: ✔ 24 Aralık, uygulamada 67–71 → 28–29 sn, model bayt bayt aynı, Eren onayladı (Durum, 24 Aralık: süre).
- Alın ve kaş (Eren'in kararı): modelin kaş kemeri taramanın derisinden 4,5–7 mm, alnı 2–4 mm içeride (Durum, 23 Aralık: saç ve kulak). Düzeltmek yüzün biçimini değiştirir; burun kökü ve göz kapakları kilitli kalmalı.
- Faz 2 kapısı Eren'in kararı: burun profili gerçek kamerayla 0,73–0,81 mm (≤ 1 tutuyor), aracın kamerasıyla 1,13–1,21 mm (tutmuyor). Tarama kaydı geri alındı (yukarıda). Burun profili ve çene taramadan güvenilir gelmedi; Yol 2'nin kalan parçaları (2.1–2.6 ve saç katmanı, 2.8) duruyor.
- Yeniden çekim (B): ✔ 22 Aralık (`data/capture/eren_2/A`: 5 fotoğraf ve 1 video; Durum, 22 Aralık: ikinci çekim). Kontrol fotoğrafı (Set B) yok: bu çekimde saç ve renk sayıyla ölçülemiyor. Ağız köşesi (2.7c) için veri artık var, henüz kullanılmadı.
- Ölçüm kararı (Eren): ±90° IoU'ya saç girsin mi? Plan hedefi saç mesh'iyle ≥ 0,97 (§2.2). Şu an fotoğrafın saç pikselleri dışarıda ve ölçüm yalnız `head` düğümünü okuyor; saç katmanı 22 Aralık'ta geri geldi.
- Faz 2'ye taşınanlar (A5 ≥ 3 artık Faz 2 kapısında):
  - Kulak: FLAME kulağı gerçek kulağa oturmuyor; iki açı kulağı farklı yere yapıştırıyor (1.7). Tarama verilince kulağın yeri artık taramadan geliyor (22 Aralık, `ear_shift`; ΔE 8,31 → 7,38); biçimi o gün hâlâ FLAME'indi. ✔ 23 Aralık: biçimi ve dokusu da taramadan (`scan/ears.py`, `scan/ear_texture.py`); Eren onayladı (24 Aralık).
  - Saç hacmi: saç katmanı (2.8; 22 Aralık'ta geri geldi, Eren onayladı; dokusu ve çizgisi 23–24 Aralık'ta). ✔ Tepe, kafa arkası, ense ve boyun: Eren gözle baktı ve onayladı (24 Aralık).
- Faz 3'e taşınanlar:
  - Burun deliği (1.6): delik önden ve alttan büyük (alan oranı 1,60 / 1,35) ve fotoğraftan ~1,7 mm kayık. Sebep FLAME çukurunun şekli; tek eşik bütün açıları dengeliyor. Kalıcı çözüm deliğin şeklini ve yerini geometride fotoğrafa oturtmak.
  - Göz (1.8): kalan ~1,9 mm dış kayma (bir kısmı görünüm başına kaymalarda) ve 45°'den bakış yönü (iris ön fotoğraftan). Video karelerine göz açıklığı maskesi Set B'de nötrdü (göreli ΔE 5,38, keskinlik 0,89–0,90); gözle bakılırsa yeniden değerlendirilir.
  - Renk: son hedef ≤ 3. Kalan fark iki çekimin ışık farkı ve bölgesel (ışığın yönü); dokudan ışığı ayırmak gerekir.
- Ölçüm notları:
  - Set B'nin ±90° kameraları ~12° yanlış (22 Aralık): silüete dayanan ölçüler (burun profili, çene, arka orta) gerçek kamerayla da verilir. Gerçek kamera, kontrol fotoğrafı taramanın içine yerleştirilerek bulunur; yalnız aynı çekimin taraması varsa olur.
  - Set B kamerası gömmeye bağlı (1.8). Burun genişliği kamera ölçeğine çok duyarlı; aynı model iki tanımda 0,70 ve 2,16 mm ölçüldü. PnP'yi sağlam (Huber) kurmak ya da ölçeği göz dışı noktalarla sabitlemek denenebilir.
  - Profil kontur hizası göz bölgesine duyarlı (1.1'de `right90` 1. kare). Hizadan göz bölgesi çıkarılabilir.
  - Çene ölçüsü burna bağlı (çene–burun açısı). Çeneyi tek başına ölçmek için çeneyi kullanmayan bir hiza gerekir (alın, göz, kulak).
  - Ana ölçülerin profil hizası çene altını kullanıyor; ölçeği aynı pozun karelerinde 0,99–1,08 oynuyor ve burun konturu onu izliyor (Durum, 15 Aralık: çene ve burun). Çene altısız hiza profil biçiminde kullanılıyor; ana ölçüye alınmadı (v1.1 1,23 → 2,30 mm, gözle doğrulanmadı). Orada da kayıtlı modelde ölçek 1,01–1,05 oynuyor; ölçeği PnP'den sabitlemek denenebilir.
- Set A'nın iki profili koyu arka planla yeniden çekilirse silüetli burun ince ayarı yeniden denenir (Durum, 9 Aralık).

**Başlangıçtaki repo durumu (8 Aralık):**
- `main` = `4f09ab6`, hackathonun dondurma durumu.
- `../3d-model-hackathon-doku` worktree'sinde (`feat/texture-kalite`) commit edilmemiş doku düzeltmeleri var.
- PR #68 (burun ofseti sol-sağ simetrik) açık.
- Çalışma ağacında 5 dosyada commit edilmemiş değişiklik var: R1 süreleri, "YOLO-pose zorunlu" notu ve Windows cp1254 düzeltmesi. Bu iş `docs/infra-rapor-r1-sureler` dalında başlamıştı.

## 1. Neden bu plan

Hackathon sonrası incelemenin (8 Aralık) özeti:

- **Benzerliği hiç ölçmedik.** Jüri benzerliği göz kararıyla puanladı: A kriteri 135 puanın 40'ı. İlerlemeyi ise birleşen özellik sayısı, süre ve `status: done` ile ölçtük.
- **Gerçek bir yüzle üretilen modele ilk kez 6 Aralık 06:00'da bakıldı ve model kötüydü:**
  - Ton eşlemesiz HDR video alında ve göz çevresinde bir blok bıraktı.
  - Kıyafet maskesi yüzünden boyna tişört boyandı.
  - Birbirine tam oturmayan 8–12 görünümün ortalaması dokuyu bulanıklaştırdı.
  - Göz kapağı boşluğu irisin üstünde beyaz bir bant bıraktı.
  - Burun ince ayarında simetri yoktu; nasion 11,2 mm yana kaydı.
- **Yedek yollar sessizdi.** FLAME yoksa elipsoit kafa çıkıyor, YOLO-pose yoksa profiller sessizce düşüyordu. Kullanıcıya dönen tek uyarı `FACE_NOT_FOUND` idi.
- **Yöntem hız bonusu için seçildi:** seyrek yüz noktaları ve FLAME. Yalnız 3 fotoğrafla burun kamburu kişiye özgü çıkmıyor (r ≤ 0,15, PR #65).
- **Düzeltmeler main'e girmedi.** Worktree'deki doku işi ve #68 yazılmıştı ama birleştirilmedi.

Bu planın üç ilkesi:

1. **Önce ölç.** Değerlendirme altyapısı ilk iştir. Her değişiklik, girdiye hiç girmeyen fotoğraflarda (Set B) ölçülür.
2. **Geometriyi ölçümden al.** Burun ve kafa şekli bir önselden değil, videodan elde edilen taramadan gelir.
3. **Topolojiyi koru.** Düzenlenebilir kafa FLAME 2023 olarak kalır (5023 vertex). Böylece 12 araç, ölçümler, `shared/flame_regions.json`, fark haritası, karşılaştırma ve dışa aktarma değişmeden çalışır.

## 2. Hedef ve başarı ölçütü

**Hedef:** kişiyi tanıyan biri, modeli ve fotoğrafı aynı açıdan yan yana gördüğünde onu ilk bakışta tanır. Burun da profilden ve önden fotoğrafla örtüşür.

### 2.1 İnsan puan kartı (asıl ölçüt)

- **Maddeler:** jürinin maddeleri kullanılır, her biri 0–4 arası puanlanır.
  - A1: tanınırlık
  - A2: ten dokusu
  - A3: profilde burun (±90°)
  - A4: önden ve alttan burun
  - A5: bütünlük
- **Nasıl bakılır:** model, Set B fotoğraflarıyla (§3) aynı açılardan, bindirme aracıyla yan yana görülür.
- **Kim puanlar:** en az iki kişi. Biri Eren dışında, kişiyi tanıyan biri olmalı; Eren'in puanı tek başına yetmez.
- **Şablon:** `docs/sonuclar/puan_karti.md` (8 Aralık'ta yazıldı).

### 2.2 Sayısal ölçüler

Bu ölçüler yalnız Set B'de alınır. Set B hiçbir zaman oturtmaya ya da dokuya girmez.

| Ölçü | Madde | Başlangıç (8 Aralık) | Hedef |
|---|---|---|---|
| Burun bölgesinde profil kontur hatası (mm) | A3 | 4,42 (bantta en büyük 8,77) | ≤ 1,0; Faz 1 çıkışı ≤ 3,0 |
| ±90° silüet örtüşmesi (IoU) | A3, A1 | 0,854 | ≥ 0,93; saç mesh'iyle (Faz 2) ≥ 0,97 |
| Önden ve alttan burun genişliği hatası (mm) | A4 | 0,28 | ≤ 0,5 |
| Önden ve alttan kanat konumu hatası (mm) | A4 | 0,67 | ≤ 0,5 |
| Alttan burun deliği şekli ve rengi | A4 | ölçülmüyor | Faz 1'de tanımlanır (1.3) |
| Bölge bölge renk farkı ΔE2000 (alın, yanak, burun, dudak, göz çevresi, kulak, boyun) | A2 | medyan 4,62 (alın 2,3 … kulak 6,2) | medyan ≤ 3; Faz 1 çıkışı ≤ 5,72 (gerçek Set B'ye göre, 10 Aralık) |
| Keskinlik oranı (model / fotoğraf) | A2 | 0,80 | ≥ 0,9 |
| Yüz noktası hatası, Set B'nin MediaPipe görünümleri (mm) | A1 | 1,81 | ≤ 1,5 |
| Burun sırtının yanal sapması, gerçek burna göre (mm) | A4, A5 | 0,23 | ≤ 0,5 |
| Ters üçgen, delik, sivri çıkıntı sayısı | A5 | 28 sivri (burun 15, dudak 10) | 0 |

- **Hedefler (8 Aralık'ta başlangıç ölçümüne göre güncellendi):**
  - Profil konturu ve renkte son hedef korundu; Faz 1 için ara hedef kondu.
  - IoU, saçsız modelde ve yükseklik açısına duyarlı olduğu için 0,93'e çekildi.
  - Zaten tutan önden ölçüler geriye gitmesin diye 0,5'e sıkılaştırıldı.
  - Puan kartında A4 0,5 çıktı ("burun delikleri yanlış") ama önden ölçüler hedefin içindeydi. Bu yüzden A4'e burun deliği ölçüsü eklenecek.
  - Hedefler `backend/app/eval/likeness.py → TARGETS` ile aynı tutulur.
- **Kural:** bir değişiklik Set B'de bir ölçüyü belirgin biçimde kötüleştiriyorsa, ne kadar doğru görünürse görünsün geri alınır.
- **İsteğe bağlı referans:** buluta yüklemeden, cihaz üzerinde çalışan bir uygulamayla iPhone'un ön (TrueDepth) kamerasından yüz taraması alınabilirse burun bölgesinin mm hatası (RMS) da ölçülür.

## 3. Çekim protokolü

Video ve ±90° fotoğraflar artık zorunlu girdi. En yüksek benzerlik için ikisi birden çekilir.

**Kişiler:**
- Eren.
- İsteğe bağlı 1–2 gönüllü, yazılı onayla.
- Portföyde yalnız Eren'in yüzü görünür.

**Ortam:**
- Eşit ve yumuşak ışık: pencereye dönük ya da iki yandan aydınlatma; flaş yok.
- Sade ve tenden belirgin biçimde koyu arka plan, gözlük yok. Beyaz duvar olmaz: 8 Aralık Set A profillerinde burun sırtı arka planla aynı tondaydı ve segmentasyon sırtı 3–5 mm kesti (9 Aralık ölçümü, Durum).
- Nötr ifade, ağız kapalı.
- Saç her zamanki gibi; alın mümkünse açık.

**Telefon:**
- HDR video kapalı (SDR), 4K 30 fps.
- Pozlama ve odak kilitli (AE/AF kilidi).
- 1× lens.

**Set A: girdi**
1. **Beş fotoğraf:** ön, sağ 45°, sol 45°, sağ 90°, sol 90°.
   - Kamera göz hizasında ve ~1 m uzakta; yüz kadrajın ~%40'ını kaplar.
2. **Video (asıl girdi):**
   - Kişi sandalyede **hareketsiz** oturur ve bakışını sabit bir noktaya diker.
   - Çekimi başka biri yapar, çok yavaş dolaşır; başın tamamı hep kadrajdadır. Tek parça, ~2 dakika (22 Aralık'ta değişti; önceki tanım yalnız ön yarım turdu ve başın arkası taranmıyordu):
     1. göz hizasında tam tur,
     2. ~45° yukarıdan tam tur (tepe),
     3. ağız hizasında, kulaktan kulağa yarım tur (ağız köşesi, çene altı).
   - Başın arkasından geçerken en yavaş: orada yalnız saç var, art arda kareler en zor orada eşleşiyor.
   - **Yardımcı yoksa:** kişi döner sandalyede yavaşça döner, telefon sehpada sabit durur. Işık tutarlılığı daha kötüdür; yalnız yedek olarak kullanılır.

**Set B: değerlendirme (hiçbir zaman girdi olmaz)**
- Aynı beş açının ikinci fotoğrafları, açı başına 3 kare. Ölçüm her açıda karelerin ortalamasını alır; tek karede profil konturu kareden kareye ~0,4 mm oynuyordu (9 Aralık).
- Bir alttan çekim (A4 için) ve bir ~30° yukarıdan çekim.
- Set A'dan birkaç dakika sonra, aynı ortamda çekilir.

**Klasör:** `data/capture/<kisi>/A/` ve `data/capture/<kisi>/B/`. `data/` git'in yok saydığı klasörlerdendir. Dosya adları: `front`, `right45`, `left45`, `right90`, `left90`, `video`; Set B'nin ek çekimleri `below` (alttan) ve `above` (~30° yukarıdan). Bir açının ek kareleri `<açı>_2`, `<açı>_3` (ör. `right90_2.heic`). Uzantı olduğu gibi kalır.

## 4. Mimari

```
Video + 5 foto ─┬─ Yol 2 (asıl): kare seçimi → maskeler → COLMAP pozları → yoğun yüzey (COLMAP MVS ya da 2DGS)
                │                 → FLAME kaydı (5023 vertex + ofset) → saç mesh'i → doku (4096) → normal haritası
                └─ Yol 1 (yedek): MediaPipe + FLAME oturtma + burun ince ayarı → doku
```

- **Yollar:** Yol 2 video varken çalışır. Başarısız olursa Yol 1'e düşer ve **görünür bir uyarı** verir.
- **Çıktı GLB:**
  - `head` düğümü: FLAME topolojisi, düzenlenebilir.
  - `hair` düğümü: taramadan gelir, düzenlenmez.
  - Doku ve normal haritası.
- **Makineler:** ağır kısım (yoğun yüzey) 3090'da çalışır ve dakikalar sürer. Kayıt, doku ve arayüz Mac'te de çalışır.
- **Neden Gaussian ya da sinirsel avatar değil:** 12 araç düzenlenebilir bir mesh istiyor. Gaussian görünüm Faz 6'da deney olarak denenir.

## 5. Fazlar

Her fazın sonunda yapılacaklar:
- main'e push edilir ve etiket atılır.
- Durum bölümü ve `docs/sonuclar/` güncellenir.

Bir faz, çıkış kapısındaki sayılar ve puan kartı yazılmadan bitmiş sayılmaz.

### Faz 0: Toparlama ve ölçüm altyapısı [Mac, 2–3 gün]

Amaç: hackathondan kalanları toparlamak, her değişikliği ölçebilen altyapıyı kurmak ve başlangıç çizgisini çekmek.

- [x] 0.1 Hackathon durumunu etiketle: `v1.0.0-hackathon` → `4f09ab6`. Portföydeki "önce" bu olacak.
  - ✔ 8 Aralık: açıklamalı etiket atıldı; origin'e main'le birlikte gönderilir.
- [x] 0.2 Bekleyenleri bitir:
  - Çalışma ağacındaki 5 dosyayı main'de commit et. cp1254 düzeltmesi Windows'ta gerekir; rapor rakamları tarihçe olarak kalır.
  - `feat/texture-kalite` worktree'sini gözden geçir ve testleri çalıştır. Worktree'de commit et, main'de `git merge feat/texture-kalite` ile birleştir.
  - PR #68'in dalını (`fix/fitting-burun-simetri`) main'de `git merge` ile birleştir, test et ve push et. GitHub PR'ı kendiliğinden birleşmiş sayar.
  - ✔ 8 Aralık: hackathonun 17 tanı betiği geçici klasörden `scripts/arsiv/`'e alındı. Sabit yolları ve içerikleri `scripts/arsiv/README.md`'de.
  - Ardından eski geçici klasördeki (`/private/tmp/claude-501/s/505830042782/scratchpad/`) `fit_cache.pkl`'yi ve log'ları sil; yüz verisinden türetilmişlerdir.
  - ✔ 8 Aralık:
    - 5 dosya: `4887f68` (cp1254) ve `a6bbd79` (R1 süreleri, YOLO-pose notu).
    - Doku: `fd5d57a` worktree'de commit edildi, `0c2036a` ile birleşti. Testler geçti; Set B olmadığından benzerlik farkı ölçülmedi.
    - PR #68: `566c759` ile birleşti (ofset sol-sağ simetrik).
    - Geçici klasörden `fit_cache.pkl` ve bütün log'lar silindi; yalnız `scripts/arsiv/`'deki betiklerin kopyaları kaldı.
- [x] 0.3 CLAUDE.md tek kişilik portföy projesine uyarlandı (8 Aralık).
  - İş doğrudan main'de yapılır; dal ve PR yok.
  - Sahiplik tablosu, dondurma saatleri ve dört kişilik merge kuralları kalktı. §3 (kişisel veri) aynen kaldı.
  - Oturum kancası (`scripts/git_guard.sh`) da buna göre uyarıyor.
- [x] 0.4 Yedek yolları görünür yap:
  - `/api/health` şunları listelesin: FLAME, YOLO-pose, YOLO-seg, ultralytics, cihaz (cuda/mps/cpu).
  - Her yedek yol işe `_warn` ile uyarı eklesin. Bugün `_warn` yalnız `FACE_NOT_FOUND` için çağrılıyor. Eklenecek durumlar:
    - FLAME yok
    - profil düştü
    - hiza tutmadı
    - ince ayar reddedildi
    - segmentasyon yok
    - doku yedeğe düştü
    - video okunamadı
  - Arayüz yer tutucu kafada ve düşen profilde görünür bir uyarı göstersin; metinler `tr.ts`'e eklenir.
  - `make doctor` hedefi yaz: varlıkları, paketleri ve cihazı denetler; bir şey eksikse kırmızı yazar ve sıfır olmayan kodla çıkar.
  - ✔ 8 Aralık:
    - `/api/health → components`: pipeline, flame, mediapipe, ultralytics, yolo_pose, yolo_seg (`backend/app/core/components.py`). Cihaz zaten `device` alanındaydı. Eksik bileşende arayüz başlığında turuncu uyarı çıkar.
    - 10 yeni uyarı kodu (`errors.py → JOB_ONLY_CODES`, tablo `docs/api.md`'de):
      - FLAME yok → `PLACEHOLDER_HEAD`.
      - Bulgu: hiçbir görünümde PnP tutmazsa `fit_multiview` ortalama FLAME döndürüyordu ve topoloji yine FLAME2023 diyordu. Artık `AVERAGE_FACE` verir.
      - Profil düştü → `PROFILE_DROPPED`, `OBLIQUE_DROPPED`.
      - Hiza tutmadı → `PROFILE_MISALIGNED`.
      - İnce ayar reddedildi → `NOSE_REFINE_REJECTED`.
      - Segmentasyon yok → `SEGMENTATION_MISSING`.
      - Doku yedeğe düştü → `TEXTURE_FALLBACK`. Bir iç adım atlandıysa `TEXTURE_DEGRADED`.
      - Video okunamadı ya da kullanılmadı → `VIDEO_NOT_USED`.
    - Arayüzde `PLACEHOLDER_HEAD` ve `AVERAGE_FACE` modelin üstünde kırmızı "Bu model kişiye özgü değil" kutusunda çıkar. Ötekiler "Uyarılar" kutusunda.
    - `make doctor`: FLAME ve MediaPipe'ı gerçekten yükler; cihazı, kalite ayarlarını ve git kancalarını denetler. Mac'te yeşil. `HAFIF=1` model yüklemez.
- [x] 0.5 Değerlendirme betiği: `scripts/eval_likeness.py` ve `make eval KISI=<kisi>`.
  - **Girdi:** iş çıktısı (`model.glb`, `metadata.json`) ve `data/capture/<kisi>/B/`.
  - **Set B kameraları:** modelden değil, fotoğraftan bulunur. Fotoğraftaki yüz noktaları, modelin noktalarına PnP ile eşlenir. Böylece akış kendi kendini notlamaz.
  - **Çıktı:** yalnız sayı (JSON), §2.2'deki ölçüler; görüntü yazılmaz.
  - **Tutarlılık:** aynı girdide iki çalıştırma aynı sayıları vermeli.
  - ✔ 8 Aralık:
    - Ölçüm `backend/app/eval/` altında, kullanım ve ölçü tanımları `docs/sonuclar/README.md`'de.
    - Akış Set A'yı arayüz gibi işler (tarayıcı küçültmesi, süreç içi orkestratör); `MODEL=` ile var olan bir iş ölçülür.
    - PnP burnun şekil noktalarını kullanmaz; ±90°'de kamera ayrıca burunsuz ön kontura hizalanır.
    - Mesh kusurları, modele yeniden oturtulan FLAME'e göre bulunur: şablonla doğrudan kıyas kulak, kapak ve dudak kıvrımlarında sahte kusur sayıyordu.
    - Sentetik Set B (FLAME çizimi) testlerinde aynı model 0 hata verir ve iki çalıştırma aynı JSON'u üretir. 2 mm'lik burun ucu hatası profil konturunda görünür, kamera bundan etkilenmez.
    - Gerçek fotoğrafla henüz denenmedi (Set B yok). İlk gerçek ölçümde kamera açılarına ve `pnp_points` değerine bakılmalı.
- [x] 0.6 Çekim: Eren için Set A ve Set B (§3).
  - ✔ 8 Aralık: Set A (5 foto + video), Set B (7 foto).
  - Ölçülen açılar: Set A'nın 45°'leri ~31°; Set B'de sağ 45° 35°, sol 45° 21°; profiller ~±87–92°.
  - Ön kamera baş hattının ~16° altında. Sonraki çekimde yere 45° ve 90° bantları konulsun; telefon göz hizasında, çene yere paralel olsun.
- [x] 0.7 Başlangıç ölçümü: 0.2'den sonraki main ile `make eval` çalıştır ve puan kartını doldur. Sonuçlar yalnız sayı olarak `docs/sonuclar/` altına yazılır.
  - ✔ 8 Aralık: `make eval KISI=eren KAYDET=1` (`v1.0.0-hackathon-13-gab3b186`) ve iki puanlayıcılı puan kartı (Eren ve tanıyan bir kişi).
  - İlk çalıştırmada profil kamerası YOLO'nun burun noktalarıyla kuruluyordu ve burun hatası kameraya sızıyordu; düzeltildi (`ab3b186`).
  - Akış ve ölçüm birlikte belirlenimci: Set A'dan baştan çalıştırma aynı sayıları verdi.

**Çıkış kapısı:**
- `make doctor` yeşil.
- Başlangıç sayıları ve puan kartı kayıtlı.
- §2.2'deki hedefler bu sayılara göre güncellenmiş.

### Faz 1: Kalıcı kazançlar ve güvenlik ağı [Mac → 3090, 3–5 gün]

Amaç: Yol 2'ye de taşınacak iyileştirmeleri yapmak ve Yol 2 başarısız olursa gösterilebilecek bir `v1.1` çıkarmak.

- [x] 1.1 Gözler (9 Aralık; kapak açıklığı farkı 2,97 → 0,57 mm, yüz noktası 1,82 → 1,63 mm; gözle kontrol: Eren, 9 Aralık, gözler düzelmiş):
  - Not (1.8): bu sayılar yanlış göz gömmesiyle ölçüldü. Kapak inişinin çoğu gömme hatasındandı; gömme v4 ile iniş 0,1–0,7 mm.
  - Göz küresinin yönü MediaPipe iris noktalarından gelsin. Bırakıldı: FLAME göz küresi tam küre (0,26 mm içinde); döndürmek yüzeyi değiştirmez.
  - ✔ Göz kapağı açıklığı ifade bileşenleriyle fotoğrafa uyduruluyor (`fitting/eyelids.py`; yöntem ve sayılar Durum'da).
  - Kapak dışında kalan göz küresinin kapak rengini alması 0.2'de worktree ile geldi.
- [x] 1.2 Doku kaynağı (9 Aralık; keskinlik 0,80 → 0,86, ΔE 4,25 → 4,28):
  - Fotoğraflar 1600 px yerine tam çözünürlükten (≥3000 px) okunsun; atlas 4096 olsun.
  - Kulak arkası ve ense, sentetik saç deseni yerine en yakın gerçek saç piksellerinden doldurulsun.
  - ✔ 8 Aralık, 1. adım (tam çözünürlük, atlas 4096):
    - Atlas 3072 → 4096 (`texture_size`). Renk kaynağı en çok atlas kenarı kadar açılıyor (`TEXTURE_SOURCE_PX_PER_TEXEL` 0,78 → 1,0). 12 MP'lik fotoğraf (4032 px) artık 2400 px'e inmeden okunuyor.
    - Arayüz yüklemede 2048 yerine 4096'ya küçültüyor (`MAX_UPLOAD_SIDE`).
    - Geometri aşamaları ve ölçüm 1600 px'te kaldı (`io.LONG_EDGE`).
    - Set B'de keskinlik (önce → sonra): toplam 0,80 → 0,86.
      - Ön 0,88 → 0,94; sağ 45° 0,80 → 0,86; sol 45° 0,99 → 1,05.
      - Sağ 90° 0,94 → 0,99; sol 90° 0,71 → 0,75; alt 0,69 → 0,75; üst 0,71 → 0,76.
    - Set B'de ΔE (önce → sonra): 4,25 → 4,28. Bölge bölge alın 2,24 → 2,34, yanak 3,68 → 3,61, boyun 4,25 → 4,16.
    - Geometri ölçüleri değişmedi.
  - ✔ 9 Aralık, 2. adım (kafa arkası gerçek saç ve deriden, `texture/hair_fill.py`):
    - Görülmeyen kafa arkası, ense ve tepe artık görülen texel'lerden doluyor.
      - Kaba renk ve saç çizgisi: FLAME mesh'inde harmonik (Laplace) dolgu. Saç çizgisi, görülen saç çizgisinin devamı.
      - İnce ayrıntı (saç teli): en yakın görülen texel'in teğet düzleminde aynalanan gerçek texel'lerden.
      - Saç ya da deri sınıfı segmentasyonun saç maskesinden gelir.
    - Hata olursa eski sentetik desene düşülüyor ve `TEXTURE_DEGRADED` uyarısı çıkıyor.
    - Set A'da ensenin %62'si, kafa arkasının %40'ı ve tepenin %35'i bu dolguyla geliyor. Önceden bu bölge sentetik desen ve push-pull ile doluyordu.
    - Set B değişmedi (ΔE 4,275, keskinlik 0,860), çünkü bu bölgeler ölçüye girmiyor. Gözle kontrol ve A2 puanı gerekiyor.
  - Süre ve bellek (M1, 8 GB; `make eval` içindeki akış):
    - Doku 38 → 73 sn, akış 52 → 88 sn.
    - Tepe bellek 1,7 → 2,5 GB, GLB 1,05 → 1,66 MB.
    - Kafa arkası dolgusu 13,5 sn sürüyor.
  - Denenip alınmayanlar (9 Aralık):
    - Kaynak çözünürlüğü Set B'ye bakılarak seçildi; veri tek kişiye ait, aşırı uyum riski var. Atlas 4096 ve 3200 px kaynakla keskinlik 0,850, ΔE 4,271 oldu; tam çözünürlükte 0,860 ve 4,275.
    - Atlas 4096'da 5 seviyeli çok bantlı harmanlama (6 yerine; 3072'deki bant genişliği): keskinlik 0,852, ΔE 4,284.
    - Dolguda en yakın komşuyu bütün görülen texel'lerde aramak: aynı sonuç, ama 149 sn.
      - Arama artık yalnız sınır texel'lerinde. 3 milyon hedefin hepsinde tam aramayla aynı texel'i buldu.
      - Ayna noktası önce yüzeye izdüşürülüyor. Böylece dolgu 13,5 sn sürüyor.
  - Kapı: ΔE ≤ 4 tutmadı (4,28). Fark çözünürlükten değil, ışık ve pozlamadan geliyor.
    - Profillerde model fotoğraftan koyu: dudak −17/−19 L*, göz çevresi −15/−10 L*, burun −10/−7 L*.
    - Aday kollar: renk eşitleme (`texture_equalize`), video ağırlığı (`VIDEO_VIEW_WEIGHT`), videonun tam çözünürlüklü kareleri. 9 Aralık (1.7): eşitleme kötüleştirdi; video ağırlığı 0,3 → 0,15 alındı (keskinlik 0,82 → 0,89).
- [x] 1.3 Yol 1'de burun (8 Aralık; profil burun konturu 4,42 → 1,69 mm):
  - 0.2'de worktree ile gelen dönmeli profil hizası (`profile_align.register_profile`) bugün yalnız dokuda kullanılıyor; burun ince ayarına da bağlansın.
  - Hiza tutmazsa silüet kullanılmasın ve uyarı verilsin.
  - Mutlak bir kontur hatası sınırı konsun.
  - Profil kamerası oturtmada ön görünümle aynı ağırlığı almasın; çapraz kalibre gömme kullanılsın.
  - YOLO-pose profil kamerası burun noktalarıyla kurulmasın (eval'de olduğu gibi yalnız nasion, subnasale, göz ve ağız köşesi, çene ucu). 8 Aralık ilk ölçümü: akışın ince ayar hizası iki profilde de tutmadı (artık 26 ve 32 px), ince ayar hizasız YOLO kamerasıyla sürdü; eval'de burunsuz kontura uymak için 6–13° dönme ve ~%8 ölçek gerekti.
  - ✔ 8 Aralık, 1. adım (ince ayarın profil kamerası):
    - YOLO-pose ya da tahmini profil kamerası `register_profile` ile burunsuz ön kontura hizalanıyor (dönme + ölçek + öteleme). Hiza tutmazsa silüet kullanılmıyor ve `PROFILE_MISALIGNED` uyarısı çıkıyor. Eski benzerlik hizası (yalnız ölçek + öteleme) ve YOLO bekçisi kaldırıldı.
    - Silüet hizalı kamerayla, YOLO burun noktaları oturtmanın kendi kamerasıyla kullanılıyor; iki kamera ~5 mm uyuşmuyor. Üç varyant denendi (tek kamera, YOLO'suz, her ipucu kendi kamerası); en dengelisi sonuncusu.
    - Set B (önce → sonra): profil burun konturu 4,42 → 1,58 mm (bantta en büyük 8,77 → 4,76), IoU 0,854 → 0,886, ΔE 4,62 → 4,47, yüz noktası 1,81 → 1,53 mm, kusur 28 → 28.
    - Bedel: burun genişliği 0,28 → 0,51 mm, kanat konumu 0,67 → 0,85 mm, sırt sapması 0,23 → 0,27 mm.
  - ✔ 8 Aralık, 2. adım (ince ayar ofsetinin düzleştirilmesi):
    - Optimizasyondan sonra ofset alanı burun zarfında 3 tur düzleştiriliyor (simetri korunur). Silüet terimi her bantta tek vertex çektiği için ofsette tek vertex'lik iğneler kalıyordu.
    - Set B (önce → sonra): sivri çıkıntı 28 → 8, kanat konumu 0,85 → 0,65 mm, ΔE 4,47 → 4,25, yüz noktası 1,53 → 1,45 mm. Bedel: profil burun konturu 1,58 → 1,69 mm.
  - Denenip alınmayanlar (8 Aralık, Set B):
    - Oturtmada YOLO profil kamerasını burun noktalarından ayırmak (burunsuz PnP, kameraya burundan gradyan yok): kötü. Burun genişliği 0,51 → 0,98 mm, sırt sapması 0,27 → 0,82 mm oldu; YOLO burun noktaları şekli tek başına sürecek kadar güvenilir değil.
    - YOLO profil görünüm ağırlığını 0,5'e indirmek: nötr, renk 4,47 → 4,65.
    - İnce ayarda daha güçlü Laplace (125 → 400): her ölçüde kötü.
    - Çapraz kalibre gömme: YOLO noktalarının hangi gömmeye uyduğuna dair kanıt yok, denenmedi.
  - Mutlak kontur sınırı konmadı. Yeni hizanın artık sınırı (≤ 8 px) ve göreli kötüleşme denetimi (> 0,5 mm) bozuk silüeti zaten eliyor; mutlak bir sınır büyük burunlu birinde tam gereken silüeti atardı.
  - Açık kalan: önden burun genişliği (başlangıç 0,28 → 0,52 mm). A4 işi 1.6 ile birlikte ele alınacak.
  - ✔ 9 Aralık, 3. adım (gerçek Set B ile yeniden ölçüm): yukarıdaki kazançlar modelin kendi girdisinde ölçülmüştü (kopya Set B). Ayrık Set B'de ince ayar profili kötüleştirdi; varsayılan kapatıldı. Varyantlar, nedenler ve yeniden açmanın yolu Durum bölümünde.
- [x] 1.4 Yol 1'de şekil (10 Aralık; yöntem ve sayılar Durum'da):
  - ✔ FLAME'in ilk 100 şekil bileşeni yerine hepsi (300), bileşen başına aynı öncülle (`multiview_fit.FIT_SHAPE_COMPONENTS`).
  - Çıktı nötr ifadede kalsın, ama kameralar nötr mesh'e göre yeniden çözülsün; bu, doku kaymasını önler. Denendi, alınmadı: Set A'da ifade yok denecek kadar az (|ψ| ≤ 0,006, çene ≤ 0,016 rad) ve yeniden çözmek doku keskinliğini 0,89 → 0,82 düşürdü.
- [x] 1.5 Her maddeyi ölç; Set B'de kötüleştireni geri al. (10 Aralık: her madde Set B'de ölçüldü; kötüleştiren denemeler alınmadı ya da geri alındı, "denenip alınmayanlar" Durum'da.)
- [x] 1.6 A4 için ölçü: alttan görünüme burun deliği şekli ve rengi ölçüsü (ör. FLAME burun deliği bölgesinde şekil örtüşmesi ve ΔE). Faz 0 puan kartında A4 0,5'ti; not "burun delikleri yanlış, yanlış çizilmiş", oysa genişlik ve kanat ölçüleri hedefin içindeydi.
  - ✔ 10 Aralık: `nostril_iou` ve ek alanları (`make eval`; tanım `docs/sonuclar/README.md`). Önden ve alttan, modelin burun deliği cebinin 3 mm çevresinde fotoğraf ve model çizimi kendi Otsu eşiğiyle delik ve deri diye ayrılır. Sonuçlar Durum'da; şimdilik yalnız tanı, hedefi yok.
- [x] 1.7 Doku kusurları (9 Aralık; 1.1'in gözle kontrolünden; keskinlik 0,82 → 0,89; yöntem ve sayılar Durum'da):
  - ✔ Boyun tabanı: görülmeyen boyun kafa arkası dolgusunun alanından doluyor; düz renk ve 10 L* dikiş kalktı.
  - ✔ Alın ve şakak lekesi: video ağırlığı 0,3 → 0,15; fotoğraflar baskın.
  - ✔ Ölçüm: göreli renk farkı (görünüm pozlaması ayrık).
  - Faz 2'ye taşındı: kulak dokusu (geometri), tepedeki çizgi (saç ve kafa tepesi).
- [x] 1.8 Göz açıklığı ve gömme (9 Aralık; Eren'in gözle kontrolünden; yeni tanımla göz açıklığı IoU 0,45 → 0,69, kapak açıklığı farkı 2,95 → 0,44 mm; yöntem ve sayılar Durum'da):
  - ✔ Gömme v4: 16 göz noktası FLAME'in gerçek göz açıklığında (`embedding.flame_eye_contour_targets`).
  - ✔ Ölçüm: göz açıklığı örtüşmesi (`eye_opening_iou`).
  - ✔ Göz bölgesi kaydırma (kapak oturtmasında; yeni tanımla IoU 0,693 → 0,726, yüz noktası 1,96 → 1,68 mm, burun genişliği 1,77 → 0,95 mm).
  - Faz 3'e taşındı: kalan ~1,9 mm dış kayma, 45°'de bakış yönü.

**Çıkış kapısı:**
- Set B'de renk farkı, keskinlik, profil kontur hatası ve simetri Faz 0'a göre iyileşmiş.
- Puan kartında A2 ≥ 3. A5 ≥ 3 şartı 10 Aralık'ta Faz 2 kapısına taşındı (Eren); Faz 1'de A5 Faz 0'ın gerisine düşmez.
- Ara hedefler (§2.2): profil burun konturu ≤ 3,0 mm, renk farkı medyanı ≤ 5,72 (10 Aralık'ta gerçek Set B'ye göre yeniden tanımlandı; eskisi kopya Set B'de ≤ 4).
- main'e push ve `v1.1` etiketi.

### Faz 2: Videodan tarama ve FLAME kaydı [3090, 7–12 gün]

**3090'da yapılır; geçiş Faz 1 sürerken yapıldı (9 Aralık, §9).**

Amaç: burun ve kafa geometrisini önselden değil, ölçümden almak.

- [x] 2.1 3090 kurulumu (laboratuvar bilgisayarı Linux):
  - CUDA'lı torch, CUDA'lı COLMAP, gsplat ve ffmpeg kurulur.
  - `make doctor` yeşil olmalı.
  - ✔ 10 Aralık (Eren'in kararı: Docker). Makine paylaşımlı ve sudo yok; GPU'lu Docker çalışıyor (NVIDIA container toolkit). COLMAP resmi CUDA'lı imajdan: `colmap/colmap:20261109.9263` (COLMAP 4.3.0.dev0, CUDA 12.9), digest'le sabit (`scan_colmap_image`). Kapsayıcı ağsız, kullanıcı kimliğiyle ve yalnız iş klasörü bağlı çalışır (`pipeline/scan/colmap.py`). `make doctor`'da "Tarama (Faz 2)" satırı: eksikse sarı not, akış Yol 1'de kalır. ffmpeg kurulu, torch CUDA'lı (2.15, cu132). gsplat kurulmadı: önce COLMAP'in yoğun yüzeyi denenir (2.5); gerekirse ayrı imajda, ayrı onayla.
  - Lisans: COLMAP BSD; içindeki SiftGPU yalnız ticari olmayan kullanım (✖), CPU'daki SIFT (VLFeat) BSD. Taban imaj NVIDIA Deep Learning Container License (THIRD_PARTY_LICENSES.md).
- [x] 2.2 Kare seçimi:
  - Videodan 120–200 net kare seçilir: tam çözünürlükte ve açıya göre eşit dağılmış.
  - `config.py`'deki 24 kare sınırı (`video_max_frames`) ve `io.py`'deki 1280 px sınırı bu yolda kullanılmaz.
  - Video yanlışlıkla HDR çekildiyse 0.2'de gelen ton eşleme (`texture_video_tone`) uygulanır.
  - ✔ 10 Aralık (`pipeline/scan/frames.py`): aday karelerde (her k. kare) baş pozu (MediaPipe) ve yüz kutusunda netlik ölçülür; kareler başın kat ettiği toplam açı boyunca eşit aralıkla, her aralıktan en net olan seçilir (zaman sırası korunur, sıralı eşleme için). Bulanık aday (medyanın %30'undan az) seçilmez; baş dönmüyorsa zamana göre. Tam çözünürlükte JPEG (kalite 95).
  - Set A videosu (4K HEVC, 1174 kare): 392 aday → 134 kare, yaw −77° … +79°, 120'sinde yüz; ardışık kareler arası açı medyanı 3,3° (en çok 17°); 12 sn. Pitch yalnız −6° … +11°: video göz hizasında, tepe ve çene altı az görülür.
  - Ton eşleme burada yapılmaz: poz ve yüzey için gerekmez, doku pişirmesi kendi eşlemesini yapar.
  - ✔ 23 Aralık: seçim artık zamana göre (0,25 sn; başın arkasında 0,1 sn), başın arkası videodan bulunur. İkinci çekimde açıya göre seçim başın arkasında kopuyordu (Durum, 23 Aralık).
- [x] 2.3 Maskeler: kafa ve boyun dahil; kıyafet ve arka plan dışarıda. Mevcut segmentasyon kullanılır.
  - ✔ 10 Aralık (`pipeline/scan/masks.py`): dokudaki ön planla aynı tanım (`texture_foreground`: saç ve deri, içi dolu). Kare 1280 px'de bölütlenir, maske tam çözünürlüğe büyütülür; COLMAP adlandırması (`masks/<kare>.jpg.png`). Set A: 134 karenin hepsi, maske karenin medyan %13,8'i; 20 sn.
- [x] 2.4 Kamera pozları (COLMAP, sıralı eşleme):
  - Kişi sabitse arka plan poz bulmaya yardım eder. Bu yüzden maskeler yalnız yoğun yüzeyde kullanılır.
  - Döner sandalye çekiminde arka plan maskelenmek zorundadır.
  - Kayıtlı kare oranı ve yeniden izdüşüm hatası raporlanır.
  - Başarısız olursa Yol 1 kameraları başlangıç olarak verilir.
  - ✔ 10 Aralık (`pipeline/scan/sfm.py`): SIFT CPU'da (VLFeat, BSD; GPU'daki SiftGPU ✖ gerekmedi), tek kamera (OPENCV), sıralı eşleme (komşu 15), artımlı SfM; en çok kare kaydedilen parça alınır. CPU SIFT'in iş parçacığı sayısı boş belleğe göre (kare başına ~2,5 GB): varsayılan 24 iş parçacığı 30 GB'ı bitirip kapsayıcıyı öldürüyordu.
  - **Bulgu:** "kişi sabitse arka plan yardım eder" varsayımı Set A'da tutmadı. Kamera başın çevresinde dolaştı (seyrek noktaların %63'ü arka planda), ama kişi arka plana göre kımıldadı. Arka planla: 134/134 kare, 1,03 px, ama yüz noktalarının üçgenleme hatası 19,3 px (burun 25; kareler iki yarıya bölününce ilk yarı 5,5, ikinci 16,2 px). Yalnız baş özellikleriyle (`mask_background=True`, artık varsayılan): 93/134 kare (yaw yine −74…+79°), 0,95 px, yüz noktası hatası 4,6 px (burun 5,0). Süre: özellik 57 sn, eşleme 6 sn, mapper 9 sn.
  - ✔ 23 Aralık: kontrastlı gri kopyada SIFT, turlar arası çiftler, yerleşmeyen kareler için ikinci geçiş (Durum, 23 Aralık).
- [ ] 2.5 Yoğun yüzey:
  - Önce en az hareketli parçası olan yol denenir: COLMAP MVS ve Poisson.
  - Yüzde gürültü ya da delik çoksa 2DGS (gsplat) ve TSDF ile mesh çıkarılır.
  - İkisi Set B'de karşılaştırılır.
  - ✔ 10 Aralık, ilk yol (`pipeline/scan/dense.py`): bozulma giderme (1600 px), PatchMatch (CUDA, geometrik tutarlılık, kare başına 10 kaynak), birleştirme, baş maskesi oylaması (nokta, kadrajına düştüğü karelerin %60'ında maskede), Poisson (derinlik 10). Başa göre pozlarla: 843 bin nokta → başta 405 bin, Poisson 1,03 milyon vertex; 41,5 dk (PatchMatch 40,5), 4 GB disk. İlk denemede (arka planla bulunan pozlar, 2000 px, 20 kaynak) PatchMatch 96 dk sürmüştü.
  - Karar Set B'de, 2.7'den sonra (FLAME taramaya kaydedilince `make eval` çalışır). 2DGS ancak yüz gürültülü ya da delikli çıkarsa.
  - ✔ 11 Aralık: COLMAP yüzeyi yetti. Kayıtlı modelde Set B profil konturu 0,635 mm, 0 kusur (Durum, 11 Aralık); 2DGS ve gsplat gerekmedi.
  - ✔ 23 Aralık: yüzey kareleri poz karelerinden seçilir (8° aralık, 60–150), 1280 px (Durum, 23 Aralık).
- [x] 2.6 Hizalama:
  - Karelerdeki MediaPipe noktaları COLMAP çerçevesinde üçgenlenir.
  - Bunlar FLAME noktalarına benzerlik dönüşümüyle (Procrustes) oturtulur.
  - Metrik ölçek iris çapından (11,7 mm) ve Yol 1 oturtmasından alınır; ikisi karşılaştırılır.
  - ✔ 10 Aralık (`pipeline/scan/align.py`): yaw'ı ±40° içindeki karelerde MediaPipe noktaları, bozulması giderilmiş DLT, aykırı görüş ayıklama. Umeyama, Yol 1 oturtmasındaki gömme noktalarına (kontur hariç); aykırı noktalar ayıklanır. Set A (başa göre pozlar): 81 kare, 55 nokta, artık 2,09 mm; iris ölçeği Procrustes'inkiyle %2,2 farklı (arka planlı pozlarda %4,7).
  - Tarama ile Yol 1 FLAME'i (FLAME vertex'inden tarama yüzeyine; medyan / p90, mm): yüz 1,31 / 5,06; yanak 0,60 / 1,40, burun 1,19 / 5,60 (tarama +0,67 dışarıda), göz çevresi 1,50 / 4,07, dudak 1,50 / 6,75 (tarama −0,96 içeride), alın 3,47 / 7,98 (bölgenin üstü saç çizgisi), kulak 2,50 / 7,53, boyun 11,6 / 59 (tarama boyunda biter). Hangisinin gerçeğe yakın olduğu Set B'de 2.7'den sonra ölçülür.
- [ ] 2.7 FLAME kaydı (CPU'da da çalışır):
  - ✖ 15 Aralık: geri alındı (Eren; Durum, 15 Aralık: geri alma). Çene ~1,8 mm geride kaldı, burun profili ve sırtı beğenilmedi.
  - **Başlangıç:** Yol 1 oturtması.
  - **Kayıp terimleri:** taramaya nokta–yüzey uzaklığı (yüz, kulak ve boyun; saç hariç), yüz noktaları, Laplacian düzenleme ve burunda yumuşak simetri (#68'deki `compute_mirror_map`).
  - **Kademeli serbestlik:** önce şekil bileşenleri, sonra vertex ofsetleri.
  - **Çıktı:** 5023 vertex. Bölgeler ve ölçüm noktaları değişmeden çalışır.
  - ✔ 11 Aralık (`pipeline/scan/register.py`, `BURUN_SCAN_DIR`; tutmazsa Yol 1 kalır ve `SCAN_NOT_USED` uyarısı çıkar). Kurgu, bulgular ve Set B: Durum, 11 Aralık. Set B'de profil 1,229 → 0,635 mm, yüz noktası 1,632 → 1,670 mm, ΔE 5,533 → 5,654 (göreli 5,380 → 5,421), 0 kusur.
  - Eren'in gözle kontrolü (11 Aralık): genel olarak iyi. Ağız yanlardan biraz farklı duruyor, kendi ağzı gibi değil: tanı Durum'da (12 Aralık, ağız), düzeltme 2.7b.
  - Kaş kılları saç maskesine eklendi: taramada derinin 1–3 mm önünde yüzey veriyorlar.
- [ ] 2.7b Ağız (Eren'in kararı, 11 Aralık: ayrı iş, 2.8'den sonra, 2.9'dan önce; 2.9 kameraları son geometriye göre kurar):
  - ✖ 15 Aralık: 2.7 ile birlikte geri alındı (Durum, 15 Aralık: geri alma).
  - Geometri: kayıt alt dudağı geri alırken yukarı da kaydırıyor (teğet düzlem kısıtı dudakta ön kameradan eğik); ağız köşeleri yerinde kaldığı için köşe çevresi bükülüyor (4 ters üçgen).
  - İlk öneri (12 Aralık): ön kameraya dönük dudak noktaları (ışın ile normal arası < 45°) ön görüntüde, ağız köşeleri ve iç dudak teğet düzlemde; köşedeki kıvrım ayrıca giderilir. Deneme (Set B): yüz noktası 1,670 → 1,640 mm, önden dudak 1,482 → 1,336 mm (Yol 1 1,295), 1 sivri ("diğer", incelenecek).
  - Tanı (15 Aralık, 2.8'in kaydıyla): asıl neden dudak noktalarının Yol 1'in yerinde tutulması. Model dudakları ince: alt dudak yanlarda ~2,7 mm, üst dudak tepelerde ~1,4 mm. Fotoğraf, 45° fotoğrafları ve taramanın rengi aynı yönde (Durum, 15 Aralık: ağız).
  - Öneri (15 Aralık): iki adım. Şekil 2.8'deki gibi; sonra yalnız alt yüz maskeli FLAME ifadesi ve ofset, bütün dudak noktaları ön fotoğrafın yüz noktasında. Set B (prototip): yüz noktası 1,687 → 1,484 mm, önden dudak 1,51 → 0,80 mm, 45°'lerde 2,66/2,14 → 2,16/1,69 mm, 0 kusur. Alın, göz, kulak ve boyun değişmiyor.
  - Eren'in gözle kontrolü (15 Aralık): dudak önden güzel; 45° ve 90°'de köşe "fazla geride, çökük" (2.8'de de). Ek öneri: köşe bölgesi bütün olarak taşınır (Durum, 15 Aralık: ağız). Set B (dudak + köşe): yüz noktası 1,468 mm, göreli ΔE 5,515, 0 kusur. Eren (15 Aralık): köşede düzelme yok; kilde de çökük, Yol 1'de hafif geride.
  - Karar (Eren, 15 Aralık): dudak düzeltmesi uygulanır; köşe bölgesi katılmaz. Köşe ayrı iş (2.7c).
  - ✔ 15 Aralık, dudak (`scan/register.py`: `lip_stage`, `register_stages`; aşama A2). Set B (`20261215-112724`, prototiple birebir aynı):
    - yüz noktası 1,687 → 1,484 mm;
    - dudak önde / sağ 45° / sol 45° / alt / üst: 1,51 / 2,66 / 2,14 / 1,67 / 1,41 → 0,80 / 2,16 / 1,69 / 1,21 / 0,75 mm;
    - burun genişliği 1,005 → 0,925 mm, kanat konumu 1,296 → 0,899 mm, burun deliği IoU 0,604 → 0,716;
    - profil 0,659 → 0,677 mm, göreli ΔE 5,493 → 5,586 (ölçümün kamerası; modelin göz çevresi değişmedi), 0 kusur.
    - Akış 55 → 63 sn.
  - Doku kayması 2.9'da: kameralar kayıtlı yüzeye göre yeniden kurulunca (deneme) göreli ΔE 5,421 → 4,902, dudak 5,90 → 5,42.
- [ ] 2.7c Ağız köşesi: yandan (45°, 90°) fazla geride ve çökük (Eren, 15 Aralık; kilde de, Yol 1'de hafif). Köşenin çevresine göre derinliğini FLAME'in köşe biçimi veriyor, taramadaki çukur bunu büyütüyor; elimizdeki veri köşeyi yandan ağız hizasında görmüyor (Durum, 15 Aralık: ağız). Önerilen veri: yeniden çekimde (B) iki yanda ağız hizasında 45° → 90° yay. Zamanlaması Eren'in kararı.
- [x] 2.8 Saç: taramanın saç bölgesi ayrı bir mesh olarak kesilir, sadeleştirilir ve `hair` düğümü olur. Saç bölgesi, saç maskelerinin karelere izdüşümüyle oylanarak bulunur.
  - ✖ 15 Aralık: 2.7 ile birlikte geri alındı; `hair` düğümü ve ön yüzdeki `head` adıyla arama da gitti (Durum, 15 Aralık: geri alma).
  - ✔ 12 Aralık (`pipeline/scan/hair.py`; GLB'de `hair` düğümü, `export.zip`'te `hair.ply`; çıkmazsa `HAIR_NOT_USED`). Kurgu, bulgular ve Set B: Durum, 12 Aralık. Eren'in kararları: kayıt kafa derisini saçın altına çeker; görülmeyen kafa arkası FLAME'den ofset kabukla örtülür; renk taramanın nokta renklerinden. Set B'de ±90° IoU 0,916 → 0,949, 0 kusur; profil 0,635 → 0,659 mm, yüz noktası 1,670 → 1,687 mm, göreli ΔE 5,421 → 5,493.
  - Eren'in gözle kontrolü (12 Aralık): "genel olarak iyi. saçta ufak tefek bozulmalar var. kafanın tam ortasında arkadan öne doğru bi sivrileşme görüyorum. bir de bazı yerlerde deri gözüküyor gibi. arka tarafı da net değil" Tanı: Durum, 12 Aralık (saçın gözle kontrolü). Karar (Eren): A.
  - ✔ 12 Aralık, A: saç artık FLAME kafa derisinin üstünde, güvenle ağırlıklı düzgün bir kalınlık katmanı. Sırt, oluk, buruşukluk ve açık lekeler gitti, kafa arkası örtülü (Durum, 12 Aralık: saç katmanı). Eren'in gözle kontrolü (15 Aralık): "baktım, iyi olmuş".
  - Ön yüz (4.1 öne alındı): kafa `head` adıyla bulunur; saç deforme edilmeden çizilir.
  - ✔ 22 Aralık: A, yüz kaydı olmadan v1.1'in kafasının üstünde geri geldi. Eren: "saç çok fazla dışarı çıkmış gibi görünüyor"; başın saç altındaki arka köşeleri içeri alındı (en çok 7,8 mm; yüz ve doku aynı). Ayrıntı: Durum, 22 Aralık. Eren son hâli onayladı.
  - ✔ 23–24 Aralık: gerçek saç dokusu (taramanın 4K kareleri; kaba rengi bakıştan ve ışıktan bağımsız) ve saydamlaşan düzgün saç çizgisi (Durum, 23 Aralık: saç ve kulak). Eren onayladı (24 Aralık).
- [ ] 2.9 Doku: COLMAP kameraları, tam çözünürlüklü kareler ve fotoğraflar kullanılır. Pişirme Faz 1'deki gibidir; atlas 4096.
  - 15 Aralık: denendi (Set B ΔE 5,871 → 4,851), commit edilmeden geri alındı (Durum, 15 Aralık: geri alma).
  - 23 Aralık: saçın ve kulağın dokusu taramanın kameralarından. Yüz ve boyun hâlâ fotoğraf kameralarıyla (Durum, 23 Aralık: saç ve kulak).
- [ ] 2.10 Orkestratöre `scan` aşaması eklenir:
  - 23 Aralık: tarama tek komutta (`make scan`), ama uygulamanın dışında: önce komut çalışır. Uygulama biten taramayı yüklenen videodan tanıyor (`find_scan`). Açık kalan: işin kendi videosundan tarama başlatmak.
  - Video varsa Yol 2 çalışır; başarısız olursa Yol 1'e düşer ve uyarı verir.
  - Süre yalnız bilgi için ölçülür.

**Çıkış kapısı:**
- Set B'de burun profil kontur hatası ≤ 1 mm ya da Faz 1'dekinin yarısı.
- Yüz noktası hatası ve renk farkı Faz 1'den iyi.
- Puan kartında A3 ≥ 3, A4 ≥ 3 ve A5 ≥ 3 (A5 Faz 1'den taşındı, 10 Aralık).
- main'e push ve `v1.2` etiketi. Kapı geçilemezse §6'daki B planı uygulanır.

### Faz 3: Fotometrik ince ayar ve ayrıntı [3090, 4–7 gün]

- [ ] 3.1 Çok görünümlü fotometrik ince ayar (nvdiffrast ya da PyTorch3D):
  - FLAME ve ofsetler, kameralar, doku ve küresel harmonik ışık birlikte iyileştirilir.
  - Set B dışarıda tutulur.
- [ ] 3.2 Normal haritası: tarama ile kayıtlı mesh arasındaki ince ayrıntı (kıvrım ve kırışık ölçeği) teğet uzayında pişirilir; GLB'de `normalTexture` olarak taşınır.
- [ ] 3.3 Işık: dokudaki gölge ve parlama dengelenir ya da bilerek bırakılır; karar puan kartına göre verilir.
- [ ] 3.4 Gözler: göz küresi dokusu en net ön kareden alınır. İsteğe bağlı olarak kornea için basit, parlak bir malzeme eklenir.

**Çıkış kapısı:**
- Set B'de renk farkı ve keskinlik Faz 2'den iyi.
- Puan kartında A1 ≥ 3,5 ve A2 ≥ 3,5.
- main'e push ve `v1.3` etiketi.

### Faz 4: Uygulamaya bağlama [Mac ya da 3090, 4–6 gün]

- [x] 4.1 Görüntüleyici:
  - `findHeadMesh` (`frontend/src/three/headModel.ts`) en çok vertex'i olan mesh'i kafa sayıyor. Saç mesh'i eklenince yanlış mesh seçilir.
  - Kafa adıyla (`head`) seçilsin; diğer düğümler deforme olmadan çizilsin.
  - ✔ 12 Aralık, 2.8 ile öne alındı (saç 12,8 bin vertex, kafa 6,6 bin): `findHeadMesh` ve düzenlenmiş GLB'nin `headPrimitive`'i adla seçiyor, adlı düğüm yoksa en büyük mesh. Saç görüntüleyicide ve paftada deforme edilmeden çiziliyor (doku modunda vertex rengi, kil ve fark haritasında kil). 15 Aralık'ta geri alındı, 22 Aralık'ta saç katmanıyla geri geldi.
- [ ] 4.2 Malzeme: doku ve kil modunda normal haritası desteklensin.
- [ ] 4.3 Düzenlenmiş GLB (`buildEditedGlb`) saç düğümünü ve normal haritasını korusun.
  - Saç düğümü ✔ (12 Aralık; 22 Aralık'ta geri geldi): yerinde yazma yalnız kafanın tamponlarına dokunuyor, saçın baytları korunuyor (test). Normal haritası Faz 3'ten sonra.
- [ ] 4.4 Yükleme ekranı: video ya da ±90° fotoğraflar zorunlu olsun; kısa bir çekim kılavuzu eklensin (`tr.ts`).
- [ ] 4.5 İlerleme göstergesi dakikalar süren tarama aşamalarını doğru göstersin; arayüz zaman aşımı buna göre ayarlansın.
- [ ] 4.6 Testler: Yol 2 için uçtan uca bir test yazılsın. Girdi, sentetik bir kafanın render'ından üretilen video olur; yüz verisi kullanılmaz.

**Çıkış kapısı:**
- Yol 2 modeli arayüzde açılıyor.
- 12 araç, ölçümler, karşılaştırma, bindirme ve dışa aktarma çalışıyor.
- `make check` yeşil.
- main'e push ve `v2.0` etiketi.

### Faz 5: Portföy paketi [Mac, 2–3 gün]

- [ ] README: problem, yöntem, önce/sonra sayıları (`v1.0.0-hackathon` → `v2.0`) ve sınırlamalar.
- [ ] Görseller yalnız Eren'in yüzüyle; gönüllülerinkiler kullanılmaz.
- [ ] Demo videosu (ekran kaydı).
- [ ] `THIRD_PARTY_LICENSES.md` ve README'deki lisans tablosu güncel.
- [ ] Kişisel veri temizliği: geçici klasörler, önbellekler ve 3090'daki kopyalar.

### Faz 6 (isteğe bağlı, deneysel): Gaussian görünüm

- FLAME üçgenlerine bağlı 3D Gaussian'larla fotogerçekçi görünüm denenir. Burun araçları mesh'i deforme ettikçe Gaussian'lar da onunla taşınır.
- Web'de Gaussian çizimi ve yeni bir npm paketi gerekir.
- Yalnız Faz 5'ten sonra başlanır.

## 6. B planları ve durma noktaları

- **Tarama kötü çıkarsa (yüzde delik ya da gürültü):**
  1. Önce çekimi iyileştir: ışık, daha net kareler, ek bir yay.
  2. Sonra 2DGS'i dene.
  3. O da yetmezse taramasız bir yola geç: MICA kimlik önseli, çok görünümlü fotometrik FLAME oturtma ve vertex ofsetleri.
- **Kayıt yanlış eşleşirse:** yüz noktası teriminin ağırlığı artırılır, ofset serbestliği bölge bölge açılır.
- **FLAME çözünürlüğü burunda yetmezse:** burun bölgesi alt bölümlenir, yani üçgenleri bölünerek sıklaştırılır. Bu durumda `flame_regions.json` ve ölçüm noktaları yeni indekslere taşınmalı. Büyük bir iş; yalnız ölçümler gerekli gösterirse yapılır.
- **Zaman biterse:** her fazın sonu gösterilebilir bir sürümdür. Faz 1 ve Faz 5 bile "hackathon → düzeltme" hikâyesini sayılarla anlatır.

## 7. Riskler

| Risk | Belirti | Önlem |
|---|---|---|
| Kişi çekim sırasında kıpırdar ya da ifadesi değişir | COLMAP kayıt oranı düşük, yüzey çift | Kişi sabit kalır, çekimi başkası yapar; kötü kareler atılır |
| Ciltte doku az, MVS gürültülü | Yanakta delik ya da pütür | İyi ışık, 4K, 2DGS |
| Pozlama değişir | Dokuda yamalar | HDR kapalı, AE kilidi, ton eşleme |
| Saç ve kulak taramada bozuk çıkar | Saçta kabarcık, kulakta delik | Saç ayrı mesh; kulakta FLAME önselinin ağırlığı yüksek |
| 3090'a erişim kısıtlı | Bekleme | Ağır işler toplu yapılır; kayıt ve doku Mac'te çalışır |
| Kapsam kayar | Faz kapısı atlanır | Kapı geçilmeden sonraki faza geçilmez; Faz 6 en sona kalır |

## 8. Kişisel veri ve lisans

- **CLAUDE.md §3 aynen geçerli:**
  - Claude yüz fotoğrafı, video ya da dokulu model görüntüsü açmaz; görsele Eren bakar.
  - Hata ayıklama sayılarla yapılır.
- **Gönüllüler:** yazılı onayları alınır; verileri yalnız yerelde kalır.
- **3090 paylaşımlı bir laboratuvar makinesi:**
  - Veriler şifreli bir klasörde ya da harici diskte durur.
  - Bulut eşitleme kapalı olmalı.
  - Veri her oturumun sonunda makinede bırakılmaz.
- **Commit edilen ölçüm dosyaları:** yalnız sayı içerir; dosya adı ya da görüntü olmaz.
- **İlke:** her şey yerel ve açık kaynak kalır. Ücretli ya da kapalı bir 3D üretim API'si kullanılmaz.
- **Lisanslar:**
  - Yeni bileşenler `THIRD_PARTY_LICENSES.md`'ye eklenir.
  - Beklenen lisanslar:
    - COLMAP: BSD
    - gsplat: Apache-2.0
    - PyTorch3D: BSD
    - nvdiffrast: NVIDIA, ticari olmayan
    - MICA: MPI, ticari olmayan
  - Her birinin güncel lisansı eklenirken kaynağından doğrulanır.
  - Portföy ticari olmadığı için ✖ işaretli lisanslar engel değil.

## 9. 3090'a geçiş

**Ne zaman:** 9 Aralık, Faz 1 sürerken (Eren'in kararı). Plan başta Faz 2'nin başını öngörüyordu.

**Makine:** üniversite laboratuvarındaki Linux bilgisayar, RTX 3090 (24 GB).

**Mac'te, geçmeden önce:**
- [ ] Bütün iş main'de commit edildi ve push edildi; bu dosyanın Durum bölümü güncel.
- [ ] Şifreli bir USB'ye git'te olmayan dosyalar kopyalandı:
  - `assets/flame/`: FLAME modeli `flame2023_Open.pkl`.
  - `assets/precomputed/`: MediaPipe→FLAME gömmesi `mp_to_flame_embedding.npz`.
  - `assets/weights/`: YOLO ağırlıkları `best_pose.pt` ve `best_seg.pt`.
  - `data/capture/<kisi>/`.
  - MediaPipe dosyalarını `make models` indirir.

**3090'da:**
- [x] Repoyu klonla:
  ```bash
  git clone https://github.com/erenkendir722/3d-model-hackathon.git
  cd 3d-model-hackathon
  ```
- [x] Kurulum: `make setup setup-pipeline setup-ml models`.
  - ✔ 9 Aralık: 1,5 dk sürdü; torch 2.15.0+cu132, sürücü 580.196.07, RTX 3090 Ti.
  - Laboratuvar makinesinde `~/.bashrc` ROS Humble'ı yüklüyor ve PYTHONPATH'i Python 3.10 paketlerine çeviriyor. pytest bunların eklentileriyle çöktüğü için Makefile PYTHONPATH'i alt süreçlere geçirmez (`unexport PYTHONPATH`). `make` dışında Python çalıştırırken `env -u PYTHONPATH` kullanılır.
  - `uv.lock`'taki torch 2.15, Linux'ta PyPI'den CUDA 13 ile gelir (`nvidia-cuda-runtime` 13.2). NVIDIA sürücüsü ≥ 580 olmalı; sürüm `nvidia-smi` ile görülür.
  - Sürücü eskiyse torch cu128 indeksinden kurulur (sürücü ≥ 570). `pyproject.toml`'da henüz CUDA indeksi yok. `PLAN.md` §13'teki örnek Windows içindi; Linux için `marker` değiştirilir.
- [x] Varlıkları ve veriyi USB'den yerine koy. `make doctor` yeşil olmalı ve cihaz `cuda` görünmeli.
  - ✔ 9 Aralık: ilk denemede torch CUDA'yı göremedi (hata 804). Ubuntu'nun otomatik güncellemesi NVIDIA kütüphanelerini 580.178 → 580.196 yükseltmişti, kernel modülü eski kalmıştı. Yeniden başlatınca `make doctor` yeşil. Hata yine çıkarsa `cat /proc/driver/nvidia/version` ile `modinfo -F version nvidia` karşılaştırılır.
- [x] Claude Code'u aç ve ilk mesaj olarak aşağıdakini olduğu gibi yapıştır:

```
Ben Eren. Burun 3D'yi portföy için en yüksek benzerliğe taşıyoruz; tek başıma çalışıyorum.
docs/benzerlik_plani.md ve CLAUDE.md'yi oku. Durum bölümünde biten fazlar ve son ölçümler var.
Bu makine RTX 3090'lı laboratuvar bilgisayarı. Durum bölümündeki ilk açık maddeden devam et:
önce Faz 1'in açık maddeleri, sonra fazlar sırayla.
Önce git senkronu ve make doctor. Yüz verisine bakma; sayılarla çalış.
```

## 10. Çalışma kuralları (hackathon dersleri)

1. Bir faz, kapısındaki sayılar ve puan kartı yazılmadan bitmiş sayılmaz.
2. Benzerliği etkileyen her commit'in mesajına Set B'deki fark yazılır: önce → sonra.
3. Eren her çalışma gününde en az bir modele, Set B fotoğraflarının yanında kendi gözüyle bakar.
4. Hiçbir yedek yol sessiz kalmaz.
5. Aynı checkout'ta tek bir Claude oturumu çalışır; paralel iş için worktree kullanılır.
6. Dal ve PR yok: küçük commit'ler doğrudan main'e gider; her fazın sonunda etiket atılır.
