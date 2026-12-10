# Sonuçlar (yalnız sayı)

Benzerlik ölçümlerinin kaydı (`docs/benzerlik_plani.md` §2). Bu klasöre fotoğraf, ekran görüntüsü ya da model girmez; yalnız sayılar ve puanlar girer.

## Dosyalar

- `puan_karti.md`: insan puan kartının şablonu (§2.1).
- `<YYYY-AA-GG>_<sürüm>_<kişi>.json`: `make eval KISI=<kişi> KAYDET=1` çıktısı.
- `<YYYY-AA-GG>_<sürüm>_<kişi>_puan.md`: doldurulmuş puan kartı.

## Ölçüm nasıl alınır

1. `make doctor` yeşil olmalı. Eksik bir bileşen akışı sessizce yedeğe düşürmez ama ölçümü bozar.
2. Set A ve Set B `data/capture/<kişi>/A/` ve `B/` altında olmalı (§3). Set B'nin dosya adları:
   - `front`, `right45`, `left45`, `right90`, `left90`;
   - `below` (alttan);
   - `above` (~30° yukarıdan).
3. `make eval KISI=<kişi>` çalıştırılır:
   - Set A, arayüzün gönderdiği gibi küçültülüp akıştan geçer ve model Set B'de ölçülür.
   - Var olan bir iş çıktısını ölçmek için `MODEL=<klasör>` eklenir.
   - Sonucu buraya kaydetmek için `KAYDET=1` eklenir.
4. Çıktı `data/eval/<kişi>/<tarih-saat>_<commit>/olcum.json` dosyasına yazılır; akış çalıştıysa model de oradadır. `KAYDET=1` verildiyse JSON bu klasöre de kopyalanır.

Aynı model ve aynı Set B her zaman aynı JSON'u verir:
- FLAME oturtması CPU'da, tek iş parçacığıyla çalışır.
- Sayılar 3 ondalığa yuvarlanır.
- Süreler JSON'a girmez, yalnız ekrana yazılır.

## Kamera: akış kendini notlamaz

Akışın kameraları (`metadata.cameras`) kullanılmaz. Her Set B fotoğrafının kamerası fotoğraftan kurulur:

- **Odak:** EXIF'ten gelir. EXIF yoksa akışın varsayımı kullanılır (0,78 × uzun kenar).
- **Poz:** PnP, modelin kendi gömülü yüz noktalarına göre bulunur. Burnun şekil noktaları PnP'ye girmez; giren noktalar göz, dudak, çene ucu, glabella, nasion ve subnasale. Böylece burun hatası kameraya emilmez.
- **±90°:** MediaPipe profilde yüz bulamadığı için noktalar YOLO-pose'tan gelir. YOLO'nun 18 noktasının çoğu burundadır; PnP yalnız yakın taraftaki burun dışı 5 noktayı kullanır (nasion, subnasale, göz dış köşesi, ağız köşesi, çene ucu). Ardından kamera, burnu dışarıda bırakan ön kontura 2B hizalanır (`texture/profile_align.py`); ölçülen burun bandı bu hizaya girmez. Beş nokta yoksa bütün noktalar kullanılır ve `camera.pnp_nose_points: true` yazılır: o görünümde burun hatası kameraya karışmış olabilir.

**Neden burun PnP'ye girmez (8 Aralık):** sentetik testte YOLO burun noktaları 15 px kaydırıldığında, burunlu PnP aynı model için bile 4,8 mm burun kontur hatası verdi; kontur hizası bunu düzeltemiyor, çünkü alından çeneye uzanan kontur boyunca kayabiliyor. Burunsuz PnP'de kamera 1° içinde kalıyor, kayma yalnız burun nokta hatasında görünüyor.

## Ölçüler

`olcum.json` içindeki `summary` alanları:

| Alan | Ne ölçer | Hedef (§2.2, 8 Aralık) |
|---|---|---|
| `profile_contour_mm` | **±90°, burun bandı (nasion → subnasale).** Model silüetinin ön konturu ile fotoğraftaki kişi maskesinin ön konturu arasındaki simetrik ortalama en yakın nokta uzaklığı; iki profilin ortalaması. Ek alanlar: `profile_contour_max_mm` banttaki en büyük uzaklık (ortalamada seyrelen uç hatası burada görünür); `profile_contour_signed_mm` için + = modelin burnu önde. | ≤ 1,0 |
| `profile_iou` | **±90°, glabellanın biraz üstünden çene altına.** Silüet IoU'su; fotoğraftaki saç pikselleri sayılmaz. | ≥ 0,93 |
| `nose_width_mm` | **front ve below.** Kanatların en geniş noktaları (MediaPipe 129, 358) arasındaki uzunluk farkı; `nose_width_signed_mm` için + = model geniş. | ≤ 0,5 |
| `alar_position_mm` | **front ve below.** Kanat noktalarının (98, 327, 129, 358) ortalama konum hatası. | ≤ 0,5 |
| `color_de2000_median` | **Bölge bölge ΔE2000:** alın, yanak, burun, dudak, göz çevresi, kulak, boyun. Model çizimi ve fotoğraf σ = 1,5 px bulanıklaştırılır, ΔE2000 piksel başına alınır. Her bölgede önce piksellerin, sonra görünümlerin medyanı alınır; sonuç bölgelerin medyanıdır. Yalnız fotoğrafın deri piksellerinde ölçülür. Ek alan: `lightness_diff_by_region` için + = model parlak. | medyan ≤ 3 |
| `sharpness_ratio` | **Yüz bölgelerinde keskinlik.** \|Laplace(Gauss σ = 0,8)\| enerjisinin model/fotoğraf oranı; görünümlerin medyanı. 6 Aralık ölçümüyle aynı tanımdır. | ≥ 0,9 |
| `landmark_mm` | **Gömülü yüz noktaları, yalnız MediaPipe görünümleri** (front, 45'ler, below, above). Görünen noktaların fotoğraftaki yerlerine ortalama uzaklığı. Yüz konturu noktaları sayılmaz, çünkü görünüme göre kayarlar. Ek alan: `landmark_profile_mm` profillerdeki YOLO-pose hatasıdır; tanım ve doğruluk farklı olduğu için özete karışmaz, yalnız tanıdır. | ≤ 1,5 |
| `eye_opening_iou` | **Göz açıklığı örtüşmesi, MediaPipe görünümleri.** Çizimde görünen göz küresi ile fotoğraftaki 16 noktalı MediaPipe göz konturunun IoU'su; kameraya dönük gözlerin ortalaması. Gömme noktalarını kullanmaz, açıklığın kendisini görür (9 Aralık'ta gömmenin göz noktaları kapak derisine düşüyordu ve kapak ölçüsü bunu göremiyordu). Kontur gözyaşı etini de içerdiği için tam oturan modelde de 1 olmaz. Ek alanlar: `eye_opening_axis_mm` merkez farkı göz ekseni boyunca (+ = model dış köşeye kayık), `eye_opening_perp_mm` dik (+ = aşağı), `eye_opening_missing` konturun küreyle kaplanmayan payı, `eye_opening_spill` kürenin kontur dışına taşan payı. Kamera PnP ile kurulduğu için gömmeye yine dolaylı bağlıdır. | yalnız tanı |
| `nostril_iou` | **Burun delikleri (1.6, A4), front ve below.** Modelin burun deliği cebinin (dokudaki ortam örtmesi ölçütü) çizimde görünen kısmı 3 mm genişletilir; bu bölgede fotoğraf ve model çizimi kendi Otsu eşiğiyle delik (koyu) ve deri diye ayrılır. Ortak eşik kullanılmaz: alttan fotoğrafın burun tabanı gölgede, modelinki aydınlık olabilir. Değer iki delik maskesinin IoU'sudur. Ek alanlar: `nostril_area_ratio` model / foto delik alanı, `nostril_offset_mm` sağ ve sol deliğin merkez farkının ortalaması, `nostril_contrast_diff` (deri − delik) L* farkı, model − foto (− = modelde delik daha az koyu ayrışıyor). | yalnız tanı |
| `ridge_lateral_mm` | **front ve above.** Burun sırtı noktalarının (nasion → uç) göz hattı boyunca yanal sapması; en büyüğü. | ≤ 0,5 |
| `defects_total` | **Mesh kusurları:** ters üçgen + delik + sivri çıkıntı. Modele FLAME yeniden oturtulur ve kusur aradaki farkta aranır (`backend/app/eval/defects.py`). `defects.spikes_by_region` sivri çıkıntıların bölgelere dağılımıdır. | 0 |

Görünüm başına ayrıntı `views` altında, kusur sayıları `defects` altındadır. Kişinin yüzünün mutlak ölçüleri yazılmaz; yalnız farklar, oranlar ve sayımlar yazılır.

## Ölçüm tabanı ve sınırlar

- **Sentetik test (`backend/tests/test_eval_likeness.py`):**
  - Aynı model PnP görünümlerinde 0 hata verir.
  - Profilde kontur hizasının piksel nicemlemesi ~0,2–0,4 mm'lik bir taban bırakır.
  - Burun ucu 2 mm öne itilince `profile_contour_max_mm` 1,5 mm'yi aşar; kamera bundan etkilenmez.
- **Gerçek fotoğraf:** doğruluk MediaPipe'ın nokta hatasıyla sınırlıdır: ~1–2 px, 1600 px'lik görüntüde ~0,3–0,5 mm.
- **Profil kamerası:** düzlem dışı açılar (yükseklik, sapma) 5 noktadan gelir ve zayıf belirlidir. Gerçek profillerde yüksekliği ±10° oynatmak burun kontur hatasını ±0,1 mm, IoU'yu 0,85–0,92 arasında değiştirdi; IoU bu yüzden daha az güvenilirdir.
- **Profil hizasının tanısı:** `camera.contour_rotation_deg` ve `camera.contour_scale`, burunsuz kontura uymak için kameranın ne kadar döndürülüp ölçeklendiğini gösterir. Büyük değer, modelin alından çeneye profil oranlarının fotoğrafla uyuşmadığını söyler.
- **Saç:** Faz 2'ye kadar model saçsızdır. Bu yüzden IoU saçı saymaz, renk ölçüsü de saçı dışlar.

## Kayıtlar

Her JSON, ölçüldüğü andaki hedeflerle değerlendirilir. Başlangıç JSON'u ilk hedeflerle değerlendirildi; güncel hedefler §2.2'de.

| Tarih | Sürüm | Kişi | Ölçüm | Puan kartı | Not |
|---|---|---|---|---|---|
| 2026-12-08 | `v1.0.0-hackathon-13-gab3b186` | eren | [JSON](2026-12-08_v1.0.0-hackathon-13-gab3b186_eren.json) | [9,0 / 20](2026-12-08_v1.0.0-hackathon-13-gab3b186_eren_puan.md) | Başlangıç (Faz 0.7). Profil burun konturu 4,42 mm, A3 1,0; A4 0,5: burun delikleri sayısal ölçüye girmiyor. |
