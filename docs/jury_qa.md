# Jüri soruları: hazır cevaplar

- **Kaynak:** Yarışma Raporu, "Jüri Bunları Sorabilir" listesi. Jüri farklı sorular da sorabilir.
- **Sahip:** Eren. Ayhan teknik cevapları (S2, S4), Anıl S5 ve S9'u kontrol eder.
- **Ek sorular (S9 ve sonrası):** raporun listesinde yok; demodan çıkabilecek sorular için kendi hazırlığımız.
- **Hedef:** her cevap en fazla 20–30 saniye sürsün.
- **Sayılar:** `_X_` ile işaretli yerler ölçülünce doldurulacak. Yalnız gerçekten yaptığımızı söylüyoruz.

## 1. Hangi modeli hangi adımda kullandınız?

- **MediaPipe Face Landmarker:** her fotoğrafta 478 yüz noktası, baş pozu ve ifade (blendshape) çıkarır. Uygunluk kontrolü ve oturtma bunu kullanır.
- **MediaPipe Image Segmenter:** kişi ve saç maskesi verir. Profil silüeti ve doku ağırlıkları bunu kullanır.
- **FLAME 2023 Open:** sabit topolojili parametrik kafa şablonudur; oturtma bu modelin uzayında yapılır.
- **YOLO-cls (gözlük, alın kapalı):** Ultralytics platformunda, CelebA etiketleriyle **biz eğittik**. Çekim koşulu uyarılarını üretir.
- **Bizim kodumuz:** çok açılı oturtma, burun ince ayarı, doku izdüşümü ve harmanlama, 12 deformasyon aracı, ölçümler, karşılaştırma ve pafta.

## 2. Bu modeli neden seçtiniz? Başka hangi yolu denediniz?

- **Hız:** <1 dk bonusu için FLAME (≈5k vertex) birkaç saniyede oturtulur. Difüzyon, NeRF ve Gaussian splatting dakikalar sürer ve düzenlenebilir mesh vermez.
- **Sabit topoloji:** burun bölgeleri bir kez tanımlanır ve araçlar her kişide aynı çalışır. Bu sayede mm doğruluğu test edilebilir.
- **Lisans:** FLAME 2023 Open CC-BY-4.0, MediaPipe Apache-2.0.
- **Değerlendirdiğimiz alternatifler:**
  - Tek görüntüden 3DMM regresörleri: burnu ortalamaya çeker, çoğunun lisansı ticari kullanıma kapalıdır.
  - Çok görüntülü genel rekonstrüksiyon (VGGT vb.): ağırdır ve sabit topoloji vermez.
- **Denediğimiz yollar:** _gerçekten denediklerimizi buraya yaz_.

## 3. Hazır modelin üzerine kendiniz ne eklediniz?

- Çok açılı ortak oturtma: tüm görünümler aynı şekli paylaşır, her görünümün kendi kamerası olur. Metrik ölçek iris çapından gelir; ardından kanonik hizalama yapılır.
- Profil silüetiyle vertex düzeyinde burun ince ayarı.
- Görünürlüğe ve açıya göre ağırlıklı çok görünümlü doku: görünümler arası renk eşitleme (L\*a\*b\*), push-pull dolgu.
- 12 anatomik deformasyon aracı (mm ve derece), ölçüm çizgileri, mm fark haritası, pafta, fotoğraf–model bindirme.
- Kendi eğittiğimiz gözlük ve alın sınıflandırıcıları.

## 4. Burnun ortalama değil, kişinin kendi burnu olmasını nasıl sağladınız?

- **Noktalar:** burun noktalarının ağırlığı ×3'tür ve tüm görünümlerde birlikte kullanılır.
- **Silüet:** ±90° profil silüeti ile mesh'in dış hattı arasında chamfer kaybı hesaplanır. Burun bölgesindeki vertex ofsetleri bu kayıpla optimize edilir; Laplace düzenlileştirmesi yüzeyi pürüzsüz tutar.
- **Video:** video kareleri ara açılar ekler.
- **Kanıt:**
  - Bindirme görünümü: model, fotoğrafın kamerasından üst üste gösterilir.
  - Profil kontur hatası: _X_ mm.

## 5. Kaydırıcıdaki mm değerinin modelde doğru uygulandığını nasıl kontrol ettiniz?

- **Ölçek:** model metre cinsindendir; ölçek iris çapıyla (11,7 mm, yaklaşık ±%5) kalibre edilir.
- **Tanım:** en büyük yer değiştirme = kaydırıcı değeri. Genişlik araçlarında toplam genişlik değişimi esas alınır.
- **Birim testleri (vitest):**
  - En büyük yer değiştirme = değer ±%1.
  - Ayna çiftleri simetrik.
  - Bölge dışında hareket yok.
  - Komşu vertex'ler arasında basamak yok.
- **Uygulama içinde:**
  - Ölçüm panelindeki Δ kaydırıcı değeriyle örtüşür.
  - Öne/arkaya iten araçlarda (uç çıkıklığı, burun uzunluğu, kemer, kolumella, supratip, kök) fark haritasının tepe değeri de kaydırıcı değeriyle aynıdır.
  - Genişlik araçlarında her taraf değerin yarısı kadar hareket eder ve harita yüzeye dik bileşeni gösterir (uç genişliği −3 mm → haritada ~1,3 mm). Bunlarda doğrulama ölçüm panelindeki Δ ile yapılır.
  - Demoda uç çıkıklığıyla gösterilir.

## 6. Çözümünüz nerede yetersiz kaldı? Daha fazla süreniz olsa neyi geliştirirdiniz?

- **Yetersiz kalan noktalar:**
  - FLAME'in kafa derisi saç hacmini taşımaz.
  - Işık ve gölge dokuya gömülüdür.
  - Mutlak ölçek iris varsayımına bağlıdır (±%5).
  - Kulak ve boyun ayrıntısı sınırlıdır.
- **Daha fazla süreyle:**
  - Fotometrik ince ayar (diferansiyel render).
  - Işık ayrıştırma (albedo).
  - Saç modeli.
  - Burun için daha yoğun nokta modeli.

## 7. En çok süre hangi adımda harcanıyor? Hangi donanımı kullandınız?

| Aşama | Süre |
|---|---|
| io | _X_ sn |
| landmarks | _X_ sn |
| fitting | _X_ sn |
| nose_refine | _X_ sn |
| texture | _X_ sn |
| export | _X_ sn |
| **Toplam** | **_X_ sn** |

- **Donanım:** _demo laptop: işlemci / GPU / RAM_.
- **Not:** süre ekranda gösterilir ve `metadata.json` içine yazılır.

## 8. Kullandığınız modellerin lisansları neler? Yüz fotoğraflarını nasıl korudunuz?

- **Lisanslar:** tablo README'de ve `THIRD_PARTY_LICENSES.md` içinde.
  - Ticari kullanıma kapalı olanlar işaretlidir: Ultralytics (AGPL-3.0) ve CelebA. Bu sınıflandırıcılar config ile kapatılabilir; çekirdek akış onlara bağlı değildir.
  - FLAME'in hazır doku verisi kullanılmadı.
- **Veri koruma:**
  - Fotoğraflar yerelde işlendi; bulut kullanılmadı.
  - Repoda gitignore ve pre-commit kancası var.
  - Kodlama asistanlarına yüz gösterilmedi.
  - Uygulamada "Verilerimi sil" düğmesi var.
  - Etkinlik sonunda `make purge` çalıştırılır.

## 9. (Ek) Kanat tabanını daraltınca kanat genişliği (al–al) neden değişmiyor?

- **Bilerek böyle:** her araç tek bir ölçümü değiştirir. FLAME modelinde ölçtük:
  - Kanat tabanı genişliği aracı −3 mm → kanat tabanı genişliği −3,00 mm; kanat genişliği (al–al) yalnız −0,03 mm.
  - Kanat açıklığı aracı ±2 mm → kanat genişliği (al–al) ±1,99 mm.
- **Neden:** ölçüm araca bire bir bağlı olunca kaydırıcıdaki mm değeri doğrudan doğrulanabilir (S5). İki ölçümü tek araçta bağlamak, klinik veriye dayanmayan bir oran uydurmayı gerektirirdi.
- **Klinikteki karşılığı:** taban daraltma genellikle al–al'ı da biraz küçültür. Bunu iki aracı birlikte kullanarak gösteriyoruz: önce kanat tabanı genişliği, sonra kanat açıklığı. Her biri kendi ölçümünü tam değer kadar değiştirir.
- **Daha fazla süreyle:** cerrahi tekniğe göre iki aracı birlikte süren hazır ayarlar.
