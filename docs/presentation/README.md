# Sunum (5 dk, 7 slayt)

Sahipler: Eren (anlatım) ve Arda (görseller). Demoyu Anıl sürer, teknik soruları Ayhan cevaplar.

⚠ Bu klasördeki sunum dosyaları (PPTX, PDF, ekran görüntüleri) yüz içerebildiği için **gitignored**'dır. Yalnız bu README commit edilir. Slaytlarda yalnız takım üyelerinin kendi fotoğrafları kullanılır.

## Slayt planı

1. Problem, tek cümlelik çözümümüz ve öncesi/sonrası görseli.
2. Akış ve mimari, aşama süreleri ("uçtan uca X sn, donanım: …").
3. Kişiye özgü burun ve doku: çok açılı noktalar, profil silüeti ve video; bindirme görseli; kontur hatası (mm).
4. 12 araç ve mm doğrulaması; ölçüm çizgileri, fark haritası, pafta.
5. Gizli test sonuçları: Kişi 1–3 süreleri ve ekran görüntüleri.
6. Lisanslar, donanım ve kişisel veri koruması.
7. Sınırlar ve sonraki adımlar.

## Konuşma metni ve süre (toplam 5:00, 30 sn pay)

Rakamlar rapordan gelir (`docs/report/REPORT.md`); `_X_` yerleri Prova R1'den (08:30) ve gizli testten sonra doldurulur. Anlatım Eren'de, canlı demoda Anıl.

| Saat | Slayt | Söylenecek |
|---|---|---|
| 0:00–0:30 | **1. Problem** | Rinoplasti danışmanlığında hasta sonucu kendi yüzünde görmek ister. Telefonla çekilmiş 3 fotoğraftan kişinin **kendi** burnunu taşıyan, mm ile düzenlenebilen dokulu bir 3D kafa üretiyoruz. Her şey yerel makinede çalışıyor. |
| 0:30–1:10 | **2. Akış** | Fotoğraf → MediaPipe 478 nokta → tüm açılarda birlikte FLAME oturtma; metrik ölçek iris çapından (11,7 mm) → burun ince ayarı → UV doku → GLB. Demo makinesinde (Windows dizüstü, yalnız CPU) Kişi 1'in modeli ~14 sn'de çıkıyor, en kötü tur ~23 sn; sınır 10 dk. Her aşamanın yedek yolu var; akış çökmez. |
| 1:10–1:50 | **3. Kişiye özgü burun ve doku** | FLAME burnu ortalamaya çeker. Biz burun vertex'lerini profil silüetine ve yoğun burun noktalarına ayrıca oturtuyoruz: profil kontur hatası _X_ mm (ince ayar öncesi _X_ mm). Bindirme görseli: model fotoğrafın kendi kamerasından çiziliyor. Doku: görünürlük ve açı ağırlığı, görünümler arası renk eşitleme. |
| 1:50–3:20 | **Canlı demo (Anıl)** | Toplu bırak → uyarılar → Oluştur (süre rozeti) → uç çıkıklığı +2 mm, kanat tabanı −2 mm → ölçüm panelinde Δ = kaydırıcı → karşılaştırma: perde ve fark haritası → pafta. Demo aksarsa video yedeği. |
| 3:20–3:45 | **4. 12 araç ve mm doğruluğu** | Her araç tek bir ölçümü değiştirir; en büyük yer değiştirme kaydırıcı değerine ±%1 içinde eşit (birim testleri). Örnek: kanat tabanı −3 mm → kanat tabanı −3,00 mm, al–al yalnız −0,03 mm. |
| 3:45–4:10 | **5. Gizli test** | Kişi 1–3 süreleri: _X_ / _X_ / _X_ sn. Ekran görüntüleri (yalnız izinli görseller). |
| 4:10–4:30 | **6. Lisans ve kişisel veri** | Ücretli ya da kapalı 3D API yok. Çekirdek ticari kullanıma açık: MediaPipe (Apache-2.0), FLAME 2023 Open (CC-BY-4.0). ✖ olanlar (YOLO26 AGPL, eğitim verileri) bir ayarla kapanır. Fotoğraflar makineden çıkmaz; "Verilerimi sil" ve etkinlik sonunda `make purge`. |
| 4:30–4:45 | **7. Sınırlar** | Saç hacmi yok, ışık dokuya gömülü, ölçek iris varsayımına bağlı (±%5). Sonraki adım: fotometrik ince ayar ve ışık ayrıştırma. |

**Doldurulacaklar ve kaynakları**
- Slayt 2: donanım ve süre → `scripts/timing_to_report.py` çıktısı (R1, `docs/teslim_kontrol.md` §2).
- Slayt 3: profil kontur hatası → Ayhan (rapor §5.3).
- Slayt 5: gizli test süreleri → 13:00–13:25 arasında, üretim kaydından ve arayüzdeki süre rozetinden.

## Akış ve provalar

- Canlı demo ~90 sn sürer; yedek olarak demo videosu (2–3 dk) hazır bekler.
- Kronometreli sunum provası: 11:00 ve 13:15. Test protokolü provaları ayrıdır: R1 08:30, R2 10:45, R3 11:45 (`PLAN.md` §6).
- Jüri soruları için: `docs/jury_qa.md`.
