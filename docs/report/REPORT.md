# Proje Raporu: Fotoğraftan Kişiye Özgü 3D Burun Simülasyonu

Sahip: Eren (07:30–12:00). Teslim biçimi PDF'tir: `docs/report/` altında üretilir ve gitignored'dır.

## 1. Özet
Problem, çözüm ve sonuç tek paragrafta. Ölçülen süre ve donanım burada da yer alır.

## 2. Problem ve hedefler
- Yarışma isterleri F1–F19.
- Başarı ölçütleri: benzerlik, araçlar, karşılaştırma, hız.

## 3. Yöntem
1. **Girdi ve uygunluk kontrolü:** MediaPipe ve kendi eğittiğimiz sınıflandırıcılar.
2. **Çok açılı FLAME oturtma:** kayıp fonksiyonu, ağırlıklar, iris ile ölçek, kanonik hizalama.
3. **Burun ince ayarı:** profil silüeti ve vertex ofsetleri.
4. **Doku:** görünürlük, ağırlıklar, renk eşitleme, çok bantlı harmanlama.
5. **Deformasyon araçları:** ağırlık ve yön alanları, birim tamlığı, simetri.
6. **Karşılaştırma:** 6 görünüm, perde, ölçümler, fark haritası, bindirme, pafta.

## 4. Uygulama
Mimari, teknoloji yığını ve API (`docs/architecture.md`, `docs/api.md`).

## 5. Sonuçlar
- Kişi 1–3: üretim süreleri, ekran görüntüleri, gözlemler.
- Aşama süreleri tablosu; donanım.
- Profil kontur hatası (mm) ve mm doğruluğu testleri.

## 6. Lisanslar ve kişisel veri
README tablosu ve `THIRD_PARTY_LICENSES.md` özeti. Veri koruma önlemleri.

## 7. Sınırlar ve gelecek çalışmalar

## 8. Takım ve görev dağılımı

## Kaynakça
FLAME (Li vd., 2017), MediaPipe, Ultralytics, CelebA.
