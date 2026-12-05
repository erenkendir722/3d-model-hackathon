# Ultralytics sınıflandırıcıları (sahip: Ayhan)

Kritik yolda değil. MediaPipe'ın yakalayamadığı iki çekim koşulu için uyarı üretir (F2):

| Model | Sınıflar | CelebA etiketi | Kabul ölçütü |
|---|---|---|---|
| `gozluk` | var / yok | Eyeglasses | doğrulama doğruluğu ≥ %95 |
| `alin_kapali` | kapalı / açık | Bangs (+ istenirse Wearing_Hat) | doğrulama doğruluğu ≥ %90 |

## Adımlar

1. CelebA'yı Colab'da indir; Colab'ın ağı hızlı.
2. Veriyi hazırla: `prepare_celeba_cls.py` her model için dengeli 10k eğitim ve 2k doğrulama görüntüsü ayırır. Görüntüleri YOLO-cls klasör düzenine (`train/<sinif>/`, `val/<sinif>/`) yerleştirir ve ~100 MB'lık bir zip yapar.
3. Ultralytics platformunda veri setini yükle. YOLO-cls (n ya da s boyutu, 224 px) ile eğit. Hesaplar:
   - Ayhan: gözlük
   - Arda: alın kapalı
   - Anıl: yedek ya da deney
4. Çıktıyı (`.pt` ya da ONNX) `assets/weights/` klasörüne koy (gitignored).
5. Takım üyelerinin gözlüklü ve gözlüksüz fotoğraflarıyla elle test et.

## Bütçe ve lisans

- H100 yaklaşık 3 $/saattir. Hesap başına 5 $ yaklaşık 1,5 saat eder; 20 dakikalık bir iş yaklaşık 1 $ tutar. Okul e-postasıyla kayıt daha fazla kredi verebilir.
- Backend çıkarımı ONNX ve onnxruntime ile yapılabilir; böylece çalışma zamanında Ultralytics gerekmez. Karar Ayhan'da. Gerekirse `make setup-ml` çalıştır.
- Lisans: Ultralytics AGPL-3.0, CelebA yalnız ticari olmayan araştırma içindir. İkisi de README'de ✖ ile işaretli.
- `ml/datasets/` ve `ml/runs/` gitignored'dır. Veri setinde katılımcı yüzü yoktur.
