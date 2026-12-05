# Ortak kurallar (sözleşme)

Değiştirmeden önce gruba duyurulur. Backend, frontend ve dokümanlar bu kurallara uyar.

## Koordinat çerçevesi ve birimler

**Birimler:** model **metre**, arayüz **mm** ve **derece** gösterir. Dönüşüm yalnız arayüz katmanında yapılır.

**Kanonik çerçeve:** sağ el kuralı, FLAME ile aynı.
- **+Y:** yukarı.
- **+Z:** ileri, yani yüzün baktığı yön.
- **+X:** kişinin solu. Ön görünümde bu, ekranın sağıdır.

**Hizalama:** oturtmadan sonra roll göz hattına, yaw orta düzleme, pitch yaklaşık Frankfort düzlemine göre ayarlanır. Orijin FLAME orijinidir; görüntüleyici hedefi `metadata.pivot` değerinden gelir.

**Açı işaretleri:**
- **Yaw +:** kamera kişinin **sağında**. "Sağ çapraz +45°" ve "Sağ profil +90°" böyle tanımlanır; PDF çizimleriyle aynıdır.
- **Pitch +:** kamera kişinin üstünde ve yukarıdan bakıyor. Bu, kişinin başını öne eğmesine denktir.

## Standart görünümler

Görünümler `frontend/src/three/cameraPresets.ts` içinde tanımlıdır.

| id | Etiket | Azimut | Yükseklik |
|---|---|---|---|
| `front` | Ön | 0° | 0° |
| `right45` | Sağ çapraz | +45° | 0° |
| `right90` | Sağ profil | +90° | 0° |
| `left45` | Sol çapraz | −45° | 0° |
| `left90` | Sol profil | −90° | 0° |
| `bottom` | Alt | 0° | −65° |

- Kamera konumu `x = −sin(az)·cos(el)·d`, `y = sin(el)·d`, `z = cos(az)·cos(el)·d` formülüyle hesaplanır. Up vektörü +Y'dir.
- Görüş açısı (FOV) ve mesafe sabittir. Öncesi ve sonrası **aynı kamerayla** çizilir.
- Fotoğraf alanlarının kimlikleri aynıdır: `front, right45, left45, right90, left90`.

## Burun araçları

Araçlar `frontend/src/config/tools.ts` içinde tanımlıdır.

**Değer tanımı:**
- Kaydırıcı değeri, **en büyük yer değiştirmeye** (mm) ya da açıya (°) eşittir.
- Genişlik araçlarında (`tip_width`, `alar_base_width`, `dorsum_width`, `alar_flare`) değer, **toplam genişlik değişimidir**; her tarafa değer/2 uygulanır.

**PDF §6.3 kuralları:**
- Bölge kenarına doğru yumuşak azalma.
- Simetrik araçlar iki tarafı eşit etkiler. Tek istisna eğrilik düzeltmedir.
- Aralığın sonunda bile anatomik olarak makul bir burun kalır.

| id | Araç | Birim, aralık | − yönü | + yönü | Referans görünüm |
|---|---|---|---|---|---|
| `dorsal_hump` | Burun sırtı kemeri | mm, −4 / +2 | kemeri azaltır | kemeri artırır | right90 |
| `tip_projection` | Burun ucu çıkıklığı | mm, ±4 | ucu yüze yaklaştırır | ucu uzaklaştırır | right90, bottom |
| `tip_rotation` | Burun ucu kalkıklığı | °, ±15 | aşağı döndürür | yukarı döndürür | right90 |
| `tip_width` | Burun ucu genişliği | mm, −3 / +1 | daraltır | genişletir | front, bottom |
| `alar_base_width` | Kanat tabanı genişliği | mm, −4 / +2 | daraltır | genişletir | front, bottom |
| `dorsum_width` | Burun sırtı genişliği | mm, ±2 | daraltır | genişletir | front |
| `radix` | Burun kökü | mm, ±3 | alçaltır | yükseltir | right90 |
| `nose_length` | Burun uzunluğu | mm, ±5 | kısaltır | uzatır | right90 |
| `columella` | Delikler arası köprü | mm, ±3 | yukarı kaldırır | aşağı indirir (daha görünür) | right90, bottom |
| `alar_flare` | Kanat açıklığı | mm, ±2 | azaltır | artırır | bottom, front |
| `deviation` | Eğrilik düzeltme | %, 0–100 | – | orta hatta çeker (100 = tam düz) | front |
| `supratip` | Uç üstü çukurluğu | mm, ±2 | derinleştirir | doldurur | right90, right45 |

"Profil" varsayılan olarak sağ profildir (`right90`). Listedeki ilk görünüm birincil görünümdür; araç seçilince kamera oraya geçer (F7).

## Veri düzeni (tamamı gitignored)

```
data/
├── dev/<kisi>/front.jpg, right45.jpg, left45.jpg, right90.jpg, left90.jpg, video.mp4
├── team/<isim>/...        # takımın kendi fotoğrafları (demo, slayt, video bunlarla)
├── test/kisi1..kisi3/     # 12:30'da verilen gizli test seti
└── runtime/<job_id>/      # uygulamanın geçici dosyaları (DELETE /api/jobs/{id} ile silinir)
submission/kisi1/kisi1_original.glb, kisi1_changes.json, kisi1_pafta.pdf, ...
```

- Fotoğraflar bu klasörlere kopyalanır. Klasörün adı kişi kodudur (`kisi1`); gerçek isim kullanılmaz.

## Kod ve git

- **Python:**
  - 3.11, ruff (satır 110), tip ipuçları.
  - Ağır paketler fonksiyon içinde içe aktarılır, böylece temel kurulumla da API açılır.
- **TypeScript:**
  - strict mod; tip içe aktarmaları `import type` ile yapılır.
  - Arayüz metinleri yalnız `src/i18n/tr.ts` içinde durur.
- **İsimlendirme:** kod tanımlayıcıları İngilizce; yorumlar ve arayüz Türkçe.
- **Dal adı:** `feat|fix|docs/<alan>-<is>`. Alanlar: api, fitting, texture, quality, ml, ui, viewer, deform, measure, compare, export, infra.
- **Commit:** Conventional Commits, Türkçe açıklama. Örnek: `fix(texture): dikişte renk sıçraması giderildi`.
