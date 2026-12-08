# Demo makinesi ve teslim kontrol listesi

- **Sahip:** Eren.
- **Kaynak:** `PLAN.md` §6 (saatler) ve §10 (test günü protokolü). Saatler ya da kurallar değişirse önce plan güncellenir, sonra bu liste.
- **Kullanım:** her maddeyi yapan kişi kutuyu işaretler ve gruba yazar. Kişisel veri kuralları (`CLAUDE.md` §3) her adımda geçerlidir.

## 1. Demo makinesi hazırlığı (CP3'e kadar, 01:00)

- [ ] **Kurulum:**
  - [ ] Repo klonlandı.
  - [ ] `make setup`, `make setup-pipeline`, `make setup-ml` ve `make models` çalıştırıldı. `make setup-pipeline` şarttır; temel kurulum yalnız yedek yolu çalıştırır. `make setup-ml` de demo ve yedek makinede şarttır: YOLO-pose ultralytics ister.
  - [ ] Windows'ta `make` yoksa aynı komutlar Git Bash'te elle çalıştırılır (Makefile'daki satırlar).
- [ ] **Model dosyaları:**
  - [ ] FLAME 2023 Open dosyaları `assets/flame/` altında. Dosya resmi siteden indirilmiş olmalı; Hugging Face aynalarındaki `generic_model.pkl` kullanılmaz (`PLAN.md` §12).
  - [ ] **Zorunlu:** `assets/weights/best_pose.pt` yerinde (Ayhan elden paylaşır) ve `.env`'de `BURUN_ENABLE_CLASSIFIERS=false` yok. Gerçek ±90° profilde MediaPipe yüz bulamaz; profil noktalarını yalnız YOLO-pose verir. Dosya yoksa profiller oturtmaya girmez, burun ince ayarı tahmini kameraya kalır (A3). Bu sessizdir: uyarı çıkmaz, akış yine çalışır. Kontrol:
    ```bash
    cd backend && uv run python -c "from app.pipeline.landmarks import _get_yolo_pose as g; print('YOLO-pose', 'hazır' if g() else 'YOK')"
    ```
  - [ ] `best_seg.pt` isteğe bağlıdır; yoksa akış yine çalışır.
- [ ] **Sunucu:**
  - [ ] `make demo` → http://localhost:8000 açılıyor.
  - [ ] `/api/health` yanıtında `device` beklenen cihaz: NVIDIA'da `cuda`, Mac'te `mps`.
  - [ ] Windows + NVIDIA'da `cpu` görünüyorsa CUDA'lı torch kurulmamıştır (`PLAN.md` §13). Bu tek başına sorun değildir: oturtma ve ince ayar `device`'tan bağımsız CPU'da koşar (`multiview_fit.py`, `FITTING_DEVICE`); R1'in 9 turu `cpu` ile geçti. Test günü torch yeniden kurulmaz.
- [x] **Süre ölçümü:** dev setinden en az 3 kişiyle ölçülür. Çıktı yalnız sayıdır; gruba olduğu gibi yapıştırılabilir.
  ```bash
  make timing GIRDI=data/dev/<kisi>                              # aşama süreleri
  make demo   # ayrı terminalde, sonra:
  make timing GIRDI=data/dev/<kisi> SUNUCU=http://127.0.0.1:8000 # yükleme dahil uçtan uca
  ```
  - Windows'ta `make` yoksa: `cd backend` ve `uv run python ../scripts/demo_timing.py <klasör> [--server URL]`.
  - **Karar ölçütü:** süre hedefi yok, kalite önceliklidir. Tek kesin sınır yarışmanın 10 dk kuralıdır (Kişi 1 çıkmazsa sıfır puan).
  - En kötü toplam bu sınıra rahat pay bırakmıyorsa sırayla şunlar denenir:
    1. `BURUN_TEXTURE_SIZE=1024`.
    2. `BURUN_VIDEO_MAX_FRAMES=12` (video aday kare sayısı; varsayılan 24).
    3. İterasyonları azaltmak.
  - Sonuç `--json` ile kaydedilir ve makineler karşılaştırılır.
- [ ] **Telefon dosyaları:** dev setinde HEIC fotoğraf ve dikey çekilmiş MOV/MP4 video denendi. Model dik çıkıyor; `video karesi` sayısı 0'dan büyük.
- [ ] **Yedek makine:** aynı etikette kuruldu ve ölçüldü.
- [ ] **Makine ayarları:**
  - [ ] Şarj kablosu takılı, uyku kapalı.
  - [ ] Bildirimler kapalı; kayıtta kişisel bildirim görünmemeli.
  - [ ] Gereksiz uygulamalar kapalı.

## 2. Prova R1 (08:30): 3 dev kişisiyle tam protokol ve süreler

- **Nerede:** demo makinesinde (aday: Ayhan'ın RTX 4060'lı laptop'u). FLAME dosyası ve dev seti yalnız orada; Eren'in Mac'inde `assets/flame/` ve `data/dev/` boş.
- **Amaç:** 10 dk sınırını gerçek akışla doğrulamak, rapor §5.1–§5.2 ve sunum slayt 2 için sayıları almak, doku bayraklarının varsayılanına karar vermek.

- [ ] **Hazırlık:**
  - [ ] `git switch main && git pull --rebase origin main`; bağımlılık değiştiyse `make setup-pipeline`.
  - [ ] `make check` geçti. FLAME'li makinede `test_full_flow` da geçmeli (#54).
  - [ ] `.env`'de doku ayarları varsayılanda: `BURUN_TEXTURE_SIZE=2048`, `BURUN_TEXTURE_EQUALIZE` ve `BURUN_TEXTURE_MULTIBAND` silinmiş ya da `false`.
- [x] **Süre ölçümü (her dev kişisi için; yalnız sayı yazar, dosya adı ya da görüntü yazmaz):**
  ```bash
  cd backend
  mkdir -p ../docs/report/olcum
  uv run python ../scripts/demo_timing.py ../data/dev/<kisi1> --runs 3 --json ../docs/report/olcum/r1_k1.json
  uv run python ../scripts/demo_timing.py ../data/dev/<kisi2> --runs 3 --json ../docs/report/olcum/r1_k2.json
  uv run python ../scripts/demo_timing.py ../data/dev/<kisi3> --runs 3 --json ../docs/report/olcum/r1_k3.json
  uv run python ../scripts/timing_to_report.py ../docs/report/olcum/r1_k{1,2,3}.json   # rapor tabloları
  ```
  - Kişi 1 için bir kez de uçtan uca (yükleme ve indirme dahil, F18): `make demo` açıkken `--server http://127.0.0.1:8000` ekleyip `r1_k1_sunucu.json`.
  - JSON'lar yalnız sayı ve kod taşır; commit edilebilir. Çıktıyı gruba olduğu gibi yapıştırın.
- [ ] **Doku bayrakları (A/B, Kişi 1):** aynı komut, önce `BURUN_TEXTURE_EQUALIZE=true`, sonra buna ek olarak `BURUN_TEXTURE_MULTIBAND=true` ile (`--runs 1`). `texture` aşamasının süresi not edilir. Görsele yalnız Eren bakar; varsayılanlara o karar verir.
- [ ] **Tam protokol (arayüzle, §4'teki adımlar):** OBS kaydı 1 dk denenir (saniyeli saat görünüyor mu?). Kişi 1–3 için toplu bırak → Oluştur → 2–3 araç → dışa aktar (GLB, OBJ zip, JSON, pafta). Dosyalar açılıyor mu? Ardından deneme çıktıları ve kaydı silinir.
- [ ] **Karar:** en kötü toplam 300 sn'yi geçerse §1'deki sıra uygulanır (1024 doku, video 12 kare, iterasyon). Hiçbir tur başarısız olmamalı; olursa hata kodu gruba yazılır.
- [x] **Kayıt:** sayılar rapor §1, §5.1, §5.2'ye (`_X_`) ve sunum slayt 2/6'ya işlenir; bu listede §1 "Süre ölçümü" kutusu işaretlenir.

## 3. Test öncesi (12:00–12:25)

- [ ] **Sürüm:**
  - [ ] `v1.0.0` etiketi push edildi.
  - [ ] Demo makinesi ve yedek makine bu etikette (`git describe --tags`).
  - [ ] `make check` geçti.
- [ ] **Sunucu:**
  - [ ] Sunucu yeniden başlatıldı.
  - [ ] Isınma bitti; günlükte `ısınma bitti` satırı görünüyor.
  - [ ] Ardından bir dev kişisiyle tam tur yapıldı.
- [ ] **Klasörler:**
  - [ ] `data/runtime/` boş.
  - [ ] `data/test/kisi1`, `kisi2` ve `kisi3` klasörleri hazır ve boş.
  - [ ] `submission/` boş.
- [ ] **Ekran kaydı (OBS):**
  - [ ] Ayarlar: 1920×1080 ya da 1440×900, 30 fps, ~2500 kbps, MP4.
  - [ ] Saniyeli saat ekranda görünüyor:
    - macOS: Sistem Ayarları → Denetim Merkezi → Saat Seçenekleri → "Saati saniyeli göster".
    - Windows 11: Ayarlar → Kişiselleştirme → Görev çubuğu → "Sistem tepsisi saatinde saniyeleri göster".
  - [ ] Uygulama başlığındaki canlı saat de kayıtta görünüyor.
- [ ] **Ağ:** telefondan hotspot hazır.

## 4. Test üretimi (12:25–12:50)

- [ ] 12:25'te kayıt başladı.
- [ ] 12:30'da gelen veriler `data/test/kisi1..3` klasörlerine kopyalandı. Başka bir yere (Masaüstü, İndirilenler) kopyalanmaz.
- [ ] **Kişi 1:**
  1. Dosyaların hepsini toplu bırak.
  2. Uyarılara bak. Kırmızı uyarı yanlış alarm olabilir; fotoğrafı değiştirmek zaman kaybettirir.
  3. Oluştur'a bas; süre rozetinin göründüğünü kontrol et.
  4. 2–3 araç uygula.
  5. Dışa aktar: GLB (+ OBJ/MTL/PNG zip), değişiklik JSON'u, pafta.
- [ ] Kişi 2 ve Kişi 3 için aynı adımlar.
- [ ] Her kişinin çıktısı `submission/kisiN/` altında toplandı.
- [ ] Kayıt durduruldu. Dosya 2 GB'tan, toplam 6 GB'tan küçük.
- **B planı (öneri, Eren onaylar):** Kişi 1'in modeli 10 dakikada çıkmazsa takım puan alamaz.
  - Bir deneme 2 dakikayı geçerse sunucu yeniden başlatılır ve tekrar denenir.
  - Olmazsa aynı veriyle yedek makineye geçilir. Kayıt açık kalır.

## 5. Teslim (13:00, panel kapanmadan)

Panel: hackathon.prosicht.com. Takım kodu 7QNBK (PDF "6 karakter" diyor; organizasyona teyit ettirilecek).

- [ ] Ekran kaydı (üretim kaydı).
- [ ] Her test kişisi için GLB (+ doku) ve değişiklik JSON'u.
- [ ] Repo linki. Repo public yapılmadan önce geçmişte kişisel veri olmadığı doğrulanır; aşağıdaki komut boş dönmelidir:
  ```bash
  git log --all --name-only --format= | grep -iE '^(data|submission)/|\.(jpe?g|png|heic|heif|webp|mp4|mov|m4v)$' | sort -u
  ```
- [ ] README: kurulum, donanım, modeller ve lisanslar, mimari.
- [ ] `THIRD_PARTY_LICENSES.md` ve README lisans tablosu güncel. Akışa giren her model ve veri seti listede; ticari kullanıma kapalı olanlar ✖ ile işaretli.
- [ ] Demo videosu (2–3 dk).
- [ ] Sunum (5–7 slayt, PDF/PPTX). Ölçülen süreler ve lisans slaytı içinde.
- [ ] Proje raporu (PDF). Format organizasyondan bekleniyor.
- [ ] Yükleme onayının ekran görüntüsü alındı.

## 6. Etkinlik sonu

- [ ] `make purge` çalıştırıldı: demo makinesinde, yedek makinede ve herkesin laptop'unda.
- [ ] Elle silinenler:
  - [ ] Colab/Drive kopyaları
  - [ ] İndirilenler klasörü
  - [ ] Telefon galerileri
  - [ ] Sohbet uygulamalarındaki kopyalar
