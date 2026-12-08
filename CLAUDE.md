# CLAUDE.md: Burun 3D asistan kuralları

Hackathon 6 Aralık 2026'da bitti. Proje artık Eren'in tek kişilik portföy çalışması; hedef en yüksek benzerlik. Bu kurallar her oturumda geçerlidir.

- **Aktif plan:** `docs/benzerlik_plani.md`. Oturum başında Durum bölümünü oku; faz bitince güncelle.
- **Hackathon planı (tarihçe):** `PLAN.md`.
- **Sözleşmeler:** `docs/api.md`, `docs/conventions.md`, `docs/change_json_schema.md`.

## 1. Git: doğrudan main'de çalışılır

Dal ve PR kullanılmaz (Eren, 8 Aralık). İş main'de yapılır ve main'e push edilir. `.claude/settings.json` kancaları oturum başında ve her tur sonunda ayrıca hatırlatır.

**Görev başında (herhangi bir dosyaya dokunmadan önce):**
1. `git fetch origin && git status -sb` çalıştır. main'de değilsen kullanıcıya söyle.
2. Gerideysen `git pull --rebase origin main` çalıştır (`make sync` aynısını yapar).
3. Commit edilmemiş değişiklik varsa önce ne yapılacağını kullanıcıya sor.

**Görev sonunda:**
1. İlgili testleri çalıştır. Push öncesi `make check` zorunlu.
2. Yalnız bu görevde değişen dosyaları ekle: `git add <dosyalar>`. **Asla** `git add -A` ya da `git add .` kullanma.
3. Commit mesajı Conventional Commits biçiminde, açıklaması Türkçe olsun. Örnek: `feat(deform): burun ucu çıkıklığı aracı`.
   - Benzerliği etkileyen bir değişiklikte Set B'deki fark (önce → sonra) commit mesajına yazılır.
   - Commit mesajlarına ve PR açıklamalarına **Claude imzası eklenmez**: `Co-Authored-By: Claude…` ya da `🤖 Generated with Claude Code` satırı olmaz. `.claude/settings.json` (attribution ayarı) ve `scripts/hooks/commit-msg` kancası bunu ayrıca garanti eder.
4. `git push origin main` çalıştır.
5. Kullanıcı istemedikçe commit ya da push yapma. Ama her görev sonunda **mutlaka hatırlat**.

**Yasaklar:**
- Kullanıcı açıkça istemedikçe dal ya da PR açmak.
- main'de `--force` ya da `--force-with-lease`. Push edilmiş geçmiş yeniden yazılmaz.
- Eren'in onayı olmadan `--no-verify`.

## 2. Tek geliştirici

Hackathondaki sahiplik tablosu kalktı; bütün dosyalar Eren'in. Sözleşmeler yine birlikte tutulur:
- `docs/api.md`, `backend/app/api/schemas.py` ve `frontend/src/api/types.ts` **aynı commit'te** birlikte güncellenir.
- `docs/conventions.md`, `docs/change_json_schema.md`, `shared/flame_regions.json` ya da `frontend/src/config/tools.ts` değişince `make check` çalıştırılır.
- Yeni bir Python ya da npm bağımlılığı eklemeden önce kullanıcıya sorulur. Lockfile (`backend/uv.lock`, `frontend/package-lock.json`) aynı commit'e girer.

## 3. Kişisel veri: KESİN kural

Yüz fotoğrafları kişisel veridir (Yarışma Raporu §10.4).

- `data/`, `submission/` ve tüm yüz fotoğraflarını ya da videolarını **asla açma, okuma, görüntüleme ya da özetleme**. Read aracıyla bir görüntüyü açmak onu buluta yüklemek demektir. Dosya adlarını listelemek serbesttir.
- Hata ayıklarken sayısal çıktı kullan: boyut, landmark sayısı, kayıp değeri, süre. Görsele kullanıcının kendisi bakar.
- Yüz verisini hiçbir dış servise göndermeyen kod yaz: API, Colab, Drive ya da pastebin olabilir.
- `data/` altındaki dosyaları ya da yüz içeren dosyaları commit etme. `scripts/hooks/pre-commit` de engeller.

## 4. Teknik kurallar

- **Birimler ve çerçeve:**
  - Model metre; arayüz mm ve derece.
  - +Y yukarı, +Z ileri, +X kişinin solu.
  - Yaw + = kamera kişinin sağında.
  - Ayrıntı: `docs/conventions.md`.
- **Arayüz metinleri** Türkçedir ve yalnız `frontend/src/i18n/tr.ts` içinde durur. Bileşene metin gömülmez.
- **Akış asla çökmemeli.**
  - Her aşamada try/except ve bir yedek yol olur (`docs/architecture.md`).
  - Hatalar kullanıcıya Türkçe `Issue` olarak döner (`backend/app/core/errors.py`).
- **Süre:** sınır yok, kalite önceliklidir. Ağır bir model ya da iterasyon eklerken süreyi yine ölç ve commit mesajına yaz; bu yalnız bilgi içindir.
- **Yasak:** ücretli ya da kapalı 3D üretim/rekonstrüksiyon API'si. Hackathonda yarışma kuralıydı; portföyde de geçerli.
- **Lisans:** yeni bir model ya da kütüphane eklenince `THIRD_PARTY_LICENSES.md` ve README'deki lisans tablosu güncellenir. Ticari kullanıma kapalıysa ✖ ile işaretlenir.
- **Kod stili:**
  - Python 3.11, ruff (satır 110), tip ipuçları. Ağır paketler (torch, mediapipe, open3d) fonksiyon içinde içe aktarılır.
  - TypeScript strict; tip içe aktarmaları `import type` ile yapılır.

## 5. Komutlar

```bash
make setup | setup-pipeline | models | dev | check | build | demo | sync | purge
cd backend && uv run pytest -q tests/test_health.py      # tek backend testi
cd frontend && npx vitest run src/config/tools.test.ts   # tek frontend testi
```
