# CLAUDE.md: Burun 3D asistan kuralları

Bu repo 4 kişilik bir hackathon takımına ait: Eren (kaptan), Ayhan, Arda, Anıl. Herkes Claude Code kullanıyor. Bu kurallar her oturumda geçerlidir.

- **Kod dondurma:** 6 Aralık 2026 **12:30**.
- **Plan:** `PLAN.md`.
- **Sözleşmeler:** `docs/api.md`, `docs/conventions.md`, `docs/change_json_schema.md`.

## 1. Git senkronu: HER görevde zorunlu

Amaç: 4 kişi aynı anda çalışırken çakışma yaşamamak. `.claude/settings.json` kancaları oturum başında ve her tur sonunda ayrıca hatırlatır.

**Görev başında (herhangi bir dosyaya dokunmadan önce):**
1. `git fetch origin && git status -sb` çalıştır.
2. Geride ya da ayrışmışsa kullanıcıyı uyar ve senkron et:
   - main'de: `git pull --rebase origin main`
   - kendi dalında: `make sync` (= origin/main üzerine rebase)
   - Commit edilmemiş değişiklik varsa önce ne yapılacağını kullanıcıya sor.
3. main'deysen işe başlamadan dal aç: `git switch -c feat/<alan>-<is>`.
   - Alanlar: api, fitting, texture, quality, ml, ui, viewer, deform, measure, compare, export, infra.

**Görev sonunda:**
1. İlgili testleri çalıştır. PR öncesi `make check` zorunlu.
2. Yalnız bu görevde değişen dosyaları ekle: `git add <dosyalar>`. **Asla** `git add -A` ya da `git add .` kullanma.
3. Commit mesajı Conventional Commits biçiminde, açıklaması Türkçe olsun. Örnek: `feat(deform): burun ucu çıkıklığı aracı`.
   - Commit mesajlarına ve PR açıklamalarına **Claude imzası eklenmez**: `Co-Authored-By: Claude…` ya da `🤖 Generated with Claude Code` satırı olmaz. `.claude/settings.json` (attribution ayarı) ve `scripts/hooks/commit-msg` kancası bunu ayrıca garanti eder.
4. `git push -u origin HEAD` çalıştır. Ardından PR açılmasını hatırlat (gh varsa `gh pr create`) ve gruba "PR #N hazır" yazılmasını öner.
5. Kullanıcı istemedikçe commit ya da push yapma. Ama her görev sonunda **mutlaka hatırlat**.

**Yasaklar:**
- main'e doğrudan push.
- `--force`. Yalnız `--force-with-lease`, yalnız kendi dalında.
- Başkasının dalını rebase etmek.
- Eren'in onayı olmadan `--no-verify`.
- Lockfile'ı sahibinden habersiz değiştirmek.

**Merge kuralları:**
- PR'ları Eren squash ile merge eder. 05:00–07:30 arası Ayhan merge eder.
- 10:30 özellik dondurmasından sonra yalnız hata düzeltmesi yapılır.

## 2. Sahiplik

Kullanıcıyı `git config user.name` ile tanı. Başkasının alanındaki bir dosyayı değiştirmeden önce uyar ve sahibine sorulmasını öner.

| Sahip | Alan |
|---|---|
| **Eren** | `backend/app/{main,config}.py`, `backend/app/api/`, `backend/app/core/`, `backend/app/pipeline/{orchestrator,io,export}.py`, `backend/app/pipeline/texture/`, `notebooks/`, `scripts/` (benchmark hariç), `docs/`, `README.md`, `PLAN.md`, `THIRD_PARTY_LICENSES.md`, `backend/pyproject.toml`, `backend/uv.lock` |
| **Ayhan** | `backend/app/pipeline/{landmarks,quality,segmentation}.py`, `backend/app/pipeline/flame/`, `backend/app/pipeline/fitting/`, `ml/`, `scripts/benchmark_pipeline.py` |
| **Arda** | `frontend/{package.json,package-lock.json,vite.config.ts,index.html}`, `frontend/public/`, `frontend/src/{app,api,state,i18n,styles,components}/`, `frontend/src/features/{upload,editor,compare,export,pafta}/` |
| **Anıl** | `frontend/src/three/`, `frontend/src/config/tools.ts`, `frontend/src/features/{deform,measure,heatmap,overlay}/`, `frontend/src/dev/`, `shared/flame_regions.json` |

**Paylaşılan sözleşmeler.** Değiştirmeden önce gruba duyurulur.
- `docs/api.md`, `backend/app/api/schemas.py` ve `frontend/src/api/types.ts` **aynı PR'da** birlikte güncellenir.
- `docs/conventions.md`, `docs/change_json_schema.md`, `shared/flame_regions.json`, `frontend/src/config/tools.ts`.

**Yeni bağımlılık:**
- Python paketleri için Eren'e söylenir; `uv add` yalnız Eren'de.
- npm paketleri için Arda'ya söylenir; `npm install <paket>` yalnız Arda'da.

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
- **Akış asla çökmemeli.** Kişi 1'in modeli çıkmazsa takım puan alamaz.
  - Her aşamada try/except ve bir yedek yol olur (`docs/architecture.md`).
  - Hatalar kullanıcıya Türkçe `Issue` olarak döner (`backend/app/core/errors.py`).
- **Süre:** hız bütçesi yok (6 Aralık 02:00 kararı), kalite önceliklidir. Tek kesin sınır yarışma kuralıdır: her kişinin modeli 10 dk içinde çıkmalı. Ağır bir model ya da iterasyon eklerken süreyi yine ölç ve PR açıklamasına yaz; bu yalnız bilgi içindir.
- **Yasak:** ücretli ya da kapalı 3D üretim/rekonstrüksiyon API'si. Bu yarışma kuralıdır.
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
