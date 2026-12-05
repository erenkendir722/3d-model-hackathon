# Frontend: Vite + React + TypeScript + three.js (R3F) + Mantine

Sahipler: **Arda** (uygulama kabuğu, ekranlar, metinler, paketler) · **Anıl** (3D görüntüleyici, araç motoru, ölçümler).

## Komutlar (repo kökünden)

```bash
make setup-frontend   # npm ci (package-lock.json'dan)
make frontend         # http://localhost:5173  (/api → localhost:8000 proxy)
make test-frontend    # tsc + vitest
make build            # dist/ (make demo bunu FastAPI ile sunar)
```

Yeni npm paketi gerekiyorsa Arda'ya söyle. `package-lock.json` çakışmasın diye paketleri yalnız Arda kurar.

## Yapı

```
src/
├── app/            # uygulama kabuğu, sayfa akışı                         [Arda]
├── api/            # client.ts, types.ts (backend schemas.py aynası)      [Arda]
├── state/          # zustand: araç değerleri, geri al/ileri al            [Arda]
├── i18n/tr.ts      # TÜM arayüz metinleri                                 [Arda]
├── styles/  components/                                                   [Arda]
├── features/upload, editor, compare, export, pafta                        [Arda]
├── features/deform, measure, heatmap, overlay                             [Anıl]
├── three/          # HeadViewer, cameraPresets (6 görünüm)                [Anıl]
├── config/tools.ts # 12 araç tablosu (paylaşılan sözleşme)                [Anıl]
└── dev/            # RegionPicker (yalnız geliştirme)                     [Anıl]
```

Kurallar:
- Birim, çerçeve ve görünümler `docs/conventions.md`'de.
- API sözleşmesi `docs/api.md`'de.
- Metinler yalnız `i18n/tr.ts` içinde.
- Testler `*.test.ts` dosyalarında, vitest ile.
