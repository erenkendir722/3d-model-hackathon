# Backend: FastAPI + 3D akış

Sahipler: **Eren** (API, iş yönetimi, doku, dışa aktarma) · **Ayhan** (landmark, kalite kontrolü, FLAME oturtma, burun ince ayarı).

## Komutlar (repo kökünden)

```bash
make setup-backend    # temel bağımlılıklar (FastAPI vb.)
make setup-pipeline   # + torch, mediapipe, open3d, opencv ...
make backend          # http://localhost:8000  (API dokümanı: /docs)
make test-backend     # pytest
```

Bağımlılık eklemek: `uv add <paket>` yalnız **Eren** çalıştırır (`uv.lock` çakışmasın). İhtiyacını gruba yaz.

## Yapı

```
app/
├── main.py, config.py          # uygulama, ayarlar (BURUN_* ortam değişkenleri)      [Eren]
├── api/                        # routes_*.py + schemas.py (sözleşme: docs/api.md)   [Eren]
├── core/                       # jobs, timing, errors (Türkçe mesajlar)             [Eren]
└── pipeline/
    ├── orchestrator.py, io.py, export.py, texture/                                  [Eren]
    └── landmarks.py, quality.py, segmentation.py, flame/, fitting/                  [Ayhan]
tests/
```

Cihaz `BURUN_DEVICE=auto` ile otomatik seçilir: CUDA → MPS → CPU. Akış CPU'da da 60 sn altında çalışacak şekilde tasarlanır.
