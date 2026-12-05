"""3D akış: io → landmarks/quality → fitting (+ nose_refine) → texture → export.

Akış asla çökmez: her aşamanın bir yedek yolu vardır (docs/architecture.md). Ağır modüller
(torch, mediapipe, open3d) yalnız fonksiyon içinde içe aktarılır; `make setup-backend` ile de API açılır.
"""
