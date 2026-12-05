"""Doku: fotoğrafların FLAME UV'sine izdüşümü ve harmanlanması (F4). Sahip: Eren.

Plan:
    uv_raster.py   bir kerelik ön hesap: 2048² texel → üçgen + barycentric (assets/precomputed/)
    projection.py  texel 3D noktası/normali → her görünüme izdüşüm; görünürlük (Open3D RaycastingScene);
                   ağırlık = görünürlük × max(0, n·v)^k × aşındırılmış kişi maskesi × kenar sönümü
    blending.py    renk eşitleme → v1 ağırlıklı ortalama, v2 Laplacian piramidi; push-pull dolgu; 8 px padding
"""
