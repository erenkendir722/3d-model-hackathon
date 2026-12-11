"""Faz 2 (Yol 2): videodan tarama ve FLAME kaydı (docs/benzerlik_plani.md §5, Faz 2). Sahip: Eren.

    colmap.py   COLMAP'i sabit sürümlü Docker imajında çalıştırır: ağsız, kullanıcının kimliğiyle, yalnız iş
                klasörü bağlı. Docker ya da GPU yoksa tarama yapılmaz; akış Yol 1'de (fotoğraflardan oturtma) kalır.

Tarama isteğe bağlıdır: bileşen denetimine (/api/health) girmez; `make doctor` ayrı bir satırda söyler.
"""
