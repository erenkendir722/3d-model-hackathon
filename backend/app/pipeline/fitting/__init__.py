"""Çok açılı FLAME oturtma ve burun ince ayarı. Sahip: Ayhan.

Plan:
    multiview_fit.py  PnP başlatma → Adam (β, ψ, çene, görünüm başına R/t, odak f);
                      Huber reprojeksiyon kaybı; ağırlık: burun ×3, göz/dudak ×1,5, kontur ×0,5;
                      arkası dönük kontur noktaları maskelenir; iris (11,7 mm) ile metrik ölçek; kanonik hizalama
    nose_refine.py    burun maskesinde vertex ofsetleri + Laplace düzenlileştirme; ±90° profil silüeti chamfer kaybı
    losses.py         ortak kayıp fonksiyonları
Çıktı: vertices (5023, 3) metre + cameras [{view, K, R, t, width, height}] (OpenCV konvansiyonu).
"""
