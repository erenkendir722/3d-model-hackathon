"""Faz 2 (Yol 2): videodan tarama ve FLAME kaydı (docs/benzerlik_plani.md §5, Faz 2). Sahip: Eren.

    colmap.py   COLMAP'i sabit sürümlü Docker imajında çalıştırır: ağsız, kullanıcının kimliğiyle, yalnız iş
                klasörü bağlı. Docker ya da GPU yoksa tarama yapılmaz; akış Yol 1'de (fotoğraflardan oturtma) kalır.
    frames.py   kare seçimi: baş dönüş açısı boyunca eşit aralık, her aralıkta en net kare (2.2).
    masks.py    baş ve boyun maskeleri; kıyafet ve arka plan dışarıda (2.3).
    sfm.py      kamera pozları: CPU'da SIFT, sıralı eşleme, artımlı SfM; özellikler yalnız baştan (2.4).
    dense.py    yoğun yüzey: PatchMatch, birleştirme, baş maskesi oylaması, Poisson (2.5).
    align.py    taramayı FLAME çerçevesine hizalama: yüz noktalarının üçgenlemesi ve Umeyama (2.6).
    register.py FLAME'i taramaya kayıt: şekil, dudak (alt yüz ifadesi), ofset, yüz noktaları; kafa derisi saçın
                altında (2.7, 2.7b, 2.8).
    hair.py     saç: taramanın saç yüzeyi ve güveni, kafa derisinin üstünde kalınlık katmanı, renk (2.8).

Tarama isteğe bağlıdır: bileşen denetimine (/api/health) girmez; `make doctor` ayrı bir satırda söyler.
"""
