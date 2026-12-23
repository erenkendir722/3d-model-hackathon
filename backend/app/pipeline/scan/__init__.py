"""Faz 2 (Yol 2): videodan tarama ve FLAME kaydı (docs/benzerlik_plani.md §5, Faz 2). Sahip: Eren.

    colmap.py   COLMAP'i sabit sürümlü Docker imajında çalıştırır: ağsız, kullanıcının kimliğiyle, yalnız iş
                klasörü bağlı. Docker ya da GPU yoksa tarama yapılmaz; akış Yol 1'de (fotoğraflardan oturtma) kalır.
    run.py      hepsi tek çağrıda, yarıda kalırsa kaldığı adımdan (`make scan`).
    frames.py   kare seçimi: zamanda eşit aralık, başın arkasında daha sık; her aralıkta en net kare (2.2).
    masks.py    baş ve boyun maskeleri; kıyafet ve arka plan dışarıda (2.3).
    sfm.py      kamera pozları: CPU'da SIFT, komşu kare ve turlar arası çiftler, artımlı SfM; özellikler yalnız baştan (2.4).
    dense.py    yoğun yüzey: PatchMatch, birleştirme, baş maskesi oylaması, Poisson (2.5).
    align.py    taramayı FLAME çerçevesine hizalama: yüz noktalarının üçgenlemesi ve Umeyama (2.6).
    points.py   yoğun noktalar ve nokta başına saç oyu (2.8).
    hair.py     saç: taramanın saç yüzeyi ve güveni, başın arka köşelerini saçın altına alma, kafa derisinin üstünde
                kalınlık katmanı, renk (2.8).

Tarama isteğe bağlıdır: bileşen denetimine (/api/health) girmez; `make doctor` ayrı bir satırda söyler.
"""
