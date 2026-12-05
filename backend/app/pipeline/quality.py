"""Fotoğraf uygunluk kontrolleri (F2). Sahip: Ayhan. Mesaj kodları: core/errors.py.

Plan:
    check(image_rgb, slot, observation) -> list[Issue]
        Hata:  FACE_NOT_FOUND, MULTIPLE_FACES, WRONG_POSE (ön |yaw| ≤ 15°, çapraz 25–65° doğru yönde,
               profil ≥ 70°), SWAPPED_SIDES
        Uyarı: BLURRY (yüz kırpıntısında Laplacian varyansı), BAD_LIGHTING (parlaklık, sol/sağ fark),
               FACE_TOO_SMALL (yüz yüksekliği < görüntünün %30'u), NOT_NEUTRAL (blendshape),
               GLASSES / FOREHEAD_COVERED (YOLO-cls; BURUN_ENABLE_CLASSIFIERS=false ise saç maskesi yedeği)
Eşikler dev set ile ayarlanır.
"""
