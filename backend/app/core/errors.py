"""Kullanıcıya gösterilen uyarı/hata kodları ve Türkçe mesajları.

Arayüz önce frontend/src/i18n/tr.ts içindeki metni gösterir; buradaki mesaj yedektir.
Yeni kod eklerken docs/api.md tablosunu ve tr.ts'yi de güncelle.
"""

from app.api.schemas import Issue, Severity

MESSAGES: dict[str, tuple[Severity, str]] = {
    "MISSING_PHOTO": ("error", "Zorunlu fotoğraflardan biri eksik. Ön, sağ çapraz ve sol çapraz fotoğrafları gerekli."),
    "UNSUPPORTED_FILE": ("error", "Bu dosya türü desteklenmiyor. JPG, PNG ya da HEIC fotoğraf; MP4 ya da MOV video yükleyin."),
    "FACE_NOT_FOUND": ("error", "Fotoğrafta yüz bulunamadı. Yüzün net göründüğü ve kadrajın ortasında olduğu bir fotoğraf yükleyin."),
    "MULTIPLE_FACES": ("error", "Fotoğrafta birden fazla yüz var. Yalnızca tek kişinin göründüğü bir fotoğraf yükleyin."),
    "WRONG_POSE": ("error", "Fotoğrafın açısı bu alana uymuyor. Örnek çizimdeki gibi çekilmiş bir fotoğraf yükleyin."),
    "SWAPPED_SIDES": ("error", "Sağ ve sol çapraz fotoğraflar yer değiştirmiş görünüyor. Yerlerini değiştirelim mi?"),
    "BLURRY": ("warning", "Fotoğraf bulanık görünüyor. Daha net bir fotoğraf sonucu iyileştirir."),
    "BAD_LIGHTING": ("warning", "Işık yetersiz ya da dengesiz. Yüzün eşit aydınlandığı bir ortamda çekmeniz önerilir."),
    "FACE_TOO_SMALL": ("warning", "Yüz kadrajda çok küçük. Biraz daha yakından çekmeniz önerilir."),
    "NOT_NEUTRAL": ("warning", "Yüz ifadesi nötr değil (gülümseme, açık ağız ya da kapalı göz). Nötr ifade daha doğru sonuç verir."),
    "GLASSES": ("warning", "Gözlük algılandı. Gözlüksüz çekilmiş bir fotoğraf daha doğru sonuç verir."),
    "FOREHEAD_COVERED": ("warning", "Alın saç ya da şapkayla kapalı görünüyor. Alnın açık olduğu bir fotoğraf önerilir."),
}


def issue(code: str, severity: Severity | None = None) -> Issue:
    """`severity` önem derecesini ezer: iş sırasında bulunan sorun üretimi durdurmaz, `warning` döner."""
    default_severity, message = MESSAGES[code]
    return Issue(code=code, severity=severity or default_severity, message=message)
