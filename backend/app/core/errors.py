"""Kullanıcıya gösterilen uyarı/hata kodları ve Türkçe mesajları.

Arayüz önce frontend/src/i18n/tr.ts içindeki metni gösterir; buradaki mesaj yedektir.
Yeni kod eklerken docs/api.md tablosunu, frontend/src/api/types.ts (IssueCode) ve tr.ts'yi de güncelle.

Uyar ama kilitleme: yalnız dosya kullanılamıyorsa (MISSING_PHOTO, UNSUPPORTED_FILE) ya da iş başarısız
olduysa (PIPELINE_FAILED) `error`. Fotoğraf kontrollerinin hepsi `warning`: üretim sürer, akış yedek yola geçer.

JOB_ONLY_CODES yalnız işin `warnings` listesinde döner: akış bir yedek yola düştü (docs/benzerlik_plani.md
Faz 0.4, "hiçbir yedek yol sessiz kalmaz"). Hackathonda FLAME ya da YOLO-pose eksikken model sessizce yer
tutucu kafayla ya da profilsiz çıkıyordu; kullanıcıya dönen tek uyarı FACE_NOT_FOUND idi.
"""

from app.api.schemas import Issue, Severity

MESSAGES: dict[str, tuple[Severity, str]] = {
    "MISSING_PHOTO": ("error", "Zorunlu fotoğraflardan biri eksik. Ön, sağ çapraz ve sol çapraz fotoğrafları gerekli."),
    "UNSUPPORTED_FILE": ("error", "Bu dosya türü desteklenmiyor. JPG, PNG ya da HEIC fotoğraf; MP4 ya da MOV video yükleyin."),
    "PIPELINE_FAILED": ("error", "Model üretilirken beklenmedik bir hata oluştu. Lütfen tekrar deneyin."),
    "FACE_NOT_FOUND": ("warning", "Fotoğrafta yüz bulunamadı. Yüzün net göründüğü ve kadrajın ortasında olduğu bir fotoğraf yükleyin."),
    "MULTIPLE_FACES": ("warning", "Fotoğrafta birden fazla yüz var. Yalnızca tek kişinin göründüğü bir fotoğraf yükleyin."),
    "WRONG_POSE": ("warning", "Fotoğrafın açısı bu alana uymuyor. Örnek çizimdeki gibi çekilmiş bir fotoğraf yükleyin."),
    "SWAPPED_SIDES": ("warning", "Sağ ve sol çapraz fotoğraflar yer değiştirmiş görünüyor. Yerlerini değiştirelim mi?"),
    "BLURRY": ("warning", "Fotoğraf bulanık görünüyor. Daha net bir fotoğraf sonucu iyileştirir."),
    "BAD_LIGHTING": ("warning", "Işık yetersiz ya da dengesiz. Yüzün eşit aydınlandığı bir ortamda çekmeniz önerilir."),
    "FACE_TOO_SMALL": ("warning", "Yüz kadrajda çok küçük. Biraz daha yakından çekmeniz önerilir."),
    "NOT_NEUTRAL": ("warning", "Yüz ifadesi nötr değil (gülümseme, açık ağız ya da kapalı göz). Nötr ifade daha doğru sonuç verir."),
    "GLASSES": ("warning", "Gözlük algılandı. Gözlüksüz çekilmiş bir fotoğraf daha doğru sonuç verir."),
    "NOSE_OCCLUDED": ("warning", "Burun bölgesi kısmen kapalı görünüyor (el, maske ya da aksesuar). Burnun tamamen açık olduğu bir fotoğraf önerilir."),
    "FOREHEAD_COVERED": ("warning", "Alın saç ya da şapkayla kapalı görünüyor. Alnın açık olduğu bir fotoğraf önerilir."),
    # Yalnız iş uyarısı (JOB_ONLY_CODES): yedek yol
    "PLACEHOLDER_HEAD": (
        "warning",
        "Kişiye özgü 3D kafa oluşturulamadı; yerine yer tutucu bir kafa gösteriliyor. Model kişiye benzemez.",
    ),
    "AVERAGE_FACE": (
        "warning",
        "Hiçbir fotoğrafta yüz oturtulamadı; ortalama bir yüz şekli kullanıldı. Model kişiye benzemez.",
    ),
    "PROFILE_DROPPED": (
        "warning",
        "Profil fotoğrafında yüz bulunamadı ya da dosya okunamadı; profil dokuya ve bindirmeye katılmadı.",
    ),
    "OBLIQUE_DROPPED": (
        "warning",
        "Çapraz fotoğraflardan birinde yüz bulunamadı; o açı modele katılmadı.",
    ),
    "PROFILE_MISALIGNED": (
        "warning",
        "Profil fotoğrafı modele hizalanamadı; burnun yandan şekli o fotoğraftan alınamadı.",
    ),
    "NOSE_REFINE_REJECTED": (
        "warning",
        "Burun ince ayarı güvenilir bulunmadı; burun yüz oturtmasından geldi, kişiye daha az özgü olabilir.",
    ),
    "SEGMENTATION_MISSING": (
        "warning",
        "Kişi maskesi çıkarılamadı; ten dokusuna arka plan ya da kıyafet rengi karışmış olabilir.",
    ),
    "TEXTURE_FALLBACK": (
        "warning",
        "Ten dokusu oluşturulamadı; yalnız ön fotoğraf yansıtıldı. Yanlar ve arka bulanık görünebilir.",
    ),
    "TEXTURE_DEGRADED": (
        "warning",
        "Ten dokusunun bazı iyileştirme adımları uygulanamadı; doku daha az net olabilir.",
    ),
    "VIDEO_NOT_USED": (
        "warning",
        "Video kullanılamadı: okunamadı ya da karelerinde yüz bulunamadı. Model videosuz oluşturuldu.",
    ),
    "SCAN_NOT_USED": (
        "warning",
        "Videodan çıkarılan 3B tarama kullanılamadı; model yalnız yüz noktalarıyla oturtuldu.",
    ),
    "HAIR_NOT_USED": (
        "warning",
        "Videodan çıkarılan 3B taramadan saç çıkarılamadı; model saçsız oluşturuldu.",
    ),
}

JOB_ONLY_CODES: frozenset[str] = frozenset(
    {
        "PLACEHOLDER_HEAD",
        "AVERAGE_FACE",
        "PROFILE_DROPPED",
        "OBLIQUE_DROPPED",
        "PROFILE_MISALIGNED",
        "NOSE_REFINE_REJECTED",
        "SEGMENTATION_MISSING",
        "TEXTURE_FALLBACK",
        "TEXTURE_DEGRADED",
        "VIDEO_NOT_USED",
        "SCAN_NOT_USED",
        "HAIR_NOT_USED",
    }
)


def issue(code: str, severity: Severity | None = None) -> Issue:
    """`severity` önem derecesini ezer: iş sırasında bulunan sorun üretimi durdurmaz, `warning` döner."""
    default_severity, message = MESSAGES[code]
    return Issue(code=code, severity=severity or default_severity, message=message)
