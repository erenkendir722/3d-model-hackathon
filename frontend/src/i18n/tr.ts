// Tüm arayüz metinleri burada (Türkçe, teknik olmayan dil). Sahip: Arda.
// Bileşenlere metin gömme; buraya ekle. Backend Issue.message yalnız yedek olarak gösterilir.

import type { ComponentKey, IssueCode, JobStage, PhotoSlot } from '../api/types';
import type { MeasurementId } from '../features/measure/measurements';
import type { PhotoOverlayError } from '../features/overlay/photoCamera';
import type { ViewId } from '../three/cameraPresets';

/** Süre metni: tam dakikaysa "15 dakika", değilse "90 saniye". */
const duration = (seconds: number) =>
  seconds >= 60 && seconds % 60 === 0 ? `${seconds / 60} dakika` : `${seconds} saniye`;

export const tr = {
  app: {
    title: 'Burun 3D Simülasyonu',
    subtitle: 'Fotoğraflardan kişiye özgü 3D burun düzenleme',
    clockLabel: 'Saat',
  },
  nav: {
    label: 'Ekranlar',
    upload: 'Fotoğraflar',
    editor: 'Düzenleme',
    compare: 'Karşılaştırma',
    needsModel: 'Önce 3D model oluşturun',
  },
  common: {
    before: 'ÖNCESİ',
    after: 'SONRASI',
    units: { mm: 'mm', deg: '°', percent: '%' },
    cancel: 'Vazgeç',
    seconds: (value: number) => `${value.toFixed(1).replace('.', ',')} sn`,
    fileSize: (bytes: number) => `${(bytes / 1_048_576).toFixed(1).replace('.', ',')} MB`,
    retry: 'Tekrar dene',
  },
  upload: {
    title: 'Fotoğrafları yükleyin',
    slots: {
      front: 'Ön (düz bakış)',
      right45: 'Sağ çapraz (~45°)',
      left45: 'Sol çapraz (~45°)',
      right90: 'Sağ profil (~90°)',
      left90: 'Sol profil (~90°)',
    } satisfies Record<PhotoSlot, string>,
    video: 'Kısa video',
    required: 'Zorunlu',
    optional: 'İsteğe bağlı',
    empty: 'Henüz fotoğraf yüklenmedi',
    dropHint: 'Fotoğrafları buraya bırakın ya da tıklayıp seçin',
    slotDropHint: 'Fotoğrafı buraya bırakın ya da tıklayıp seçin',
    bulkHint: 'Tüm dosyaları tek seferde bırakabilirsiniz; açılar otomatik tanınır.',
    bulkChecking: 'Fotoğrafların açıları tanınıyor…',
    bulkLeftovers: (names: readonly string[]) => `Boş alan kalmadığı için eklenmedi: ${names.join(', ')}`,
    move: 'Taşı',
    moveTo: 'Şu alana taşı',
    moveSwap: 'yer değiştirir',
    swapSides: 'Yerlerini değiştir',
    generate: '3D model oluştur',
    missingRequired: 'Ön, sağ çapraz ve sol çapraz fotoğrafları zorunludur.',
    requiredSection: 'Zorunlu fotoğraflar',
    optionalSection: 'İsteğe bağlı: sonucu iyileştirir',
    videoHint: 'Başınızı yavaşça bir yandan öbür yana çevirerek 10–15 saniyelik bir video çekin.',
    poseAlt: (label: string) => `${label}: örnek poz çizimi`,
    remove: 'Kaldır',
    checking: 'Kontrol ediliyor…',
    ok: 'Fotoğraf uygun',
    unchecked: 'Fotoğraf şu an kontrol edilemedi; model oluşturulurken tekrar kontrol edilecek.',
    noPreview: 'Bu tarayıcı önizleme gösteremiyor; dosya yine de kullanılacak.',
    unreadableFile: 'Okunamayan dosyayı değiştirin ya da kaldırın.',
    uploading: 'Fotoğraflar gönderiliyor…',
    generateFailed: 'Model oluşturulamadı. Sunucu bağlantısını kontrol edip tekrar deneyin.',
    generateTimeout: (seconds: number) =>
      `Model ${duration(seconds)} içinde hazır olmadı. Sunucu hâlâ çalışıyor olabilir: beklemeye devam edebilir ya da yeniden oluşturabilirsiniz.`,
    uploadTimeout: (seconds: number) =>
      `Fotoğraflar ${duration(seconds)} içinde gönderilemedi. Bağlantıyı kontrol edip tekrar deneyin.`,
    keepWaiting: 'Beklemeye devam et',
  },
  issues: {
    MISSING_PHOTO: 'Zorunlu fotoğraflardan biri eksik. Ön, sağ çapraz ve sol çapraz fotoğrafları gerekli.',
    UNSUPPORTED_FILE: 'Bu dosya türü desteklenmiyor. JPG, PNG ya da HEIC fotoğraf; MP4 ya da MOV video yükleyin.',
    PIPELINE_FAILED: 'Model üretilirken beklenmedik bir hata oluştu. Lütfen tekrar deneyin.',
    FACE_NOT_FOUND: 'Fotoğrafta yüz bulunamadı. Yüzün net göründüğü ve kadrajın ortasında olduğu bir fotoğraf yükleyin.',
    MULTIPLE_FACES: 'Fotoğrafta birden fazla yüz var. Yalnızca tek kişinin göründüğü bir fotoğraf yükleyin.',
    WRONG_POSE: 'Fotoğrafın açısı bu alana uymuyor. Örnek çizimdeki gibi çekilmiş bir fotoğraf yükleyin.',
    SWAPPED_SIDES: 'Sağ ve sol çapraz fotoğraflar yer değiştirmiş görünüyor. Yerlerini değiştirelim mi?',
    BLURRY: 'Fotoğraf bulanık görünüyor. Daha net bir fotoğraf sonucu iyileştirir.',
    BAD_LIGHTING: 'Işık yetersiz ya da dengesiz. Yüzün eşit aydınlandığı bir ortamda çekmeniz önerilir.',
    FACE_TOO_SMALL: 'Yüz kadrajda çok küçük. Biraz daha yakından çekmeniz önerilir.',
    NOT_NEUTRAL: 'Yüz ifadesi nötr değil (gülümseme, açık ağız ya da kapalı göz). Nötr ifade daha doğru sonuç verir.',
    GLASSES: 'Gözlük algılandı. Gözlüksüz çekilmiş bir fotoğraf daha doğru sonuç verir.',
    NOSE_OCCLUDED:
      'Burun bölgesi kısmen kapalı görünüyor (el, maske ya da aksesuar). Burnun tamamen açık olduğu bir fotoğraf önerilir.',
    FOREHEAD_COVERED: 'Alın saç ya da şapkayla kapalı görünüyor. Alnın açık olduğu bir fotoğraf önerilir.',
    // Yalnız iş uyarısı: akış bir yedek yola düştü (docs/api.md, JobOnlyIssueCode)
    PLACEHOLDER_HEAD:
      'Kişiye özgü 3D kafa oluşturulamadı; yerine yer tutucu bir kafa gösteriliyor. Model kişiye benzemez, ölçümler gösterilmez.',
    AVERAGE_FACE: 'Hiçbir fotoğrafta yüz oturtulamadı; ortalama bir yüz şekli kullanıldı. Model kişiye benzemez.',
    PROFILE_DROPPED:
      'Profil fotoğrafında yüz bulunamadı ya da dosya okunamadı; profil dokuya ve bindirmeye katılmadı. Burnun yandan görünüşü daha az doğru olabilir.',
    OBLIQUE_DROPPED: 'Çapraz fotoğraflardan birinde yüz bulunamadı; o açı modele katılmadı. Sonuç daha az doğru olabilir.',
    PROFILE_MISALIGNED: 'Profil fotoğrafı modele hizalanamadı; burnun yandan şekli o fotoğraftan alınamadı.',
    NOSE_REFINE_REJECTED:
      'Burun ince ayarı güvenilir bulunmadı; burun genel yüz oturtmasından geldi ve kişiye daha az özgü olabilir.',
    SEGMENTATION_MISSING: 'Kişi maskesi çıkarılamadı; ten dokusuna arka plan ya da kıyafet rengi karışmış olabilir.',
    TEXTURE_FALLBACK: 'Ten dokusu oluşturulamadı; yalnız ön fotoğraf yansıtıldı. Yanlar ve arka bulanık görünebilir.',
    TEXTURE_DEGRADED: 'Ten dokusunun bazı iyileştirme adımları uygulanamadı; doku daha az net olabilir.',
    VIDEO_NOT_USED: 'Video kullanılamadı: okunamadı ya da karelerinde yüz bulunamadı. Model videosuz oluşturuldu.',
    SCAN_NOT_USED: 'Videodan çıkarılan 3B tarama kullanılamadı; model yalnız yüz noktalarıyla oturtuldu.',
    HAIR_NOT_USED: 'Videodan çıkarılan 3B taramadan saç çıkarılamadı; model saçsız oluşturuldu.',
  } satisfies Record<IssueCode, string>,
  /**
   * İş bittikten sonra `warnings` içinde dönen kodlar: geçmiş zamanlı metin (docs/api.md, uyar ama kilitleme).
   * Burada olmayan kod için `issues` metni gösterilir.
   */
  jobWarnings: {
    FACE_NOT_FOUND: 'Ön fotoğrafta yüz bulunamadı; model yedek yolla oluşturuldu. Burun ayrıntıları daha az doğru olabilir.',
  } satisfies Partial<Record<IssueCode, string>>,
  status: {
    connecting: 'Sunucuya bağlanılıyor…',
    healthOk: (device: string) => `Sunucu hazır (${device.toUpperCase()})`,
    healthDown: 'Sunucuya ulaşılamıyor',
    healthMissing: (names: readonly string[]) => `Eksik bileşen: ${names.join(', ')}`,
    healthMissingHint:
      'Eksik bileşen akışı yedek yola düşürür; model kişiye daha az benzer. Ayrıntı için sunucuda make doctor çalıştırın.',
    /** /api/health → components (backend/app/core/components.py). */
    components: {
      pipeline: '3D akış paketleri',
      flame: 'FLAME kafa modeli',
      mediapipe: 'MediaPipe yüz noktaları',
      ultralytics: 'Ultralytics',
      yolo_pose: 'YOLO-pose (profil noktaları)',
      yolo_seg: 'YOLO-seg (burun maskesi)',
    } satisfies Record<ComponentKey, string>,
    mockMode: 'Deneme modu (sahte sunucu)',
    stages: {
      queued: 'Sırada',
      io: 'Fotoğraflar hazırlanıyor',
      landmarks: 'Yüz noktaları bulunuyor',
      fitting: '3D kafa oluşturuluyor',
      nose_refine: 'Burun ayrıntıları işleniyor',
      texture: 'Ten dokusu oluşturuluyor',
      export: 'Model hazırlanıyor',
      done: 'Hazır',
    } satisfies Record<JobStage, string>,
    elapsed: 'Geçen süre',
    generatedIn: (seconds: number) => `Model ${seconds.toFixed(1).replace('.', ',')} saniyede hazırlandı`,
    videoFrames: (count: number) => `Video: ${count} kare kullanıldı`,
  },
  editor: {
    panelTitle: 'Burun araçları',
    basicTools: 'Temel araçlar',
    extraTools: 'Ek araçlar',
    views: 'Görünümler',
    reset: 'Sıfırla',
    undo: 'Geri al',
    redo: 'İleri al',
    undoHint: 'Geri al (Ctrl/⌘ + Z)',
    redoHint: 'İleri al (Ctrl/⌘ + Shift + Z)',
    resetHint: 'Tüm araçları sıfırla (geri alınabilir)',
    shading: 'Görünüm modu',
    pipelineNotes: 'Uyarılar',
    /** PLACEHOLDER_HEAD ya da AVERAGE_FACE: modelin üstünde kırmızı uyarı. */
    notPersonalTitle: 'Bu model kişiye özgü değil',
    textureMode: 'Doku',
    clayMode: 'Kil',
    rangeLimited: 'Bu burnun ölçülerine göre sınırlandı',
    toolUnavailable: 'Bu araç bu modelde kullanılamıyor.',
    noToolsAvailable: 'Bu modelde burun bölgesi bulunamadı; araçlar kullanılamıyor.',
  },
  viewer: {
    /** 6 standart görünüm (F10). Kimlikler: three/cameraPresets.ts → VIEW_IDS. */
    views: {
      front: 'Ön',
      right45: 'Sağ çapraz',
      right90: 'Sağ profil',
      left45: 'Sol çapraz',
      left90: 'Sol profil',
      bottom: 'Alt',
    } satisfies Record<ViewId, string>,
    /** Dar ekranda (< 576 px) yatay görünüm düğmeleri; erişilebilir ad yine `views`. Açılar yükleme alanlarıyla aynı. */
    viewsShort: {
      front: 'Ön',
      right45: 'Sağ 45°',
      right90: 'Sağ 90°',
      left45: 'Sol 45°',
      left90: 'Sol 90°',
      bottom: 'Alt',
    } satisfies Record<ViewId, string>,
    /** HeadViewer onError: GLB yüklenemedi. */
    loadFailed: 'Model yüklenemedi. Bağlantıyı kontrol edip tekrar deneyin.',
    controlsHint:
      'Fare: sürükleyerek döndürün, tekerlekle yakınlaştırın, sağ tuşla kaydırın. Dokunmatik: tek parmakla döndürün, iki parmakla yakınlaştırın.',
  },
  compare: {
    sideBySide: 'Yan yana',
    curtain: 'Perde',
    measurements: 'Ölçümler',
    heatmap: 'Fark haritası (mm)',
    /** Fark haritası lejantı (features/heatmap/HeatmapLegend): çubuğun iki ucu ve en büyük sapma. */
    heatmapInward: 'İçe',
    heatmapOutward: 'Dışa',
    heatmapMax: (mm: number) => `En büyük: ${mm.toFixed(1).replace('.', ',')} mm`,
    overlay: 'Fotoğrafla bindir',
    /** Kaydırıcı sağa gittikçe fotoğraf belirginleşir (0 yalnız model, 1 yalnız fotoğraf). */
    overlayOpacity: 'Fotoğrafın görünürlüğü',
    /** HeadViewer onPhotoOverlayError nedenine göre (features/overlay). */
    overlayFailed: {
      load: 'Fotoğraf bu tarayıcıda açılamadı. iPhone (HEIC) fotoğrafıysa Safari ile açın ya da JPEG yükleyin.',
      size: 'Fotoğrafın en-boy oranı bu görünümün kamerasına uymuyor; bindirme gösterilemiyor.',
    } satisfies Record<PhotoOverlayError, string>,
    mode: 'Karşılaştırma biçimi',
    curtainHandle: 'Perde çizgisi: solda öncesi, sağda sonrası',
    curtainValue: (percent: number) => `%${Math.round(percent)}`,
    curtainHint: 'Çizgiyi fareyle ya da parmağınızla sürükleyin; ok tuşlarıyla da kaydırabilirsiniz.',
    linkedHint: 'İki model birlikte döner ve yakınlaşır: birini fareyle ya da parmağınızla çevirin.',
  },
  measure: {
    /** Ölçüm adları (F15). Kimlikler ve sıra: features/measure/measurements.ts → MEASUREMENT_IDS. */
    names: {
      nasofrontal_angle: 'Alın–burun açısı',
      nasolabial_angle: 'Burun–dudak açısı',
      tip_projection: 'Burun ucu çıkıklığı',
      goode_ratio: 'Uç çıkıklığı oranı (Goode)',
      nose_length: 'Burun uzunluğu',
      hump_height: 'Sırt kemeri yüksekliği',
      midline_deviation: 'Orta hattan sapma',
      alar_width: 'Kanat genişliği',
      dorsum_width: 'Burun sırtı genişliği',
      tip_width: 'Burun ucu genişliği',
      alar_base_width: 'Kanat tabanı genişliği',
      columella_length: 'Delikler arası köprü uzunluğu',
    } satisfies Record<MeasurementId, string>,
    /** Ölçüm tablosunun sütunları (features/measure/MeasurePanel). */
    columns: { name: 'Ölçüm', before: 'Öncesi', after: 'Sonrası', delta: 'Fark' },
    /** Nokta bulunamadığında değerin yerinde "—" durur; ipucu ve ekran okuyucu bunu söyler. */
    unavailable: 'Bu modelde ölçülemedi',
  },
  export: {
    title: 'Dışa aktar',
    originalGlb: 'Orijinal model (GLB)',
    editedGlb: 'Düzenlenmiş model (GLB)',
    objZip: 'OBJ + doku (ZIP)',
    changesJson: 'Değişiklik dosyası (JSON)',
    paftaPng: 'Karşılaştırma paftası (PNG)',
    paftaPdf: 'Karşılaştırma paftası (PDF)',
    deleteData: 'Verilerimi sil',
    deleted: 'Fotoğraflar ve model sunucudan silindi.',
    subject: 'Kişi kodu',
    subjectHint: 'Dosya adlarının başına eklenir.',
    subjectInvalid: 'Türkçe karakter ve boşluk olmadan harf, rakam, - ya da _ kullanın (örnek: kisi1).',
    files: 'Dosyalar',
    download: 'İndir',
    changeCount: (count: number) => (count === 0 ? 'Henüz değişiklik yok' : `${count} araç değişti`),
    editedUnchanged: 'Henüz değişiklik yok; orijinal modelin aynısı.',
    editedFailed: 'Düzenlenmiş model oluşturulamadı. Orijinal modeli ve değişiklik dosyasını yine indirebilirsiniz.',
    noServerFile: 'Deneme modunda sunucu dosyası yok.',
    downloadFailed: 'Dosya indirilemedi. Sunucu bağlantısını kontrol edip tekrar deneyin.',
    openDirect: 'Dosyayı yeni sekmede aç',
    privacy: 'Gizlilik',
    deleteHint: 'Fotoğraflarınız, 3D modeliniz ve düzenlemeleriniz sunucudan kalıcı olarak silinir.',
    deleteTitle: 'Verileriniz silinsin mi?',
    deleteWarning:
      'Fotoğraflar, 3D model ve düzenlemeler sunucudan kalıcı olarak silinir. Bu işlem geri alınamaz; indirmediğiniz dosyalar kaybolur.',
    deleteConfirm: 'Evet, sil',
    deleteFailed: 'Veriler silinemedi. Sunucu bağlantısını kontrol edip tekrar deneyin.',
    paftaNote: '6 görünüm, öncesi ve sonrası; hazırlanması birkaç saniye sürer.',
    paftaFailed: 'Pafta oluşturulamadı. Modeli ve değişiklik dosyasını yine indirebilirsiniz.',
  },
  /** Karşılaştırma paftası (F17): features/pafta. */
  pafta: {
    title: 'öncesi ve sonrası',
    changes: 'Değişiklikler',
    noChanges: 'Değişiklik yapılmadı.',
    measurements: 'Ölçümler',
    footer: (model: string, seconds: string | null) =>
      seconds === null ? `Model: ${model}` : `Model: ${model} · Üretim süresi: ${seconds}`,
  },
} as const;
