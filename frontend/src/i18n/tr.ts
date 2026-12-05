// Tüm arayüz metinleri burada (Türkçe, teknik olmayan dil). Sahip: Arda.
// Bileşenlere metin gömme; buraya ekle. Backend Issue.message yalnız yedek olarak gösterilir.

import type { IssueCode, JobStage, PhotoSlot } from '../api/types';
import type { ViewId } from '../three/cameraPresets';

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
    retry: 'Tekrar dene',
  },
  upload: {
    title: 'Fotoğrafları yükleyin',
    slots: {
      front: 'Ön (düz bakış)',
      right45: 'Sağ çapraz (~45°)',
      left45: 'Sol çapraz (~45°)',
      right90: 'Sağ profil (~90°, isteğe bağlı)',
      left90: 'Sol profil (~90°, isteğe bağlı)',
    } satisfies Record<PhotoSlot, string>,
    video: 'Kısa video (isteğe bağlı, sonucu iyileştirir)',
    required: 'Zorunlu',
    optional: 'İsteğe bağlı',
    empty: 'Henüz fotoğraf yüklenmedi',
    dropHint: 'Fotoğrafları buraya bırakın ya da tıklayıp seçin',
    bulkHint: 'Tüm dosyaları tek seferde bırakabilirsiniz; açılar otomatik tanınır.',
    swapSides: 'Yerlerini değiştir',
    generate: '3D model oluştur',
    missingRequired: 'Ön, sağ çapraz ve sol çapraz fotoğrafları zorunludur.',
  },
  issues: {
    MISSING_PHOTO: 'Zorunlu fotoğraflardan biri eksik. Ön, sağ çapraz ve sol çapraz fotoğrafları gerekli.',
    UNSUPPORTED_FILE: 'Bu dosya türü desteklenmiyor. JPG, PNG ya da HEIC fotoğraf; MP4 ya da MOV video yükleyin.',
    FACE_NOT_FOUND: 'Fotoğrafta yüz bulunamadı. Yüzün net göründüğü ve kadrajın ortasında olduğu bir fotoğraf yükleyin.',
    MULTIPLE_FACES: 'Fotoğrafta birden fazla yüz var. Yalnızca tek kişinin göründüğü bir fotoğraf yükleyin.',
    WRONG_POSE: 'Fotoğrafın açısı bu alana uymuyor. Örnek çizimdeki gibi çekilmiş bir fotoğraf yükleyin.',
    SWAPPED_SIDES: 'Sağ ve sol çapraz fotoğraflar yer değiştirmiş görünüyor. Yerlerini değiştirelim mi?',
    BLURRY: 'Fotoğraf bulanık görünüyor. Daha net bir fotoğraf sonucu iyileştirir.',
    BAD_LIGHTING: 'Işık yetersiz ya da dengesiz. Yüzün eşit aydınlandığı bir ortamda çekmeniz önerilir.',
    FACE_TOO_SMALL: 'Yüz kadrajda çok küçük. Biraz daha yakından çekmeniz önerilir.',
    NOT_NEUTRAL: 'Yüz ifadesi nötr değil (gülümseme, açık ağız ya da kapalı göz). Nötr ifade daha doğru sonuç verir.',
    GLASSES: 'Gözlük algılandı. Gözlüksüz çekilmiş bir fotoğraf daha doğru sonuç verir.',
    FOREHEAD_COVERED: 'Alın saç ya da şapkayla kapalı görünüyor. Alnın açık olduğu bir fotoğraf önerilir.',
  } satisfies Record<IssueCode, string>,
  status: {
    connecting: 'Sunucuya bağlanılıyor…',
    healthOk: (device: string) => `Sunucu hazır (${device.toUpperCase()})`,
    healthDown: 'Sunucuya ulaşılamıyor',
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
    basicTools: 'Temel araçlar',
    extraTools: 'Ek araçlar',
    views: 'Görünümler',
    reset: 'Sıfırla',
    undo: 'Geri al',
    redo: 'İleri al',
    textureMode: 'Doku',
    clayMode: 'Kil',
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
    overlay: 'Fotoğrafla bindir',
    overlayOpacity: 'Fotoğraf saydamlığı',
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
  },
} as const;
