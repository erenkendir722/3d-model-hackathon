// Kabul edilen dosya türleri (Dropzone accept). Sahip: Arda.
export const PHOTO_ACCEPT = {
  'image/jpeg': ['.jpg', '.jpeg'],
  'image/png': ['.png'],
  'image/webp': ['.webp'],
  'image/heic': ['.heic'],
  'image/heif': ['.heif'],
};

export const VIDEO_ACCEPT = { 'video/mp4': ['.mp4'], 'video/quicktime': ['.mov'] };

/** Toplu bırakma ve kartlar: fotoğraf da video da kabul edilir, yanlış karta bırakılan doğru alana gider. */
export const MEDIA_ACCEPT = { ...PHOTO_ACCEPT, ...VIDEO_ACCEPT };
