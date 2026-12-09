// İstemci tarafında fotoğraf küçültme: yalnız dokunun kullanacağından büyük fotoğraflar küçülür. Sahip: Arda.
// Asla hata fırlatmaz: bir şey ters giderse orijinal dosya gönderilir (backend io.py zaten küçültür).
import { extractExifSegment, insertExifSegment, resetExifOrientation } from './exif';

/**
 * Backend doku kaynağını en çok atlas kenarı (BURUN_TEXTURE_SIZE, 4096) kadar okur
 * (orchestrator._texture_sources). 12 MP'lik fotoğraf (4032 px) olduğu gibi gider; 24/48 MP'lik fotoğraf
 * 4096'ya küçültülüp gönderilir.
 */
export const MAX_UPLOAD_SIDE = 4096;
const JPEG_QUALITY = 0.92;
/** Tarayıcının güvenle çözebildiği türler. HEIC/HEIF olduğu gibi gönderilir; backend dönüştürür. */
const DECODABLE_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
/** EXIF APP1 dosyanın başındadır; bütün dosyayı okumaya gerek yok. */
const EXIF_SCAN_BYTES = 1 << 20;

/** Uzun kenarı en fazla `maxSide` olacak şekilde, en-boy oranını koruyarak hedef boyut. */
export function targetSize(width: number, height: number, maxSide = MAX_UPLOAD_SIDE) {
  const longest = Math.max(width, height);
  if (longest <= maxSide) return { width, height };
  const scale = maxSide / longest;
  return { width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)) };
}

export function jpegName(name: string): string {
  return /\.[^./]+$/.test(name) ? name.replace(/\.[^./]+$/, '.jpg') : `${name}.jpg`;
}

async function encodeJpeg(bitmap: ImageBitmap, width: number, height: number): Promise<Blob> {
  if (typeof OffscreenCanvas !== 'undefined') {
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2d bağlamı yok');
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, 0, 0, width, height);
    return canvas.convertToBlob({ type: 'image/jpeg', quality: JPEG_QUALITY });
  }
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2d bağlamı yok');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bitmap, 0, 0, width, height);
  return new Promise((resolve, reject) =>
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('toBlob boş'))), 'image/jpeg', JPEG_QUALITY),
  );
}

/**
 * Fotoğrafı uzun kenarı `maxSide` olacak şekilde küçültüp JPEG yapar. EXIF yönü uygulanır,
 * JPEG'lerde EXIF (odak uzaklığı) korunur. Zaten küçükse ya da çözülemiyorsa orijinali döndürür.
 */
export async function downscaleImage(file: File, maxSide = MAX_UPLOAD_SIDE): Promise<File> {
  if (!DECODABLE_TYPES.has(file.type) || typeof createImageBitmap === 'undefined') return file;
  let bitmap: ImageBitmap | null = null;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
    const size = targetSize(bitmap.width, bitmap.height, maxSide);
    if (size.width === bitmap.width && size.height === bitmap.height) return file;

    const encoded = await encodeJpeg(bitmap, size.width, size.height);
    let bytes = new Uint8Array(await encoded.arrayBuffer());
    if (file.type === 'image/jpeg') {
      const exif = extractExifSegment(new Uint8Array(await file.slice(0, EXIF_SCAN_BYTES).arrayBuffer()));
      if (exif) bytes = insertExifSegment(bytes, resetExifOrientation(exif));
    }
    return new File([bytes], jpegName(file.name), { type: 'image/jpeg', lastModified: file.lastModified });
  } catch {
    return file;
  } finally {
    bitmap?.close();
  }
}
