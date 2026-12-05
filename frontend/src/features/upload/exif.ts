// JPEG EXIF (APP1) taşıma. Tarayıcıda yeniden kodlanan fotoğraf EXIF'i kaybeder; backend ise odak
// uzaklığını (35 mm eşdeğeri) EXIF'ten okur (PLAN.md §3, FLAME oturtma). Bu yüzden küçültülen
// fotoğrafa orijinal EXIF geri eklenir. Görüntü zaten döndürüldüğü için Orientation = 1 yapılır.

const EXIF_ID = [0x45, 0x78, 0x69, 0x66, 0x00, 0x00]; // "Exif\0\0"
const TAG_ORIENTATION = 0x0112;

/** JPEG içindeki EXIF APP1 bölümünü (FF E1 işaretçisi dahil) döndürür; yoksa null. */
export function extractExifSegment(jpeg: Uint8Array): Uint8Array<ArrayBuffer> | null {
  if (jpeg.length < 4 || jpeg[0] !== 0xff || jpeg[1] !== 0xd8) return null;
  let i = 2;
  while (i + 4 <= jpeg.length) {
    if (jpeg[i] !== 0xff) return null;
    const marker = jpeg[i + 1];
    if (marker === 0xff) {
      i += 1; // dolgu baytı
      continue;
    }
    if (marker === 0xda || marker === 0xd9) return null; // görüntü verisi başladı: EXIF yok
    if ((marker >= 0xd0 && marker <= 0xd7) || marker === 0x01) {
      i += 2;
      continue;
    }
    const length = (jpeg[i + 2] << 8) | jpeg[i + 3];
    const end = i + 2 + length;
    if (length < 2 || end > jpeg.length) return null;
    if (marker === 0xe1 && EXIF_ID.every((b, k) => jpeg[i + 4 + k] === b)) {
      return jpeg.slice(i, end) as Uint8Array<ArrayBuffer>;
    }
    i = end;
  }
  return null;
}

/** EXIF bölümünün kopyasında IFD0 Orientation etiketini 1 (normal) yapar. Bozuk veride kopyayı aynen döndürür. */
export function resetExifOrientation(segment: Uint8Array): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(segment);
  const tiff = 10; // FF E1 + uzunluk (2) + "Exif\0\0" (6)
  if (out.length < tiff + 8) return out;
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  const order = view.getUint16(tiff);
  if (order !== 0x4949 && order !== 0x4d4d) return out;
  const little = order === 0x4949;
  const ifd0 = tiff + view.getUint32(tiff + 4, little);
  if (ifd0 + 2 > out.length) return out;
  const count = view.getUint16(ifd0, little);
  for (let n = 0; n < count; n++) {
    const entry = ifd0 + 2 + n * 12;
    if (entry + 12 > out.length) break;
    if (view.getUint16(entry, little) === TAG_ORIENTATION) {
      view.setUint16(entry + 8, 1, little);
      break;
    }
  }
  return out;
}

/** EXIF bölümünü JPEG'in SOI işaretçisinden hemen sonra ekler. JPEG geçersizse olduğu gibi döndürür. */
export function insertExifSegment(jpeg: Uint8Array, segment: Uint8Array): Uint8Array<ArrayBuffer> {
  if (jpeg.length < 2 || jpeg[0] !== 0xff || jpeg[1] !== 0xd8) return new Uint8Array(jpeg);
  const out = new Uint8Array(jpeg.length + segment.length);
  out.set(jpeg.subarray(0, 2), 0);
  out.set(segment, 2);
  out.set(jpeg.subarray(2), 2 + segment.length);
  return out;
}
