import { describe, expect, it } from 'vitest';
import { extractExifSegment, insertExifSegment, resetExifOrientation } from './exif';
import { jpegName, targetSize } from './downscale';

/** Tek IFD0 girişi (Orientation = 6) içeren küçük bir EXIF APP1 bölümü. */
function exifSegment(littleEndian: boolean, orientation = 6): Uint8Array {
  const tiff = new Uint8Array(8 + 2 + 12 + 4);
  const v = new DataView(tiff.buffer);
  v.setUint16(0, littleEndian ? 0x4949 : 0x4d4d);
  v.setUint16(2, 42, littleEndian);
  v.setUint32(4, 8, littleEndian);
  v.setUint16(8, 1, littleEndian); // giriş sayısı
  v.setUint16(10, 0x0112, littleEndian); // Orientation
  v.setUint16(12, 3, littleEndian); // SHORT
  v.setUint32(14, 1, littleEndian);
  v.setUint16(18, orientation, littleEndian);
  const body = [...[0x45, 0x78, 0x69, 0x66, 0, 0], ...tiff];
  const length = body.length + 2;
  return new Uint8Array([0xff, 0xe1, length >> 8, length & 0xff, ...body]);
}

const SOI = [0xff, 0xd8];
const APP0 = [0xff, 0xe0, 0x00, 0x04, 0x4a, 0x46];
const SOS_EOI = [0xff, 0xda, 0x00, 0x02, 0x11, 0x22, 0xff, 0xd9];

function readOrientation(segment: Uint8Array, little: boolean): number {
  return new DataView(segment.buffer, segment.byteOffset).getUint16(10 + 18, little);
}

describe('EXIF taşıma', () => {
  it('APP0 sonrasındaki EXIF bölümünü bulur', () => {
    const exif = exifSegment(true);
    const jpeg = new Uint8Array([...SOI, ...APP0, ...exif, ...SOS_EOI]);
    expect(extractExifSegment(jpeg)).toEqual(exif);
  });

  it('EXIF yoksa ya da dosya JPEG değilse null', () => {
    expect(extractExifSegment(new Uint8Array([...SOI, ...APP0, ...SOS_EOI]))).toBeNull();
    expect(extractExifSegment(new Uint8Array([0x89, 0x50, 0x4e, 0x47]))).toBeNull();
    expect(extractExifSegment(new Uint8Array([...SOI, 0xff, 0xe1, 0x7f, 0xff]))).toBeNull(); // kesik
  });

  it.each([true, false])('Orientation 1 yapılır (little endian: %s), orijinal değişmez', (little) => {
    const exif = exifSegment(little, 6);
    const fixed = resetExifOrientation(exif);
    expect(readOrientation(fixed, little)).toBe(1);
    expect(readOrientation(exif, little)).toBe(6);
  });

  it('EXIF SOI sonrasına eklenir ve geri okunabilir', () => {
    const exif = exifSegment(false);
    const encoded = new Uint8Array([...SOI, ...APP0, ...SOS_EOI]);
    const merged = insertExifSegment(encoded, exif);
    expect(Array.from(merged.subarray(0, 4))).toEqual([0xff, 0xd8, 0xff, 0xe1]);
    expect(merged.length).toBe(encoded.length + exif.length);
    expect(extractExifSegment(merged)).toEqual(exif);
  });
});

describe('küçültme boyutu', () => {
  it('uzun kenar sınıra iner, oran korunur', () => {
    expect(targetSize(4032, 3024, 2048)).toEqual({ width: 2048, height: 1536 });
    expect(targetSize(3024, 4032, 2048)).toEqual({ width: 1536, height: 2048 });
  });

  it('küçük fotoğraf aynen kalır', () => {
    expect(targetSize(1600, 1200, 2048)).toEqual({ width: 1600, height: 1200 });
  });

  it('dosya adı .jpg olur', () => {
    expect(jpegName('IMG_0001.PNG')).toBe('IMG_0001.jpg');
    expect(jpegName('on')).toBe('on.jpg');
    expect(jpegName('a.b/c')).toBe('a.b/c.jpg');
  });
});
