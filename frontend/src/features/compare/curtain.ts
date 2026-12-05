// Perde (F9) hesapları: saf fonksiyonlar, DOM yok (vitest node ortamında test edilir). Sahip: Arda.
// Konum = perde çizgisinin soldan yüzdesi (0–100). Solda ÖNCESİ, sağda SONRASI görünür.

export type CompareMode = 'sideBySide' | 'curtain';

export const CURTAIN_START = 50;
/** Ok tuşu adımı (%); Shift ya da PageUp/PageDown ile büyük adım. */
export const KEY_STEP = 2;
export const BIG_KEY_STEP = 10;

export const clampPercent = (value: number): number => Math.min(100, Math.max(0, value));

/** İşaretçinin x konumundan perde yüzdesi; alanın dışına taşan sürükleme kenarda durur. */
export function positionFromPointer(clientX: number, left: number, width: number): number {
  if (!(width > 0)) return CURTAIN_START;
  return clampPercent(((clientX - left) / width) * 100);
}

/** Klavye: ←/↓ sola, →/↑ sağa; Shift büyük adım; Home/End uçlar. Başka tuşta null (olay yutulmaz). */
export function positionFromKey(position: number, key: string, shift = false): number | null {
  const step = shift ? BIG_KEY_STEP : KEY_STEP;
  switch (key) {
    case 'ArrowLeft':
    case 'ArrowDown':
      return clampPercent(position - step);
    case 'ArrowRight':
    case 'ArrowUp':
      return clampPercent(position + step);
    case 'PageDown':
      return clampPercent(position - BIG_KEY_STEP);
    case 'PageUp':
      return clampPercent(position + BIG_KEY_STEP);
    case 'Home':
      return 0;
    case 'End':
      return 100;
    default:
      return null;
  }
}

/** Üstteki (SONRASI) katman soldan kırpılır: yalnız çizginin sağı görünür. */
export const curtainClipPath = (position: number): string => `inset(0 0 0 ${clampPercent(position)}%)`;
