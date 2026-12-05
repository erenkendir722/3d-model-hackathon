import { describe, expect, it } from 'vitest';
import { BIG_KEY_STEP, CURTAIN_START, KEY_STEP, curtainClipPath, positionFromKey, positionFromPointer } from './curtain';

describe('perde', () => {
  it('işaretçi konumundan yüzde; alan dışında kenarda durur', () => {
    expect(positionFromPointer(150, 100, 200)).toBe(25);
    expect(positionFromPointer(300, 100, 200)).toBe(100);
    expect(positionFromPointer(50, 100, 200)).toBe(0);
    expect(positionFromPointer(900, 100, 200)).toBe(100);
    expect(positionFromPointer(150, 100, 0)).toBe(CURTAIN_START); // henüz ölçülmemiş alan
  });

  it('ok tuşları adım adım, Shift ve PageUp/PageDown büyük adımla kaydırır', () => {
    expect(positionFromKey(50, 'ArrowLeft')).toBe(50 - KEY_STEP);
    expect(positionFromKey(50, 'ArrowRight')).toBe(50 + KEY_STEP);
    expect(positionFromKey(50, 'ArrowUp')).toBe(50 + KEY_STEP);
    expect(positionFromKey(50, 'ArrowDown')).toBe(50 - KEY_STEP);
    expect(positionFromKey(50, 'ArrowRight', true)).toBe(50 + BIG_KEY_STEP);
    expect(positionFromKey(50, 'PageDown')).toBe(50 - BIG_KEY_STEP);
    expect(positionFromKey(50, 'PageUp')).toBe(50 + BIG_KEY_STEP);
  });

  it('uçlarda durur; Home/End uçlara gider; başka tuşa dokunmaz', () => {
    expect(positionFromKey(1, 'ArrowLeft')).toBe(0);
    expect(positionFromKey(99, 'ArrowRight', true)).toBe(100);
    expect(positionFromKey(40, 'Home')).toBe(0);
    expect(positionFromKey(40, 'End')).toBe(100);
    expect(positionFromKey(40, 'Enter')).toBeNull();
    expect(positionFromKey(40, 'a')).toBeNull();
  });

  it('üstteki katman soldan kırpılır', () => {
    expect(curtainClipPath(30)).toBe('inset(0 0 0 30%)');
    expect(curtainClipPath(-5)).toBe('inset(0 0 0 0%)');
    expect(curtainClipPath(120)).toBe('inset(0 0 0 100%)');
  });
});
