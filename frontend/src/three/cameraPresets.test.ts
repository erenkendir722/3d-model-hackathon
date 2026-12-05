import { describe, expect, it } from 'vitest';
import { VIEW_DISTANCE_M, VIEW_IDS, VIEW_PRESETS, cameraPosition } from './cameraPresets';

describe('kamera ön ayarları', () => {
  it('6 standart görünüm var', () => {
    expect(VIEW_IDS).toHaveLength(6);
    for (const id of VIEW_IDS) expect(VIEW_PRESETS[id].id).toBe(id);
  });

  it('ön görünüm +Z ekseninde', () => {
    const [x, y, z] = cameraPosition(VIEW_PRESETS.front, 1);
    expect(x).toBeCloseTo(0);
    expect(y).toBeCloseTo(0);
    expect(z).toBeCloseTo(1);
  });

  it('sağ profil kişinin sağında (−X), sol profil +X', () => {
    const [xr, , zr] = cameraPosition(VIEW_PRESETS.right90, 1);
    expect(xr).toBeCloseTo(-1);
    expect(zr).toBeCloseTo(0);
    const [xl] = cameraPosition(VIEW_PRESETS.left90, 1);
    expect(xl).toBeCloseTo(1);
  });

  it('alt görünüm aşağıdan bakar', () => {
    const [, y, z] = cameraPosition(VIEW_PRESETS.bottom, 1);
    expect(y).toBeLessThan(0);
    expect(z).toBeGreaterThan(0);
  });

  it('kamera hedefle birlikte kayar, hedefe uzaklık sabit kalır', () => {
    const target = [0.01, 0.02, 0.1] as const;
    for (const id of VIEW_IDS) {
      const [x, y, z] = cameraPosition(VIEW_PRESETS[id], VIEW_DISTANCE_M, target);
      expect(Math.hypot(x - target[0], y - target[1], z - target[2])).toBeCloseTo(VIEW_DISTANCE_M, 9);
    }
    const [x, y, z] = cameraPosition(VIEW_PRESETS.front, VIEW_DISTANCE_M, target);
    expect([x, y, z]).toEqual([0.01, 0.02, 0.1 + VIEW_DISTANCE_M]);
  });
});
