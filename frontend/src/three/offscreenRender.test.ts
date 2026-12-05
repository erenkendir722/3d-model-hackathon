import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Vector3 } from 'three';
import { VIEW_DISTANCE_M, VIEW_IDS, VIEW_PRESETS } from './cameraPresets';
import { keyLightPosition } from './lighting';
import { placeViewCamera } from './offscreenRender';

const TARGET = new Vector3(0.002, 0.01, 0.07); // burnun ortası (m), orijinde değil

function camera(view: (typeof VIEW_IDS)[number], distance = VIEW_DISTANCE_M) {
  const c = new PerspectiveCamera(30, 1, 0.01, 10);
  placeViewCamera(c, view, TARGET, distance);
  return c;
}

describe('pafta görünüm kamerası (F17)', () => {
  it.each(VIEW_IDS)('%s: görüntüleyicideki standart görünümle aynı konum, hedefe bakar', (view) => {
    const c = camera(view);
    // Beklenen konum küresel koordinatlardan bağımsız hesaplanır (azimut + = kişinin sağı = −X, yükseklik + = yukarı).
    const az = (VIEW_PRESETS[view].azimuthDeg * Math.PI) / 180;
    const el = (VIEW_PRESETS[view].elevationDeg * Math.PI) / 180;
    const d = VIEW_DISTANCE_M;
    const expected = [
      TARGET.x - d * Math.cos(el) * Math.sin(az),
      TARGET.y + d * Math.sin(el),
      TARGET.z + d * Math.cos(el) * Math.cos(az),
    ];
    for (let a = 0; a < 3; a++) expect(c.position.getComponent(a)).toBeCloseTo(expected[a], 12);
    const toTarget = TARGET.clone().sub(c.position).normalize();
    expect(c.getWorldDirection(new Vector3()).dot(toTarget)).toBeCloseTo(1, 9);
  });

  it('yönler sözleşmeye uygun: ön +Z, sağ profil kişinin sağında (−X), alt aşağıdan', () => {
    expect(camera('front').position.z - TARGET.z).toBeCloseTo(VIEW_DISTANCE_M, 12);
    expect(camera('right90').position.x - TARGET.x).toBeCloseTo(-VIEW_DISTANCE_M, 12);
    expect(camera('left90').position.x - TARGET.x).toBeCloseTo(VIEW_DISTANCE_M, 12);
    expect(camera('bottom').position.y).toBeLessThan(TARGET.y);
  });

  it('ekranda yukarı +Y: kamera yuvarlanmaz', () => {
    for (const view of VIEW_IDS) {
      const up = new Vector3(0, 1, 0).applyQuaternion(camera(view).quaternion);
      const right = new Vector3(1, 0, 0).applyQuaternion(camera(view).quaternion);
      expect(right.y).toBeCloseTo(0, 9); // yatay çizgiler yatay kalır
      expect(up.y).toBeGreaterThan(0);
    }
  });

  it('uzaklık verilince kadraj yakınlaşır, yön aynı kalır', () => {
    const near = camera('right45', 0.35);
    expect(near.position.distanceTo(TARGET)).toBeCloseTo(0.35, 12);
    expect(near.quaternion.angleTo(camera('right45').quaternion)).toBeCloseTo(0, 6);
  });
});

describe('anahtar ışık (görüntüleyici ve pafta ortak)', () => {
  it('önde: kameranın sağ-üstünde, uzaklıkla ölçekli', () => {
    const c = camera('front');
    const key = keyLightPosition(c, TARGET, new Vector3()).sub(c.position);
    expect(key.x).toBeCloseTo(0.4 * VIEW_DISTANCE_M, 9);
    expect(key.y).toBeCloseTo(0.5 * VIEW_DISTANCE_M, 9);
    expect(key.z).toBeCloseTo(0, 9);
  });

  it('her görünümde hedefe göre aynı açıdan (kamerayla birlikte döner)', () => {
    const angle = (view: (typeof VIEW_IDS)[number]) => {
      const c = camera(view);
      const key = keyLightPosition(c, TARGET, new Vector3()).sub(TARGET);
      return key.angleTo(c.position.clone().sub(TARGET));
    };
    for (const view of VIEW_IDS) expect(angle(view)).toBeCloseTo(angle('front'), 9);
  });
});
