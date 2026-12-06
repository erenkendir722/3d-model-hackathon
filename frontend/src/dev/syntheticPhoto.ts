// Bindirmeyi denemek için sentetik "fotoğraf" (kişisel veri yok). Sahip: Anıl.
// Kameralar backend'in kurgusuyla (multiview_fit.py): kişinin çevresinde 0,45 m'de, OpenCV R, t; K'de görüntü merkezi
// bilerek ortadan kaydırılmış. Fotoğraf, sentetik yüzün üçgenleri OpenCV formülüyle (piksel = K·(R·X + t)/z)
// çizilerek üretilir: bindirme doğruysa modelin silüeti bu çizime pikseli pikseline oturur.

import type { BufferGeometry } from 'three';
import type { PhotoSlot } from '../api/types';
import type { PhotoCamera } from '../features/overlay/photoCamera';

const AZIMUTH_DEG: Record<PhotoSlot, number> = { front: 0, right45: 45, left45: -45, right90: 90, left90: -90 };
export const SYNTHETIC_PHOTO_SIZE = { width: 900, height: 1200 } as const;
const DISTANCE_M = 0.45;

type Row = [number, number, number];

/** Görünümün sentetik kamerası; kamera merkezi (−sin az·d, 0, cos az·d), azimut + = kişinin sağı (−X). */
export function syntheticPhotoCamera(view: PhotoSlot): PhotoCamera {
  const az = (AZIMUTH_DEG[view] * Math.PI) / 180;
  const c: Row = [-Math.sin(az) * DISTANCE_M, 0, Math.cos(az) * DISTANCE_M];
  const fwd: Row = [-c[0] / DISTANCE_M, 0, -c[2] / DISTANCE_M];
  const right: Row = [-fwd[2], 0, fwd[0]]; // fwd × (0, 1, 0)
  const down: Row = [
    fwd[1] * right[2] - fwd[2] * right[1],
    fwd[2] * right[0] - fwd[0] * right[2],
    fwd[0] * right[1] - fwd[1] * right[0],
  ];
  const R: [Row, Row, Row] = [right, down, fwd];
  const t: Row = [0, 1, 2].map((i) => -(R[i][0] * c[0] + R[i][1] * c[1] + R[i][2] * c[2])) as Row;
  const { width, height } = SYNTHETIC_PHOTO_SIZE;
  const K: [Row, Row, Row] = [
    [1300, 0, width * 0.5 + 37],
    [0, 1300, height * 0.5 - 52],
    [0, 0, 1],
  ];
  return { view, K, R, t, width, height };
}

/** Üçgenleri kameradan fotoğrafa çizer (saydam zemin, düz renk); PNG data URL. */
export function syntheticPhoto(geometry: BufferGeometry, camera: PhotoCamera): string {
  const canvas = document.createElement('canvas');
  canvas.width = camera.width;
  canvas.height = camera.height;
  const context = canvas.getContext('2d');
  if (!context) return '';
  const positions = geometry.getAttribute('position');
  const { K, R, t } = camera;
  const u = new Float64Array(positions.count);
  const v = new Float64Array(positions.count);
  for (let i = 0; i < positions.count; i++) {
    const p = [positions.getX(i), positions.getY(i), positions.getZ(i)];
    const xc = [0, 1, 2].map((k) => R[k][0] * p[0] + R[k][1] * p[1] + R[k][2] * p[2] + t[k]);
    u[i] = (K[0][0] * xc[0] + K[0][1] * xc[1]) / xc[2] + K[0][2];
    v[i] = (K[1][1] * xc[1]) / xc[2] + K[1][2];
  }
  const index = geometry.getIndex();
  context.fillStyle = '#2f6f5e';
  context.beginPath();
  const count = index ? index.count : positions.count;
  for (let k = 0; k + 2 < count; k += 3) {
    const [a, b0, c0] = [0, 1, 2].map((j) => (index ? index.getX(k + j) : k + j));
    // Hepsi aynı yönde dolanır: ters dönen (arkası görünen) üçgen 'nonzero' kuralında ötekini silmesin.
    const flip = (u[b0] - u[a]) * (v[c0] - v[a]) - (v[b0] - v[a]) * (u[c0] - u[a]) < 0;
    const [b, c] = flip ? [c0, b0] : [b0, c0];
    context.moveTo(u[a], v[a]);
    context.lineTo(u[b], v[b]);
    context.lineTo(u[c], v[c]);
    context.closePath();
  }
  context.fill('nonzero');
  return canvas.toDataURL('image/png');
}
