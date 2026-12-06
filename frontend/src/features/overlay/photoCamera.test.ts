import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Vector3 } from 'three';
import {
  applyPhotoCamera,
  containFit,
  photoCameraFor,
  photoCamerasOf,
  photoMatchesCamera,
  type PhotoCamera,
} from './photoCamera';

type M3 = [[number, number, number], [number, number, number], [number, number, number]];

/** Backend'in profil kamerası gibi (multiview_fit.py): kişinin çevresinde azimutla, yükseklik ve yuvarlanmayla. */
function orbitCamera(view: PhotoCamera['view'], azDeg: number, options: { elDeg?: number; rollDeg?: number } = {}) {
  const az = (azDeg * Math.PI) / 180;
  const el = ((options.elDeg ?? 0) * Math.PI) / 180;
  const roll = ((options.rollDeg ?? 0) * Math.PI) / 180;
  const d = 0.45;
  const c = new Vector3(-Math.sin(az) * Math.cos(el) * d, Math.sin(el) * d, Math.cos(az) * Math.cos(el) * d);
  const fwd = c.clone().negate().normalize();
  const right0 = new Vector3().crossVectors(fwd, new Vector3(0, 1, 0)).normalize();
  const down0 = new Vector3().crossVectors(fwd, right0);
  const right = right0.clone().multiplyScalar(Math.cos(roll)).addScaledVector(down0, Math.sin(roll));
  const down = new Vector3().crossVectors(fwd, right);
  const R: M3 = [right.toArray(), down.toArray(), fwd.toArray()];
  const t = [0, 1, 2].map((i) => -(R[i][0] * c.x + R[i][1] * c.y + R[i][2] * c.z)) as [number, number, number];
  const K: M3 = [
    [1480, 2, 610],
    [0, 1460, 790],
    [0, 0, 1],
  ];
  return { view, K, R, t, width: 1200, height: 1600 } satisfies PhotoCamera;
}

/** OpenCV: piksel = K · (R·X + t) / z, sonra fotoğrafın görüntüleyicideki (contain) yerine. */
function expectedPixel(photo: PhotoCamera, p: Vector3, viewW: number, viewH: number): [number, number] {
  const { K, R, t } = photo;
  const xc = [0, 1, 2].map((i) => R[i][0] * p.x + R[i][1] * p.y + R[i][2] * p.z + t[i]);
  const u = (K[0][0] * xc[0] + K[0][1] * xc[1]) / xc[2] + K[0][2];
  const v = (K[1][1] * xc[1]) / xc[2] + K[1][2];
  const fit = containFit(photo.width, photo.height, viewW, viewH);
  return [fit.x + fit.scale * u, fit.y + fit.scale * v];
}

function screenPixel(camera: PerspectiveCamera, p: Vector3, viewW: number, viewH: number): [number, number] {
  const ndc = p.clone().project(camera);
  return [((ndc.x + 1) / 2) * viewW, ((1 - ndc.y) / 2) * viewH];
}

/** Yüzün çevresinde (±8 cm) sabit tohumlu noktalar. */
function points(count: number): Vector3[] {
  let seed = 7;
  const random = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  return Array.from({ length: count }, () => new Vector3(random() * 0.08, random() * 0.08, 0.02 + random() * 0.08));
}

describe('fotoğraf kamerası → three.js (bindirme)', () => {
  const cameras = [
    orbitCamera('front', 0),
    orbitCamera('right45', 45, { elDeg: 4, rollDeg: 3 }),
    orbitCamera('left90', -90, { elDeg: -6, rollDeg: -2 }),
  ];
  it.each(cameras.flatMap((photo) => [[photo, 800, 600] as const, [photo, 300, 900] as const]))(
    '%# her nokta fotoğraftaki pikseline düşer (%s, %i × %i görüntüleyici)',
    (photo, viewW, viewH) => {
      const camera = new PerspectiveCamera(30, viewW / viewH, 0.01, 10);
      applyPhotoCamera(camera, photo, viewW, viewH);
      for (const p of points(50)) {
        const [ex, ey] = expectedPixel(photo, p, viewW, viewH);
        const [sx, sy] = screenPixel(camera, p, viewW, viewH);
        expect(sx).toBeCloseTo(ex, 6);
        expect(sy).toBeCloseTo(ey, 6);
      }
    },
  );

  it('kamera fotoğrafın çekildiği yerde ve baktığı yöne bakar; yakın nokta derinlikte önde', () => {
    const photo = orbitCamera('right45', 45, { elDeg: 4 });
    const camera = new PerspectiveCamera(30, 1, 0.01, 10);
    applyPhotoCamera(camera, photo, 600, 600);
    expect(camera.position.length()).toBeCloseTo(0.45, 9);
    expect(camera.position.x).toBeLessThan(0); // sağ çapraz: kişinin sağı = −X (docs/conventions.md)
    const forward = camera.getWorldDirection(new Vector3());
    for (let k = 0; k < 3; k++) expect(forward.getComponent(k)).toBeCloseTo(photo.R[2][k], 9);
    const near = new Vector3(0, 0, 0.1).project(camera).z;
    const far = new Vector3(0, 0, -0.1).project(camera).z;
    expect(near).toBeLessThan(far);
    expect(near).toBeGreaterThan(-1);
    expect(far).toBeLessThan(1);
  });

  it('docs/api.md örneği: ön kamera +Z\'de, kişinin solu (+X) görüntünün sağında', () => {
    const photo = photoCamerasOf({
      cameras: [
        {
          view: 'front',
          K: [[1450, 0, 600], [0, 1450, 800], [0, 0, 1]],
          R: [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
          t: [0, 0, 0.45],
          width: 1200,
          height: 1600,
        },
      ],
    })[0];
    const camera = new PerspectiveCamera(30, 1, 0.01, 10);
    applyPhotoCamera(camera, photo, 600, 800);
    camera.position.toArray().forEach((v, k) => expect(v).toBeCloseTo([0, 0, 0.45][k], 12));
    const [x, y] = screenPixel(camera, new Vector3(0.01, 0.01, 0), 600, 800);
    expect(x).toBeGreaterThan(300); // sol yanak sağda
    expect(y).toBeLessThan(400); // yukarısı yukarıda
  });

  it('izdüşüm görüntüleyici boyutu değişince yeniden kurulur (R3F fov/aspect\'ten kursa da üstüne yazılır)', () => {
    const photo = cameras[1];
    const camera = new PerspectiveCamera(30, 2, 0.01, 10);
    camera.updateProjectionMatrix();
    applyPhotoCamera(camera, photo, 1000, 500);
    const p = new Vector3(0.02, 0.01, 0.08);
    const [ex, ey] = expectedPixel(photo, p, 1000, 500);
    const [sx, sy] = screenPixel(camera, p, 1000, 500);
    expect(Math.hypot(sx - ex, sy - ey)).toBeLessThan(1e-6);
    const inverse = camera.projectionMatrix.clone().multiply(camera.projectionMatrixInverse);
    expect(inverse.elements.every((v, k) => Math.abs(v - (k % 5 === 0 ? 1 : 0)) < 1e-9)).toBe(true);
  });
});

describe('metadata.cameras ayrıştırma', () => {
  const good = orbitCamera('front', 0);
  it('geçerli fotoğraf kameraları alınır; video, bozuk ve tekrar eden kayıtlar atlanır', () => {
    const cameras = photoCamerasOf({
      cameras: [
        good,
        { ...orbitCamera('right45', 45), view: 'video_0' },
        { ...orbitCamera('right45', 45), R: [[2, 0, 0], [0, 1, 0], [0, 0, 1]] }, // dönme değil
        { ...orbitCamera('left45', -45), R: [[-1, 0, 0], [0, 1, 0], [0, 0, 1]] }, // yansıma
        { ...orbitCamera('right90', 90), width: 0 },
        { ...orbitCamera('left90', -90), K: [[Number.NaN, 0, 0], [0, 1, 0], [0, 0, 1]] },
        { ...orbitCamera('front', 10) }, // ikinci ön kamera
        orbitCamera('left45', -45),
        null,
        'ön',
      ],
    });
    expect(cameras.map((c) => c.view)).toEqual(['front', 'left45']);
    expect(cameras[0].t).toEqual(good.t);
    expect(photoCameraFor(cameras, 'left45')?.view).toBe('left45');
    expect(photoCameraFor(cameras, 'bottom')).toBeNull();
    expect(photoCameraFor(cameras, 'right90')).toBeNull();
  });

  it.each([null, undefined, {}, { cameras: 'yok' }, { cameras: {} }])('%o → boş liste', (metadata) => {
    expect(photoCamerasOf(metadata as { cameras?: unknown } | null)).toEqual([]);
  });

  it('fotoğraf en-boy oranı kamerayla aynıysa bindirilir (ölçek farkı serbest), yan yatmışsa bindirilmez', () => {
    expect(photoMatchesCamera(good, 3000, 4000)).toBe(true); // asıl fotoğraf, backend 1200 × 1600'e küçültmüş
    expect(photoMatchesCamera(good, 1201, 1600)).toBe(true); // yuvarlama
    expect(photoMatchesCamera(good, 4000, 3000)).toBe(false); // EXIF yönü uygulanmamış
    expect(photoMatchesCamera(good, 1200, 1200)).toBe(false);
    expect(photoMatchesCamera(good, 0, 1600)).toBe(false);
  });

  it('contain: kutuya ortalanarak sığar', () => {
    expect(containFit(1200, 1600, 600, 600)).toEqual({ scale: 0.375, x: 75, y: 0 });
    expect(containFit(1200, 1600, 600, 1000)).toEqual({ scale: 0.5, x: 0, y: 100 });
  });
});

it('photoCamerasOf, cameras alanını tiplemeyen metadata nesnesini de kabul eder (JobMetadata)', () => {
  interface MetadataLike {
    pivot?: Readonly<Record<string, unknown>>;
    topology?: string;
  }
  const raw = {
    topology: 'FLAME2023',
    cameras: [{ view: 'front', K: [[1450, 0, 600], [0, 1450, 800], [0, 0, 1]], R: [[1, 0, 0], [0, -1, 0], [0, 0, -1]], t: [0, 0, 0.45], width: 1200, height: 1600 }],
  };
  const metadata: MetadataLike = raw;
  expect(photoCamerasOf(metadata).map((c) => c.view)).toEqual(['front']);
});
