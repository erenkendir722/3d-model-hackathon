// Fotoğraf bindirme (PLAN: "Fotoğrafı olan görünümlerde kamera metadata.cameras değerlerinden kurulur"). Sahip: Anıl.
// metadata.cameras OpenCV kuralındadır (docs/api.md): X_kamera = R · X_dünya + t, kamerada x sağ, y aşağı, z ileri;
// piksel = K · X_kamera / z. K, backend'in kullandığı görüntüye göredir (EXIF'e göre döndürülmüş, küçültülmüş;
// boyutu width × height). Tarayıcı fotoğrafı aynı yönde gösterir; yalnız ölçek farklıdır, en-boy oranı aynıdır.
// three.js kamerası: konum ve yön R, t'den; izdüşüm K'den, fotoğraf görüntüleyiciye "contain" ile sığdırılmış gibi.
// Böylece fotoğraf CSS `object-fit: contain` ile görüntüleyicinin üstüne konunca model pikseli pikseline oturur.

import { Matrix4, Vector3, type PerspectiveCamera } from 'three';
import type { PhotoSlot } from '../../api/types';
import type { ViewId } from '../../three/cameraPresets';

type Row3 = readonly [number, number, number];
type Mat3 = readonly [Row3, Row3, Row3];

export interface PhotoCamera {
  view: PhotoSlot;
  /** İç parametreler (piksel): [[fx, s, cx], [0, fy, cy], [0, 0, 1]]. */
  K: Mat3;
  /** Dünya → kamera dönüşü (OpenCV). */
  R: Mat3;
  /** Dünya → kamera ötelemesi, metre. */
  t: readonly [number, number, number];
  /** K'nin ait olduğu görüntünün boyutu, piksel. */
  width: number;
  height: number;
}

const PHOTO_SLOTS: readonly PhotoSlot[] = ['front', 'right45', 'left45', 'right90', 'left90'];
/** R'nin dönme sayılması için R·Rᵀ'nin birimden en çok sapması (backend float64 → JSON, sapma ~1e-15). */
const ROTATION_TOLERANCE = 1e-3;
/** Fotoğrafın en-boy oranı kameranınkinden bu kadar farklıysa bindirilmez (yuvarlama ~0,1 %; yan yatmış ~%50+). */
const ASPECT_TOLERANCE = 0.02;

const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);

function vec3(value: unknown): [number, number, number] | null {
  return Array.isArray(value) && value.length === 3 && value.every(finite) ? [value[0], value[1], value[2]] : null;
}

function mat3(value: unknown): Mat3 | null {
  if (!Array.isArray(value) || value.length !== 3) return null;
  const rows = value.map(vec3);
  return rows[0] && rows[1] && rows[2] ? [rows[0], rows[1], rows[2]] : null;
}

function isRotation(R: Mat3): boolean {
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      const dot = R[i][0] * R[j][0] + R[i][1] * R[j][1] + R[i][2] * R[j][2];
      if (Math.abs(dot - (i === j ? 1 : 0)) > ROTATION_TOLERANCE) return false;
    }
  }
  const det =
    R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) -
    R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0]) +
    R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]);
  return det > 0; // yansıma değil
}

function parseCamera(value: unknown): PhotoCamera | null {
  if (typeof value !== 'object' || value === null) return null;
  const c = value as Record<string, unknown>;
  const view = PHOTO_SLOTS.find((slot) => slot === c.view);
  const K = mat3(c.K);
  const R = mat3(c.R);
  const t = vec3(c.t);
  const { width, height } = c;
  if (!view || !K || !R || !t || !finite(width) || !finite(height) || width <= 0 || height <= 0) return null;
  if (!(K[0][0] > 0) || !(K[1][1] > 0) || !isRotation(R)) return null;
  return { view, K, R, t, width, height };
}

/**
 * metadata.cameras'tan fotoğraf görünümlerinin kameraları. Bozuk ya da eksik kayıt atlanır (akış çökmez);
 * video kameraları ("video_<i>") alınmaz. Aynı görünümden birden çok varsa ilki. Herhangi bir nesne alır:
 * JobMetadata'nın `cameras` alanını tiplemesi gerekmez (TypeScript'in "zayıf tip" denetimine takılmasın).
 */
export function photoCamerasOf(metadata: object | null | undefined): PhotoCamera[] {
  const list = metadata ? (metadata as { readonly cameras?: unknown }).cameras : undefined;
  if (!Array.isArray(list)) return [];
  const cameras: PhotoCamera[] = [];
  for (const item of list) {
    const camera = parseCamera(item);
    if (camera && !cameras.some((c) => c.view === camera.view)) cameras.push(camera);
  }
  return cameras;
}

/** Görünümün fotoğraf kamerası; o açıdan fotoğraf yoksa (ör. alt görünüm, profil yüklenmemiş) null. */
export function photoCameraFor(cameras: readonly PhotoCamera[], view: ViewId): PhotoCamera | null {
  return cameras.find((camera) => camera.view === view) ?? null;
}

/** Görüntünün (W × H) kutuya (boxW × boxH) ortalanarak sığdırılması: CSS `object-fit: contain` ile aynı. */
export function containFit(width: number, height: number, boxWidth: number, boxHeight: number) {
  const scale = Math.min(boxWidth / width, boxHeight / height);
  return { scale, x: (boxWidth - width * scale) / 2, y: (boxHeight - height * scale) / 2 };
}

/**
 * Tarayıcıdaki fotoğraf (naturalWidth × naturalHeight, EXIF yönü uygulanmış) kameranın görüntüsüyle aynı en-boy
 * oranında mı? Değilse (yanlış dosya, yönü uygulanmamış fotoğraf) bindirme yanlış oturur; gösterilmez.
 */
export function photoMatchesCamera(camera: PhotoCamera, naturalWidth: number, naturalHeight: number): boolean {
  if (!(naturalWidth > 0) || !(naturalHeight > 0)) return false;
  const ratio = naturalWidth / naturalHeight / (camera.width / camera.height);
  return Math.abs(ratio - 1) <= ASPECT_TOLERANCE;
}

const basis = new Matrix4();
const axisX = new Vector3();
const axisY = new Vector3();
const axisZ = new Vector3();

/**
 * three.js kamerasını fotoğrafın kamerasına kurar: konum, yön ve izdüşüm. `viewWidth × viewHeight` görüntüleyicinin
 * CSS boyutu; fotoğraf bu kutuya `contain` ile sığdırılmış sayılır. Görüntüleyici her karede çağırır (R3F boyut
 * değişince izdüşümü fov/aspect'ten yeniden kurar; bu, onun üzerine yazar).
 */
export function applyPhotoCamera(
  camera: PerspectiveCamera,
  photo: PhotoCamera,
  viewWidth: number,
  viewHeight: number,
): void {
  const { K, R, t } = photo;
  // Kamera merkezi C = −Rᵀ·t. three.js kamerasının eksenleri: x = OpenCV x, y = −OpenCV y, z = −OpenCV z
  // (three.js kamerası −z'ye bakar, y yukarı). R'nin satırları kamera eksenlerinin dünyadaki yönleridir.
  camera.position.set(
    -(R[0][0] * t[0] + R[1][0] * t[1] + R[2][0] * t[2]),
    -(R[0][1] * t[0] + R[1][1] * t[1] + R[2][1] * t[2]),
    -(R[0][2] * t[0] + R[1][2] * t[1] + R[2][2] * t[2]),
  );
  axisX.set(R[0][0], R[0][1], R[0][2]);
  axisY.set(-R[1][0], -R[1][1], -R[1][2]);
  axisZ.set(-R[2][0], -R[2][1], -R[2][2]);
  camera.quaternion.setFromRotationMatrix(basis.makeBasis(axisX, axisY, axisZ));
  camera.updateMatrixWorld(true);

  // İzdüşüm: fotoğraf pikseli (u, v) görüntüleyicide (x + s·u, y + s·v) noktasına düşer.
  const fit = containFit(photo.width, photo.height, viewWidth, viewHeight);
  const s = fit.scale;
  const fx = s * K[0][0];
  const fy = s * K[1][1];
  const skew = s * K[0][1];
  const cx = fit.x + s * K[0][2];
  const cy = fit.y + s * K[1][2];
  const W = viewWidth;
  const H = viewHeight;
  const n = camera.near;
  const f = camera.far;
  camera.projectionMatrix.set(
    (2 * fx) / W, (-2 * skew) / W, 1 - (2 * cx) / W, 0,
    0, (2 * fy) / H, (2 * cy) / H - 1, 0,
    0, 0, -(f + n) / (f - n), (-2 * f * n) / (f - n),
    0, 0, -1, 0,
  );
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

/** HeadViewer `photoOverlay`: bir görünümün fotoğrafı ve kamerası. */
export interface PhotoOverlay {
  /** Fotoğrafın kamerası: `photoCameraFor(photoCamerasOf(metadata), view)`. */
  camera: PhotoCamera;
  /** Fotoğrafın adresi: `useOverlayPhotoUrl(view)` (sunucudaki işlenmiş fotoğraf; yoksa yükleme önizlemesi). */
  url: string;
  /** Fotoğrafın görünürlüğü: 0 yalnız model, 1 yalnız fotoğraf. Varsayılan 0,5. */
  opacity?: number;
}

/** Bindirme gösterilemedi: fotoğraf açılamadı ('load') ya da en-boy oranı kameranınkine uymuyor ('size'). */
export type PhotoOverlayError = 'load' | 'size';
