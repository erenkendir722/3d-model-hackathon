// Burun çerçevesi (F6): araç alanları bu çerçevedeki koordinatlarla tanımlanır. Sahip: Anıl.
// Üç orta hat noktası yeter: nasion (kök), pronasale (uç), subnasale (taban). Backend bunları
// metadata.pivot içinde verir; FLAME'de de yer tutucu kafada da aynı kod çalışır. Bölge listesi gerekmez.
// Çerçeve: +Y yukarı, +Z ileri, +X kişinin solu, metre (docs/conventions.md).

import type { Vec3 } from '../../three/cameraPresets';

export interface NoseAnchors {
  nasion: Vec3;
  pronasale: Vec3;
  subnasale: Vec3;
}

export interface NoseFrame {
  /** Yüzeye oturtulmuş noktalar. */
  anchors: NoseAnchors;
  /** Orta düzlemin x'i (nasion ile subnasale'nin ortası; eğri burunda uç kayabilir, bunlar kaymaz). */
  midX: number;
  /** Burun uzunluğu, nasion → pronasale (m). */
  length: number;
  /** length / 45 mm. Alanların boyutları ortalama buruna göre yazılır, bununla kişinin burnuna ölçeklenir. */
  scale: number;
  /** Sırt ekseni: kökten uca, orta düzlemde birim vektör. */
  axis: Vec3;
  /** Sırt çizgisine dik, dışa (öne-yukarı) bakan birim vektör. */
  dorsalNormal: Vec3;
  /** Taban ekseni: uçtan subnasale'ye birim vektör. */
  baseAxis: Vec3;
  /** Uç → subnasale uzaklığı (m). */
  baseLength: number;
  /** Uç–subnasale çizgisine dik, dışa (aşağı) bakan birim vektör. */
  baseNormal: Vec3;
  /** Burun merkezi (üç noktanın ortası); güvenlik zarfı buna göre. */
  center: Vec3;
}

/** Vertex başına burun koordinatları (hepsi kaynak vertex sırasıyla). */
export interface NoseCoords {
  count: number;
  /** Orta düzlemden yanal uzaklık, işaretli (+ = kişinin solu), m. */
  x: Float64Array;
  /** Sırt ekseni boyunca konum: 0 = nasion, 1 = pronasale. */
  sd: Float64Array;
  /** Nasion–pronasale çizgisinin üstündeki yükseklik (dışa +), m. */
  hd: Float64Array;
  /** Taban ekseni boyunca konum: 0 = pronasale, 1 = subnasale. */
  sb: Float64Array;
  /** Pronasale–subnasale çizgisinin dışındaki uzaklık (aşağı +), m. */
  hb: Float64Array;
  /** Subnasale'ye göre yükseklik (m). */
  dy: Float64Array;
  /** Subnasale'ye göre ilerilik (m). */
  dz: Float64Array;
  /** Burun merkezine uzaklık (m). */
  r: Float64Array;
}

const MM = 0.001;
/** Ortalama yetişkin burun uzunluğu (nasion → pronasale). */
export const REFERENCE_NOSE_LENGTH_M = 45 * MM;
/** Burun noktaları ucun en çok bu kadar gerisinde aranır (kapalı kafada ensenin karışmaması için). */
const FRONT_DEPTH_M = 45 * MM;
/** Çerçevenin kabul edildiği en büyük kök-uç ve uç-taban uzunlukları. */
const MAX_NOSE_LENGTH_M = 75 * MM;
const MAX_BASE_LENGTH_M = 35 * MM;

function isVec3(value: unknown): value is Vec3 {
  return Array.isArray(value) && value.length === 3 && value.every((v) => typeof v === 'number' && Number.isFinite(v));
}

/** metadata.pivot → burun noktaları. Üçünden biri eksik ya da bozuksa null. */
export function anchorsFromPivot(pivot: unknown): NoseAnchors | null {
  if (typeof pivot !== 'object' || pivot === null) return null;
  const { nasion, pronasale, subnasale } = pivot as Record<string, unknown>;
  if (!isVec3(nasion) || !isVec3(pronasale) || !isVec3(subnasale)) return null;
  return { nasion, pronasale, subnasale };
}

function vertexAt(positions: ArrayLike<number>, i: number): Vec3 {
  return [positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]];
}

/**
 * metadata yokken (ör. geliştirici sahnesinde yerel GLB) noktaları orta hat profilinden tahmin eder:
 * uç = orta hattın en öndeki noktası; kök ve taban = ucun üstündeki ve altındaki en derin profil noktası.
 */
export function estimateAnchors(positions: ArrayLike<number>): NoseAnchors | null {
  const count = Math.floor(positions.length / 3);
  if (count === 0) return null;
  let minX = Infinity;
  let maxX = -Infinity;
  for (let i = 0; i < count; i++) {
    const x = positions[3 * i];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
  }
  const midX = (minX + maxX) / 2;

  let midline: number[] = [];
  for (const halfWidth of [3 * MM, 6 * MM]) {
    midline = [];
    for (let i = 0; i < count; i++) if (Math.abs(positions[3 * i] - midX) <= halfWidth) midline.push(i);
    if (midline.length >= 10) break;
  }
  if (midline.length === 0) return null;

  let tip = midline[0];
  for (const i of midline) if (positions[3 * i + 2] > positions[3 * tip + 2]) tip = i;
  const [, tipY, tipZ] = vertexAt(positions, tip);

  // Ön profil: 2 mm'lik y dilimlerinde en öndeki (z'si en büyük) orta hat vertex'i. Kapalı kafada (FLAME)
  // yüzün seyrek olduğu dilimlerde orta hatta yalnız ense kalabilir; "en derin" nokta orada bulunup bütün kafa
  // oynamasın diye yalnız ön yarıya bakılır: kök ve taban gerçek yüzlerde ucun 15-30 mm gerisindedir.
  const BIN = 2 * MM;
  const minZ = tipZ - FRONT_DEPTH_M;
  const front = new Map<number, number>();
  for (const i of midline) {
    if (positions[3 * i + 2] < minZ) continue;
    const key = Math.round((positions[3 * i + 1] - tipY) / BIN);
    const best = front.get(key);
    if (best === undefined || positions[3 * i + 2] > positions[3 * best + 2]) front.set(key, i);
  }
  const deepest = (from: number, to: number, fallback: number): number | null => {
    let found: number | null = null;
    for (const [key, i] of front) {
      const dy = key * BIN;
      if (dy < from || dy > to) continue;
      if (found === null || positions[3 * i + 2] < positions[3 * found + 2]) found = i;
    }
    if (found === null) return null;
    // Aralığın ucunda kaldıysa gerçek bir çukur yok (ör. yer tutucu kafa): tipik konuma en yakın dilimi al.
    const foundDy = positions[3 * found + 1] - tipY;
    if (Math.abs(foundDy - from) < BIN || Math.abs(foundDy - to) < BIN) {
      let nearestKey: number | null = null;
      for (const key of front.keys()) {
        if (nearestKey === null || Math.abs(key * BIN - fallback) < Math.abs(nearestKey * BIN - fallback)) nearestKey = key;
      }
      return nearestKey === null ? null : (front.get(nearestKey) ?? null);
    }
    return found;
  };
  const nasion = deepest(15 * MM, 60 * MM, 38 * MM);
  const subnasale = deepest(-30 * MM, -6 * MM, -18 * MM);
  if (nasion === null || subnasale === null) return null;
  const anchors: NoseAnchors = {
    nasion: vertexAt(positions, nasion),
    pronasale: vertexAt(positions, tip),
    subnasale: vertexAt(positions, subnasale),
  };
  if (anchors.nasion[2] > tipZ - 3 * MM || anchors.subnasale[2] > tipZ - 3 * MM) return null;
  return anchors;
}

/**
 * Noktayı en yakın orta hat vertex'ine oturtur. Yer tutucu kafada pivot yüzeyden birkaç mm uzakta
 * olabilir; alanların merkezi yüzeyde olmalı ki en büyük yer değiştirme tam kaydırıcı değeri olsun.
 */
export function snapToSurface(point: Vec3, positions: ArrayLike<number>, maxLateral = 4 * MM): Vec3 {
  const count = Math.floor(positions.length / 3);
  let best = -1;
  let bestDistance = Infinity;
  for (let i = 0; i < count; i++) {
    const dx = positions[3 * i] - point[0];
    if (Math.abs(dx) > maxLateral) continue;
    const dy = positions[3 * i + 1] - point[1];
    const dz = positions[3 * i + 2] - point[2];
    const distance = dx * dx + dy * dy + dz * dz;
    if (distance < bestDistance) {
      bestDistance = distance;
      best = i;
    }
  }
  return best < 0 ? point : vertexAt(positions, best);
}

function normalize2(y: number, z: number): Vec3 | null {
  const length = Math.hypot(y, z);
  return length > 1e-9 ? [0, y / length, z / length] : null;
}

/** Orta düzlemde (x = 0) vektöre dik birim vektör; `away` noktasından uzağa bakan yön seçilir. */
function sagittalNormal(direction: Vec3, from: Vec3, away: Vec3): Vec3 {
  const toAway = (away[1] - from[1]) * -direction[2] + (away[2] - from[2]) * direction[1];
  return toAway > 0 ? [0, direction[2], -direction[1]] : [0, -direction[2], direction[1]];
}

/** Çerçeveyi kurar. Noktalar çakışık ya da aynı doğru üzerindeyse null (araçlar devre dışı kalır, akış çökmez). */
export function buildNoseFrame(anchors: NoseAnchors): NoseFrame | null {
  const { nasion: n, pronasale: p, subnasale: s } = anchors;
  const axis = normalize2(p[1] - n[1], p[2] - n[2]);
  const baseAxis = normalize2(s[1] - p[1], s[2] - p[2]);
  if (!axis || !baseAxis) return null;
  const length = Math.hypot(p[1] - n[1], p[2] - n[2]);
  const baseLength = Math.hypot(s[1] - p[1], s[2] - p[2]);
  // Gerçek burunda kök-uç 35-60 mm, uç-taban 10-25 mm. Sınırların dışı yanlış bulunmuş bir noktadır
  // (ör. nasion ensede); çerçeve kurulursa alanlar bütün kafayı kaplar. O zaman araçlar kapanır.
  if (length < 15 * MM || baseLength < 5 * MM) return null;
  if (length > MAX_NOSE_LENGTH_M || baseLength > MAX_BASE_LENGTH_M) return null;
  // Subnasale sırt çizgisinden en az 3 mm uzakta olmalı; yoksa "dışarı" yönü belirsiz.
  const sOffset = Math.abs((s[1] - n[1]) * -axis[2] + (s[2] - n[2]) * axis[1]);
  if (sOffset < 3 * MM) return null;
  return {
    anchors,
    midX: (n[0] + s[0]) / 2,
    length,
    scale: length / REFERENCE_NOSE_LENGTH_M,
    axis,
    dorsalNormal: sagittalNormal(axis, n, s),
    baseAxis,
    baseLength,
    baseNormal: sagittalNormal(baseAxis, p, n),
    center: [(n[0] + p[0] + s[0]) / 3, (n[1] + p[1] + s[1]) / 3, (n[2] + p[2] + s[2]) / 3],
  };
}

export function noseCoords(positions: ArrayLike<number>, frame: NoseFrame): NoseCoords {
  const count = Math.floor(positions.length / 3);
  const coords: NoseCoords = {
    count,
    x: new Float64Array(count),
    sd: new Float64Array(count),
    hd: new Float64Array(count),
    sb: new Float64Array(count),
    hb: new Float64Array(count),
    dy: new Float64Array(count),
    dz: new Float64Array(count),
    r: new Float64Array(count),
  };
  const { nasion: n, pronasale: p, subnasale: s } = frame.anchors;
  const { axis: a, dorsalNormal: nd, baseAxis: b, baseNormal: nb, center: c } = frame;
  for (let i = 0; i < count; i++) {
    const x = positions[3 * i];
    const y = positions[3 * i + 1];
    const z = positions[3 * i + 2];
    coords.x[i] = x - frame.midX;
    coords.sd[i] = ((y - n[1]) * a[1] + (z - n[2]) * a[2]) / frame.length;
    coords.hd[i] = (y - n[1]) * nd[1] + (z - n[2]) * nd[2];
    coords.sb[i] = ((y - p[1]) * b[1] + (z - p[2]) * b[2]) / frame.baseLength;
    coords.hb[i] = (y - p[1]) * nb[1] + (z - p[2]) * nb[2];
    coords.dy[i] = y - s[1];
    coords.dz[i] = z - s[2];
    coords.r[i] = Math.hypot(x - c[0], y - c[1], z - c[2]);
  }
  return coords;
}
