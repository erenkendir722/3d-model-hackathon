// Sentetik yüz (yalnız test ve geliştirme). Sahip: Anıl.
// Kişisel veri içermez: matematiksel bir yüzey üzerinde simetrik bir burun. FLAME şablonu gelene kadar
// deformasyon motoru bununla sınanır. Kanonik çerçeve: +Y yukarı, +Z ileri, +X kişinin solu, metre.

import { BufferAttribute, BufferGeometry } from 'three';
import type { NoseAnchors } from '../features/deform/noseFrame';
import { computeSeamlessNormals } from '../three/headModel';

const MM = 0.001;

export interface SyntheticFaceOptions {
  /** Izgara aralığı, mm (FLAME'in burun bölgesi ≈ 2–3 mm). */
  spacingMm?: number;
  /** Sırtın ortasında, nasion–pronasale çizgisinin üstüne eklenen dikey kemer, mm. */
  humpMm?: number;
  /** Burnun uca doğru artan yanal kayması (eğrilik), mm; + = kişinin solu. */
  deviationMm?: number;
  /** x = `seamXmm` sütununu çoğaltarak UV dikişi taklit eder (vertex_map ile birleşir). */
  seamXmm?: number | null;
  /**
   * Verilirse kanatlar orta hattan bu uzaklıkta (alare, mm) keskin, yana bakan bir duvarla biter: gerçek
   * burundaki kanat-yanak oluğu gibi (motor kanadı ölçer, alae.ts). Verilmezse kanat yüze yumuşakça karışır
   * ve ölçülemez (kanat pencereleri burun uzunluğuyla ölçeklenir).
   */
  alarHalfWidthMm?: number | null;
}

export interface SyntheticFace {
  geometry: BufferGeometry;
  /** GLB vertex → kaynak vertex (dikiş kopyaları asıllarına gider). */
  vertexMap: Uint32Array;
  anchors: NoseAnchors;
  /** Izgaranın sütun/satır sayısı ve aralığı (testlerde ayna eşi bulmak için). */
  grid: { nx: number; ny: number; spacing: number; x0: number; y0: number };
}

// Burnun orta hat noktaları (mm, yüz tabanına göre): nasion üstte, uç 40 mm aşağıda ve 22 mm önde.
const NASION_Y = 30;
const TIP_Y = -10;
const SUBNASALE_Y = -22;
const TIP_HEIGHT = 22;
const BASE_Z = 90;

function smooth01(t: number): number {
  const x = Math.min(1, Math.max(0, t));
  return x * x * (3 - 2 * x);
}

/** Yüz tabanı (mm): yanlara doğru geriye kıvrılan yüzey, kaş ve üst dudak kabartısı. */
function faceZ(x: number, y: number): number {
  const brow = 3 * Math.exp(-(((y - 44) / 8) ** 2) - (x / 22) ** 2);
  const lip = 5 * Math.exp(-(((y + 34) / 7) ** 2) - (x / 22) ** 2);
  return BASE_Z - (0.5 * x * x) / 80 + brow + lip;
}

/** Orta hattaki burun yüksekliği (mm, yüz tabanının üstünde). */
function ridgeHeight(y: number, humpMm: number): number {
  if (y >= NASION_Y || y <= SUBNASALE_Y) return 0;
  if (y >= TIP_Y) {
    const t = (NASION_Y - y) / (NASION_Y - TIP_Y); // 0 = nasion, 1 = uç
    return TIP_HEIGHT * t + humpMm * Math.sin(Math.PI * t) ** 2;
  }
  const t = (y - SUBNASALE_Y) / (TIP_Y - SUBNASALE_Y); // 0 = subnasale, 1 = uç
  return TIP_HEIGHT * (1 - (1 - t) ** 2);
}

/** Burnun yarı genişliği (mm): kökte dar, tabanda geniş. */
function halfWidth(y: number): number {
  return 6 + 9 * smooth01((NASION_Y - y) / (NASION_Y - TIP_Y + 6));
}

/** Keskin kanadın yan duvarı: 4 mm'lik kanat bu genişlikte (mm) iner; en dik eğim 3 (normal ~0,95 yana). */
const ALAR_WALL_MM = 2;
/** Duvarın, yana bakan (eğim > ~1,7) en dış noktası duvar başlangıcından bu kadar dışarıdadır (alare). */
const ALARE_IN_WALL_MM = 1.7;

/** Keskin kanadın yanal profili (0..1), u = |x| (mm): içte yumuşak tümsek, dışta dik duvar. */
function crispAlarProfile(u: number, alarHalfWidthMm: number): number {
  const wall = alarHalfWidthMm - ALARE_IN_WALL_MM;
  if (u <= wall) return Math.exp(-(((u - wall) / 4) ** 2));
  return 1 - smooth01((u - wall) / ALAR_WALL_MM);
}

function noseZ(x: number, y: number, humpMm: number, deviationMm: number, alarHalfWidthMm: number | null): number {
  const shift = deviationMm * smooth01((NASION_Y - y) / (NASION_Y - TIP_Y));
  const t = (x - shift) / halfWidth(y);
  const cross = Math.abs(t) < 1 ? (1 - t * t) ** 2 : 0;
  const alae =
    alarHalfWidthMm === null
      ? 4 * Math.exp(-(((Math.abs(x) - 13) / 4) ** 2) - ((y - (SUBNASALE_Y + 5)) / 5) ** 2)
      : 4 * crispAlarProfile(Math.abs(x), alarHalfWidthMm) * Math.exp(-(((y - (SUBNASALE_Y + 5)) / 5) ** 2));
  return ridgeHeight(y, humpMm) * cross + alae;
}

export function createSyntheticFace(options: SyntheticFaceOptions = {}): SyntheticFace {
  const spacing = options.spacingMm ?? 1;
  const humpMm = options.humpMm ?? 0;
  const deviationMm = options.deviationMm ?? 0;
  const alarHalfWidthMm = options.alarHalfWidthMm ?? null;
  const half = 60;
  const n = Math.round((2 * half) / spacing) + 1;
  const coordinate = (k: number) => -half + k * spacing;
  const zAt = (x: number, y: number) => faceZ(x, y) + noseZ(x, y, humpMm, deviationMm, alarHalfWidthMm);

  const positions: number[] = [];
  const sourceOf: number[] = [];
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const x = coordinate(i);
      const y = coordinate(j);
      positions.push(x * MM, y * MM, zAt(x, y) * MM);
      sourceOf.push(j * n + i);
    }
  }

  // Dikiş: bir sütunun kopyaları; sütunun sağındaki hücreler kopyaları kullanır.
  const seamColumn = options.seamXmm === undefined || options.seamXmm === null ? -1 : Math.round((options.seamXmm + half) / spacing);
  const copyOf = new Map<number, number>();
  if (seamColumn > 0 && seamColumn < n - 1) {
    for (let j = 0; j < n; j++) {
      const original = j * n + seamColumn;
      copyOf.set(original, positions.length / 3);
      positions.push(positions[3 * original], positions[3 * original + 1], positions[3 * original + 2]);
      sourceOf.push(original);
    }
  }

  const index: number[] = [];
  const middle = (n - 1) / 2;
  for (let j = 0; j < n - 1; j++) {
    for (let i = 0; i < n - 1; i++) {
      // Dikişin sağındaki hücre (i = dikiş sütunu) sol kenarında kopyaları kullanır.
      const useCopy = (v: number, column: number) => (column === seamColumn && i === seamColumn ? (copyOf.get(v) ?? v) : v);
      const a = useCopy(j * n + i, i);
      const b = useCopy(j * n + i + 1, i + 1);
      const c = useCopy((j + 1) * n + i + 1, i + 1);
      const d = useCopy((j + 1) * n + i, i);
      // Köşegen sol yarıda a–c, sağ yarıda b–d: üçgenleme orta hatta göre aynadır, normaller de simetrik olur.
      if (i < middle) index.push(a, b, c, a, c, d);
      else index.push(a, b, d, b, c, d);
    }
  }

  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(Float32Array.from(positions), 3));
  geometry.setIndex(index);
  computeSeamlessNormals(geometry);

  const at = (x: number, y: number): [number, number, number] => [x * MM, y * MM, zAt(x, y) * MM];
  return {
    geometry,
    vertexMap: Uint32Array.from(sourceOf),
    // Eğri burunda uç kayar; kök ve subnasale yüzün orta hattında kalır.
    anchors: { nasion: at(0, NASION_Y), pronasale: at(deviationMm, TIP_Y), subnasale: at(0, SUBNASALE_Y) },
    grid: { nx: n, ny: n, spacing: spacing * MM, x0: -half * MM, y0: -half * MM },
  };
}
