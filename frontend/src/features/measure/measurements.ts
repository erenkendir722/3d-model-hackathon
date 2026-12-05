// Ölçümler (F15): burun analizinin açı ve uzunlukları, öncesi ve sonrası. Sahip: Anıl.
// Değerler arayüz birimleriyle verilir: mm ve derece, Goode oranı birimsiz. Profil açıları orta düzlemde (y–z)
// ölçülür, uzunluklar üç boyutta. Her ölçüm bir görünüme aittir ve çizgisi o görünümde çizilir (MeasureOverlay).
// Ölçüm adları arayüzde tr.measure.names'ten gelir; kimlikler MEASUREMENT_IDS'tedir.

import { tr } from '../../i18n/tr';
import type { Vec3 } from '../../three/cameraPresets';
import type { LandmarkId, Landmarks } from './landmarks';

const M_TO_MM = 1000;
const MM = 0.001;
const DEG = Math.PI / 180;
/** Açı etiketinin tepe noktasından uzaklığı (açıortay üzerinde), m. */
const ANGLE_LABEL_M = 11 * MM;
/** Profildeki uzunluk etiketlerinin yüzeyden uzaklığı, m: etiket çizgiyi örtmesin. */
const LABEL_CLEARANCE_M = 7 * MM;

export const MEASUREMENT_IDS = [
  'nasofrontal_angle',
  'nasolabial_angle',
  'tip_projection',
  'goode_ratio',
  'nose_length',
  'hump_height',
  'midline_deviation',
  'alar_width',
  'dorsum_width',
  'tip_width',
  'alar_base_width',
  'columella_length',
] as const;
export type MeasurementId = (typeof MEASUREMENT_IDS)[number];
export type MeasurementUnit = 'mm' | 'deg' | 'ratio';
/** Ölçümün çizildiği görünüm: profil (±90°), ön ya da alt. */
export type MeasurementView = 'profile' | 'front' | 'bottom';

export interface MeasurementDef {
  readonly unit: MeasurementUnit;
  readonly view: MeasurementView;
}

export const MEASUREMENTS: Readonly<Record<MeasurementId, MeasurementDef>> = {
  nasofrontal_angle: { unit: 'deg', view: 'profile' },
  nasolabial_angle: { unit: 'deg', view: 'profile' },
  tip_projection: { unit: 'mm', view: 'profile' },
  goode_ratio: { unit: 'ratio', view: 'profile' },
  nose_length: { unit: 'mm', view: 'profile' },
  hump_height: { unit: 'mm', view: 'profile' },
  midline_deviation: { unit: 'mm', view: 'front' },
  alar_width: { unit: 'mm', view: 'front' },
  dorsum_width: { unit: 'mm', view: 'front' },
  tip_width: { unit: 'mm', view: 'front' },
  alar_base_width: { unit: 'mm', view: 'bottom' },
  columella_length: { unit: 'mm', view: 'bottom' },
};

/**
 * Düzenlenmemiş modelde akla yatkın aralık (arayüz birimi). Dışındaki değer anatomik olarak olanaksızdır: noktalar
 * yanlış bulunmuştur (ör. yer tutucu kafada alın–burun 173,7°, burun–dudak 177,9°). O ölçüm "bu modelde
 * ölçülemedi" olur; yanlış bir sayı gösterilmez. Sınırlar bilerek geniş: gerçek yüzlerin uç değerlerini, sentetik
 * yüzü ve FLAME şablonunu (alın–burun 157–168°, burun–dudak 121°) kapsar; yalnız olanaksızı ayıklar. Yalnız öncesine
 * uygulanır: araçlar bir değeri sınırın dışına taşıyabilir, o gerçek bir değişimdir.
 */
export const PLAUSIBLE_RANGES: Readonly<Record<MeasurementId, readonly [number, number]>> = {
  nasofrontal_angle: [100, 170],
  nasolabial_angle: [60, 150],
  tip_projection: [8, 45],
  goode_ratio: [0.3, 0.9],
  nose_length: [25, 75],
  hump_height: [-6, 10],
  midline_deviation: [0, 15],
  alar_width: [20, 60],
  dorsum_width: [5, 35],
  tip_width: [4, 30],
  alar_base_width: [15, 55],
  columella_length: [3, 30],
};

/** Etiketin, bağlandığı noktaya göre ekrandaki yeri; 'right': sol kenarı noktanın hemen sağında. */
export type LabelSide = 'above' | 'below' | 'center' | 'right';

export interface MeasurementFigure {
  /** Çizilecek doğru parçaları (m). */
  readonly segments: readonly (readonly [Vec3, Vec3])[];
  /** Etiketin bağlandığı nokta (m). */
  readonly anchor: Vec3;
  readonly side: LabelSide;
}

export interface Measurement {
  /** Arayüz biriminde değer: mm, derece ya da oran. */
  readonly value: number;
  /** Çizim. Goode oranının çizgisi yoktur (uç çıkıklığı ve burun uzunluğu çizgilerinden okunur). */
  readonly figure: MeasurementFigure | null;
}

export type MeasurementSet = Readonly<Partial<Record<MeasurementId, Measurement>>>;

/** Kaynak vertex → konum (m). */
export type PointAt = (vertex: number) => Vec3;

/** Kaynak konumları okuyucusu; yer değiştirme verilirse düzenlenmiş konumlar (sonrası). */
export function pointsOf(source: Float64Array, displacement?: Float64Array | null): PointAt {
  if (!displacement) return (s) => [source[3 * s], source[3 * s + 1], source[3 * s + 2]];
  return (s) => [
    source[3 * s] + displacement[3 * s],
    source[3 * s + 1] + displacement[3 * s + 1],
    source[3 * s + 2] + displacement[3 * s + 2],
  ];
}

function distance(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function midpoint(a: Vec3, b: Vec3): Vec3 {
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
}

/** Orta düzlemdeki (y–z) a–tepe–b açısı, derece. Kollardan biri sıfır uzunluktaysa null. */
function sagittalAngle(a: Vec3, vertex: Vec3, b: Vec3): number | null {
  const ay = a[1] - vertex[1];
  const az = a[2] - vertex[2];
  const by = b[1] - vertex[1];
  const bz = b[2] - vertex[2];
  if (Math.hypot(ay, az) < 1e-6 || Math.hypot(by, bz) < 1e-6) return null;
  return Math.abs(Math.atan2(ay * bz - az * by, ay * by + az * bz)) / DEG;
}

/** Açının açıortayı üzerinde, tepeden `length` uzaktaki nokta (etiket yeri). Açı 180° ise öne. */
function bisectorPoint(a: Vec3, vertex: Vec3, b: Vec3, length: number): Vec3 {
  const la = Math.hypot(a[1] - vertex[1], a[2] - vertex[2]);
  const lb = Math.hypot(b[1] - vertex[1], b[2] - vertex[2]);
  let dy = (a[1] - vertex[1]) / la + (b[1] - vertex[1]) / lb;
  let dz = (a[2] - vertex[2]) / la + (b[2] - vertex[2]) / lb;
  const n = Math.hypot(dy, dz);
  if (n < 1e-9) {
    dy = 0;
    dz = 1;
  } else {
    dy /= n;
    dz /= n;
  }
  return [vertex[0], vertex[1] + dy * length, vertex[2] + dz * length];
}

/**
 * Kök–uç çizgisine dik, orta düzlemde dışa (subnasale'den uzağa) bakan birim vektör. Kemer yüksekliği bu
 * yönde ölçülür; sırt kemeri aracı da sırtı bu yönde oynatır (noseFrame.dorsalNormal).
 */
function dorsalNormal(n: Vec3, p: Vec3, s: Vec3): Vec3 | null {
  const ay = p[1] - n[1];
  const az = p[2] - n[2];
  const length = Math.hypot(ay, az);
  if (length < 1e-6) return null;
  const towardS = (s[1] - n[1]) * az - (s[2] - n[2]) * ay;
  const sign = towardS > 0 ? -1 : 1;
  return [0, (sign * az) / length, (-sign * ay) / length];
}

/**
 * Ölçümleri hesaplar. `at` noktaların konumunu verir: öncesi için kaynak, sonrası için kaynak + yer değiştirme
 * (pointsOf). Noktası bulunamayan ölçüm sonuçta yoktur. ~0,05 ms.
 */
export function measure(landmarks: Landmarks, at: PointAt): MeasurementSet {
  const point = (id: LandmarkId): Vec3 | null => {
    const vertex = landmarks.vertices[id];
    return vertex === undefined ? null : at(vertex);
  };
  const n = point('nasion');
  const p = point('pronasale');
  const s = point('subnasale');
  const g = point('glabella');
  const c = point('columella');
  const ls = point('labrale_superius');
  const out: Partial<Record<MeasurementId, Measurement>> = {};

  // Alın–burun açısı: glabella–nasion–pronasale.
  if (g && n && p) {
    const angle = sagittalAngle(g, n, p);
    if (angle !== null) {
      out.nasofrontal_angle = {
        value: angle,
        figure: { segments: [[g, n]], anchor: bisectorPoint(g, n, p, ANGLE_LABEL_M), side: 'center' },
      };
    }
  }

  // Burun–dudak açısı: kolumella teğeti (subnasale → kolumella noktası) ile üst dudak (subnasale → labrale superius).
  if (c && s && ls) {
    const angle = sagittalAngle(c, s, ls);
    if (angle !== null) {
      const arm = distance(c, s);
      const reach = Math.max(arm, 12 * MM) / arm; // kısa kolumellada teğet çizgisi uzatılır
      const tangentEnd: Vec3 = [s[0] + (c[0] - s[0]) * reach, s[1] + (c[1] - s[1]) * reach, s[2] + (c[2] - s[2]) * reach];
      out.nasolabial_angle = {
        value: angle,
        figure: {
          segments: [
            [s, tangentEnd],
            [s, ls],
          ],
          anchor: bisectorPoint(c, s, ls, ANGLE_LABEL_M),
          side: 'center',
        },
      };
    }
  }

  // Burun uzunluğu: nasion → pronasale. Etiket sırtın üst üçte birinin önünde (kemer etiketi ortada, arkada).
  const normal = n && p && s ? dorsalNormal(n, p, s) : null;
  if (n && p) {
    const along: Vec3 = [n[0] + 0.3 * (p[0] - n[0]), n[1] + 0.3 * (p[1] - n[1]), n[2] + 0.3 * (p[2] - n[2])];
    out.nose_length = {
      value: distance(n, p) * M_TO_MM,
      figure: {
        segments: [[n, p]],
        anchor: normal
          ? [along[0], along[1] + normal[1] * LABEL_CLEARANCE_M, along[2] + normal[2] * LABEL_CLEARANCE_M]
          : along,
        side: normal ? 'center' : 'above',
      },
    };
  }

  // Uç çıkıklığı (Goode): kanat kıvrımından uca, öne doğru (+Z) uzaklık. Goode oranı = çıkıklık / burun uzunluğu.
  const creases = [point('alar_crease_left'), point('alar_crease_right')].filter((v): v is Vec3 => v !== null);
  if (p && creases.length > 0) {
    const creaseY = creases.reduce((sum, v) => sum + v[1], 0) / creases.length;
    const creaseZ = creases.reduce((sum, v) => sum + v[2], 0) / creases.length;
    const corner: Vec3 = [p[0], p[1], creaseZ];
    const projection = (p[2] - creaseZ) * M_TO_MM;
    out.tip_projection = {
      value: projection,
      figure: {
        segments: [
          [[p[0], creaseY, creaseZ], corner],
          [corner, p],
        ],
        anchor: [p[0], p[1], p[2] + LABEL_CLEARANCE_M], // ucun önünde
        side: 'center',
      },
    };
    const length = out.nose_length?.value;
    if (length !== undefined && length > 0) out.goode_ratio = { value: projection / length, figure: null };
  }

  // Sırt kemeri yüksekliği: sırt şeridinin kök–uç çizgisinin en çok üstüne çıkan noktası (düz sırtta ≈ 0).
  if (n && normal && landmarks.ridge.length > 0) {
    let apex: Vec3 | null = null;
    let height = -Infinity;
    for (const vertex of landmarks.ridge) {
      const q = at(vertex);
      const h = (q[1] - n[1]) * normal[1] + (q[2] - n[2]) * normal[2];
      if (h > height) {
        height = h;
        apex = q;
      }
    }
    if (apex) {
      const foot: Vec3 = [apex[0], apex[1] - height * normal[1], apex[2] - height * normal[2]];
      // Etiket sırtın arkasında, burnun yan yüzünde: önde burun uzunluğu etiketi var.
      const inside = height * M_TO_MM > 0 ? LABEL_CLEARANCE_M + height : LABEL_CLEARANCE_M;
      out.hump_height = {
        value: height * M_TO_MM,
        figure: {
          segments: [[foot, apex]],
          anchor: [apex[0], apex[1] - normal[1] * inside, apex[2] - normal[2] * inside],
          side: 'center',
        },
      };
    }
  }

  // Orta hattan sapma: ucun, yüz orta düzleminden (nasion ile subnasale'nin ortası) yanal uzaklığı.
  if (n && s && p) {
    const midX = (n[0] + s[0]) / 2;
    const top: Vec3 = [midX, n[1] + 8 * MM, p[2]];
    out.midline_deviation = {
      value: Math.abs(p[0] - midX) * M_TO_MM,
      figure: {
        segments: [
          [top, [midX, s[1] - 8 * MM, p[2]]],
          [[midX, p[1], p[2]], p],
        ],
        anchor: top,
        side: 'above',
      },
    };
  }

  // Sol–sağ nokta çiftleri arasındaki uzaklıklar. Etiket çizginin +X ucunun sağında: ön ve alt görünümde
  // +X (kişinin solu) ekranın sağıdır; etiket orta hattı ve öteki çizgileri örtmez.
  const pair = (id: MeasurementId, left: LandmarkId, right: LandmarkId) => {
    const a = point(left);
    const b = point(right);
    if (!a || !b) return;
    out[id] = {
      value: distance(a, b) * M_TO_MM,
      figure: { segments: [[a, b]], anchor: a[0] >= b[0] ? a : b, side: 'right' },
    };
  };
  pair('alar_width', 'alare_left', 'alare_right');
  pair('dorsum_width', 'dorsum_left', 'dorsum_right');
  pair('tip_width', 'tip_left', 'tip_right');
  pair('alar_base_width', 'alar_crease_left', 'alar_crease_right');

  // Kolumella uzunluğu: subnasale → kolumella noktası. Etiket çizginin sağında (alt görünüm).
  if (c && s) {
    const middle = midpoint(s, c);
    out.columella_length = {
      value: distance(c, s) * M_TO_MM,
      figure: { segments: [[s, c]], anchor: [middle[0] + 3 * MM, middle[1], middle[2]], side: 'right' },
    };
  }

  return out;
}

export interface MeasurementRow {
  readonly id: MeasurementId;
  readonly unit: MeasurementUnit;
  readonly view: MeasurementView;
  /** Ölçülemediyse null. */
  readonly before: number | null;
  readonly after: number | null;
  /** Sonrası − öncesi; ikisinden biri yoksa null. */
  readonly delta: number | null;
}

/**
 * Öncesinin akla yatkın ölçümleri (PLAUSIBLE_RANGES); ötekiler çıkarılır ve "ölçülemedi" görünür. Goode oranı,
 * dayandığı uç çıkıklığı ile burun uzunluğu da akla yatkınsa kalır.
 */
export function plausibleMeasurements(set: MeasurementSet): MeasurementSet {
  const out: Partial<Record<MeasurementId, Measurement>> = {};
  for (const id of MEASUREMENT_IDS) {
    const item = set[id];
    if (!item || !Number.isFinite(item.value)) continue;
    const [low, high] = PLAUSIBLE_RANGES[id];
    if (item.value >= low && item.value <= high) out[id] = item;
  }
  if (out.goode_ratio && (!out.tip_projection || !out.nose_length)) delete out.goode_ratio;
  return out;
}

/** Sonrasını, öncesinde ölçülebilen ölçümlerle sınırlar: öncesi ölçülemeyenin sonrası da gösterilmez ve çizilmez. */
export function restrictMeasurements(set: MeasurementSet, to: MeasurementSet): MeasurementSet {
  const out: Partial<Record<MeasurementId, Measurement>> = {};
  for (const id of MEASUREMENT_IDS) {
    const item = set[id];
    if (item && to[id]) out[id] = item;
  }
  return out;
}

/** "Öncesi → Sonrası (Δ)" satırları, MEASUREMENT_IDS sırasıyla. */
export function compareMeasurements(before: MeasurementSet, after: MeasurementSet): MeasurementRow[] {
  return MEASUREMENT_IDS.map((id) => {
    const from = before[id]?.value ?? null;
    const to = after[id]?.value ?? null;
    return { id, ...MEASUREMENTS[id], before: from, after: to, delta: from !== null && to !== null ? to - from : null };
  });
}

const DIGITS: Record<MeasurementUnit, number> = { mm: 1, deg: 1, ratio: 2 };
const FORMATS = new Map<string, Intl.NumberFormat>();

function numberFormat(unit: MeasurementUnit, signed: boolean): Intl.NumberFormat {
  const key = `${unit}:${signed}`;
  let format = FORMATS.get(key);
  if (!format) {
    format = new Intl.NumberFormat('tr-TR', {
      minimumFractionDigits: DIGITS[unit],
      maximumFractionDigits: DIGITS[unit],
      signDisplay: signed ? 'exceptZero' : 'auto',
    });
    FORMATS.set(key, format);
  }
  return format;
}

/** Ölçüm değerini birimiyle yazar: "31,4 mm", "104,5°", "0,58". `signed`: fark için işaretli ("+2,0 mm"). */
export function formatMeasurement(value: number, unit: MeasurementUnit, signed = false): string {
  // Yuvarlanınca sıfır olan küçük eksi değer "-0,0" yazılmasın.
  const shown = Math.abs(value) < 0.5 * 10 ** -DIGITS[unit] ? 0 : value;
  const text = numberFormat(unit, signed).format(shown);
  if (unit === 'mm') return `${text} ${tr.common.units.mm}`;
  if (unit === 'deg') return `${text}${tr.common.units.deg}`;
  return text;
}
