// Ölçüm noktaları (F15): burun ve çevresindeki anatomik noktalar. Sahip: Anıl.
// Noktalar düzenlenmemiş yüzeyde bir kez bulunur ve kaynak (FLAME) vertex'i olarak izlenir: araç burnu
// oynatınca nokta dokuyla birlikte gider. Öncesi = kaynak konum, sonrası = kaynak + yer değiştirme.
//
// İki yol:
// - FLAME topolojisi (5023 kaynak vertex, uç indeksi motorun ucunda): noktalar shared/flame_regions.json
//   indekslerinden başlar (flameLandmarks.ts). FLAME vertex'leri şekille birlikte anatomik yerinde kalır; profilin
//   uç noktaları (glabella, üst dudak) yine de bir halka komşuluk içinde yerel olarak iyileştirilir.
// - Başka mesh (yer tutucu kafa, sentetik yüz): noktalar burun çerçevesinin koordinatlarıyla (noseFrame) ve
//   kişinin burnuna ölçekli pencerelerle geometriden aranır.
// Kök, uç ve taban her iki yolda da motorun noktalarıdır: araçlar onlara göre tanımlıdır, ölçüm Δ = değer olur.
// Genişlik noktaları ilgili aracın tam etkili bölgesinde aranır (PLAN: ölçüm Δ = kaydırıcı değeri) ve sol–sağ
// ayna çifti olarak seçilir: çift aynı yükseklikte değilse 3B uzaklık genişlik değişimini cos kadar küçültür.
// FLAME'in burundaki ~2,5 mm'lik ağı uç kubbelerini ve sırt çizgilerini ayırt etmez; uç ve sırt genişliği bu yüzden
// araçların tanımladığı yerden ölçülür: uç hizasında orta hattın ~6 mm, rhinion hizasında ~7 mm yanı.

import type { BufferGeometry } from 'three';
import { measureAlae, REFERENCE_ALAR_HALF_WIDTH_M } from '../deform/alae';
import { HUMP_RIDGE_HALF_WIDTH_MM, HUMP_SD_RANGE } from '../deform/fields';
import { buildNoseFrame, noseCoords } from '../deform/noseFrame';
import { nearestSource, sourceConcavity, sourceNeighbors, sourceNormals, type SourceMesh } from '../deform/sourceMesh';
import { FLAME_LANDMARKS, FLAME_VERTEX_COUNT } from './flameLandmarks';

const MM = 0.001;
/** FLAME uç indeksi motorun ucuna bu kadar yakınsa kaynak FLAME topolojisinde sayılır. */
const FLAME_TIP_TOLERANCE_M = 5 * MM;
/** Yerel arama: bir halka komşuluk (FLAME'in burun ve dudaktaki ağ aralığı ~2-2,5 mm). */
const REFINE_RADIUS_M = 3 * MM;
/** Komşu ancak bu kadar daha iyiyse indeksin yerini alır (ağ gürültüsüyle doğrulanmış indeks kaymasın). */
const REFINE_MARGIN_M = 0.5 * MM;
/** Ayna eşinin, yansıtılmış noktaya en çok uzaklığı (seyrek ağ: ~bir ağ aralığı). */
const MIRROR_TOLERANCE_M = 3 * MM;

export const LANDMARK_IDS = [
  'glabella',
  'nasion',
  'rhinion',
  'pronasale',
  'columella',
  'subnasale',
  'labrale_superius',
  'alare_left',
  'alare_right',
  'alar_crease_left',
  'alar_crease_right',
  'tip_left',
  'tip_right',
  'dorsum_left',
  'dorsum_right',
] as const;
export type LandmarkId = (typeof LANDMARK_IDS)[number];

export interface Landmarks {
  /** Kaynak vertex indeksleri. Bulunamayan nokta burada yoktur; ona bağlı ölçüm "ölçülemedi" olur. */
  readonly vertices: Readonly<Partial<Record<LandmarkId, number>>>;
  /** Sırt şeridinin vertex'leri: kemer yüksekliği her seferinde bunların en yükseğiyle ölçülür. */
  readonly ridge: Uint32Array;
}

const SIDES = [
  [1, 'left'],
  [-1, 'right'],
] as const;

/**
 * Noktaları bulur. Burun çerçevesi kurulamazsa (motorun noktaları yok ya da bozuk) null döner.
 * 15 bin vertex'lik bir mesh'te ~10 ms; motor kurulduğunda bir kez çağrılır.
 */
export function findLandmarks(geometry: BufferGeometry, mesh: SourceMesh): Landmarks | null {
  const { anchors, source } = mesh;
  const frame = anchors ? buildNoseFrame(anchors) : null;
  const count = source.length / 3;
  if (!anchors || !frame || count === 0) return null;
  const coords = noseCoords(source, frame);
  const { x, sd, hd, sb, hb, dy, dz } = coords;
  const mm = (value: number) => value * MM * frame.scale;
  const normals = sourceNormals(geometry, mesh);
  const concavity = sourceConcavity(mesh, normals, sourceNeighbors(geometry, mesh));
  const yOf = (i: number) => source[3 * i + 1];
  const zOf = (i: number) => source[3 * i + 2];
  const facesForward = (i: number) => normals[3 * i + 2] > 0.2;
  const midline = (i: number) => Math.abs(x[i]) <= mm(2);
  const distanceSq = (i: number, j: number) =>
    (source[3 * i] - source[3 * j]) ** 2 + (yOf(i) - yOf(j)) ** 2 + (zOf(i) - zOf(j)) ** 2;

  /** Koşulu sağlayan vertex'lerden puanı en yüksek olan; yoksa undefined. */
  const best = (accept: (i: number) => boolean, score: (i: number) => number): number | undefined => {
    let found: number | undefined;
    let top = -Infinity;
    for (let i = 0; i < count; i++) {
      if (!accept(i)) continue;
      const value = score(i);
      if (value > top) {
        top = value;
        found = i;
      }
    }
    return found;
  };

  /** Yerel arama: indeksin bir halka komşuluğunda puanı belirgin biçimde (≥ 0,5 mm) daha iyi olan vertex. */
  const refine = (seed: number, accept: (i: number) => boolean, score: (i: number) => number): number => {
    const radiusSq = REFINE_RADIUS_M ** 2;
    const local = best((i) => accept(i) && distanceSq(i, seed) <= radiusSq, score);
    return local !== undefined && score(local) >= score(seed) + REFINE_MARGIN_M ? local : seed;
  };

  /** Noktanın orta düzleme göre aynasına en yakın, koşulu sağlayan vertex (seyrek ağda bir ağ aralığı içinde). */
  const mirrorOf = (i: number, accept: (j: number) => boolean): number | undefined => {
    const toMirror = (j: number) => -((x[j] + x[i]) ** 2 + (yOf(j) - yOf(i)) ** 2 + (zOf(j) - zOf(i)) ** 2);
    const found = best(accept, toMirror);
    return found !== undefined && -toMirror(found) <= MIRROR_TOLERANCE_M ** 2 ? found : undefined;
  };

  const nasion = nearestSource(source, anchors.nasion);
  const pronasale = nearestSource(source, anchors.pronasale);
  const subnasale = nearestSource(source, anchors.subnasale);
  const nasionY = yOf(nasion);
  const tipY = yOf(pronasale);
  const vertices: Partial<Record<LandmarkId, number>> = { nasion, pronasale, subnasale };
  const put = (id: LandmarkId, index: number | undefined) => {
    if (index !== undefined) vertices[id] = index;
  };

  const flame =
    count === FLAME_VERTEX_COUNT &&
    distanceSq(FLAME_LANDMARKS.pronasale, pronasale) <= FLAME_TIP_TOLERANCE_M ** 2;

  if (flame) {
    const F = FLAME_LANDMARKS;
    put('glabella', refine(F.glabella, midline, zOf));
    put('rhinion', F.rhinion);
    put('columella', F.columella_point);
    put('labrale_superius', refine(F.labrale_superius, midline, zOf));
    // Kanat noktaları indekste kalır: FLAME'de iki taraf birbirinin aynasıdır (flameRegions.test.ts) ve kanat
    // araçlarının tam etkili bölgesindedir (alare %100/%99, kanat kıvrımı %100; ölçülen kanada göre, alae.ts).
    put('alare_left', F.alare_left);
    put('alare_right', F.alare_right);
    put('alar_crease_left', F.alar_crease_left);
    put('alar_crease_right', F.alar_crease_right);
  } else {
    findGeometricPoints();
  }

  /** FLAME olmayan mesh'te orta hat ve kanat noktaları. */
  function findGeometricPoints() {
    // Glabella: kaşlar arasının en öndeki noktası, nasion'un 5–30 mm üstünde.
    put(
      'glabella',
      best((i) => midline(i) && facesForward(i) && yOf(i) - nasionY >= mm(5) && yOf(i) - nasionY <= mm(30), zOf),
    );
    // Rhinion: kemik–kıkırdak birleşimi; sırt boyunca kökten uca ~%45, sırtın en üstteki noktası.
    put('rhinion', best((i) => midline(i) && Math.abs(sd[i] - 0.45) <= 0.06, (i) => hd[i]));
    put('columella', columellaPoint());
    // Labrale superius: üst dudağın en öndeki noktası, subnasale'nin 3–20 mm altında.
    put(
      'labrale_superius',
      best((i) => midline(i) && facesForward(i) && dy[i] <= -mm(3) && dy[i] >= -mm(20), zOf),
    );

    // Kanat noktaları kanat araçlarının pencerelerinde: kanat ölçülebildiyse ona göre (alae.ts), yoksa burun uzunluğuna.
    const alae = measureAlae(coords, normals, frame!);
    const alarScale = alae ? alae.halfWidth / REFERENCE_ALAR_HALF_WIDTH_M : frame!.scale;
    const am = (value: number) => value * MM * alarScale;
    for (const [side, name] of SIDES) {
      const lateral = (i: number) => side * x[i];
      // Kanat kıvrımı (alar crease): kanadın yüze birleştiği oluğun en çukur noktası. Pencere, kanat tabanı
      // aracının tam etkili bölgesi (subnasale hizası, orta hattan 11–17 mm; ölçülen kanada göre).
      put(
        `alar_crease_${name}`,
        best(
          (i) =>
            facesForward(i) &&
            lateral(i) >= am(11.3) &&
            lateral(i) <= am(17) &&
            dy[i] >= -mm(1.8) &&
            dy[i] <= mm(5.8) &&
            dz[i] >= -mm(9.8) &&
            dz[i] <= mm(7.8),
          (i) => concavity[i],
        ),
      );
      // Alare: kanadın en yandaki noktası. Kanat duvarı keskinse ölçülen en dış duvar noktası (kanat açıklığı
      // aracının pencere sınırı); değilse normali en çok yana bakan nokta, iki kanat aracının da tam etkili bölgesinde.
      const measured = alae ? (side > 0 ? alae.left : alae.right) : null;
      put(
        `alare_${name}`,
        measured ??
          best(
            (i) =>
              normals[3 * i + 2] > -0.3 &&
              lateral(i) >= mm(11.3) &&
              lateral(i) <= mm(17) &&
              dy[i] >= mm(2.2) &&
              dy[i] <= mm(5.8) &&
              dz[i] >= -mm(3.8) &&
              dz[i] <= mm(7.8),
            (i) => side * normals[3 * i],
          ),
      );
    }
  }

  /**
   * Kolumella noktası: subnasale'den kolumellaya çizilen teğetin değdiği nokta (uç–subnasale arasının orta yarısı).
   * Burun–dudak açısının kolu bu teğettir; pencere uç kalkıklığı aracının katı dönen bölgesindedir, açı tam değer
   * kadar değişir. Teğet, orta hattın alt profilinde (her taban diliminin en dıştaki vertex'i) aranır; seyrek ağda
   * profilin içindeki vertex'ler seçilmesin. Profil subnasale'den itibaren içbükeyse teğet tanımsızdır (değme noktası
   * pencere sınırına yapışır, ağ aralığıyla kayar); o zaman profilin ortası (taban ekseninin yarısı) alınır.
   */
  function columellaPoint(): number | undefined {
    const BINS = 20;
    const contour = new Map<number, number>();
    for (let i = 0; i < count; i++) {
      if (!midline(i) || sb[i] < 0.25 || sb[i] > 0.75 || yOf(i) >= tipY) continue;
      const bin = Math.min(BINS - 1, Math.floor(sb[i] * BINS));
      const current = contour.get(bin);
      if (current === undefined || hb[i] > hb[current]) contour.set(bin, i);
    }
    const profile = [...contour.values()].sort((a, b) => sb[a] - sb[b]);
    if (profile.length === 0) return undefined;
    const slope = (i: number) => Math.atan2(hb[i], (1 - sb[i]) * frame!.baseLength);
    let tangent = profile[0];
    for (const i of profile) if (slope(i) > slope(tangent)) tangent = i;
    const atEdge = profile.length >= 3 && (tangent === profile[0] || tangent === profile[profile.length - 1]);
    if (!atEdge) return tangent;
    let middle = profile[0];
    for (const i of profile) if (Math.abs(sb[i] - 0.5) < Math.abs(sb[middle] - 0.5)) middle = i;
    return middle;
  }

  // Uç ve sırt genişliği noktaları: ayna çifti. Bir taraftaki en iyi nokta bulunur, karşısı onun aynasıdır (yoksa
  // karşı pencerede ayrıca aranır). Ayna eşi pencereye bakılmadan, yalnız yansımaya yakınlıkla (≤ 3 mm) kabul
  // edilir: asimetrik ağda (FLAME şablonu) eş pencere sınırının birkaç onda bir mm dışına düşebilir.
  // Çift iki yönden de kurulur (soldan ve sağdan başlayarak), iki pencere puanının toplamı yüksek olan alınır: burun
  // sola ya da sağa eğik olsa da ölçüm aynı olur (tek yönden kurulunca aynı burnun aynası 4 mm farklı ölçülüyordu).
  // Çok eğik burunda (≳ 3 mm) uç çifti bulunamayabilir: pencereler, genişlik araçları gibi yüzün orta hattına göredir.
  const pairOf = (
    leftId: LandmarkId,
    rightId: LandmarkId,
    accept: (i: number, side: 1 | -1) => boolean,
    score: (i: number, side: 1 | -1) => number,
  ) => {
    /** `side` tarafından başlayarak kurulan çift, [sol, sağ]. */
    const from = (side: 1 | -1): [number | undefined, number | undefined] => {
      const other = side > 0 ? -1 : 1;
      const first = best((i) => accept(i, side), (i) => score(i, side));
      const second =
        (first !== undefined ? mirrorOf(first, (i) => other * x[i] > 0 && facesForward(i)) : undefined) ??
        best((i) => accept(i, other), (i) => score(i, other));
      return side > 0 ? [first, second] : [second, first];
    };
    const quality = ([left, right]: [number | undefined, number | undefined]) =>
      left === undefined || right === undefined ? -Infinity : score(left, 1) + score(right, -1);
    const fromLeft = from(1);
    const fromRight = from(-1);
    const [left, right] = quality(fromRight) > quality(fromLeft) ? fromRight : fromLeft;
    put(leftId, left);
    put(rightId, right);
  };
  // Uç genişliği noktası: uç hizasında, orta hattın ~6 mm yanındaki ön yüzey (uç genişliği aracının tam bölgesi:
  // 4,8-7,6 mm'de araç ≥ %99,8). Pencere seyrek ağda (2,5 mm) da en az bir sütun içerecek genişlikte.
  pairOf(
    'tip_left',
    'tip_right',
    (i, side) => facesForward(i) && side * x[i] >= mm(4.8) && side * x[i] <= mm(7.6) && sd[i] >= 0.86 && sb[i] <= 0.38,
    (i, side) => -Math.abs(yOf(i) - tipY) - 0.5 * Math.abs(side * x[i] - mm(6)),
  );
  // Sırt genişliği noktası: rhinion hizasında, orta hattın ~7 mm yanındaki yan duvar (sırt genişliği aracının tam bölgesi).
  pairOf(
    'dorsum_left',
    'dorsum_right',
    (i, side) =>
      facesForward(i) && side * x[i] >= mm(6.3) && side * x[i] <= mm(9.5) && sd[i] >= 0.35 && sd[i] <= 0.55 && hd[i] >= -mm(9.5),
    (i, side) => -Math.abs(sd[i] - 0.45) * frame.length - 0.5 * Math.abs(side * x[i] - mm(7)),
  );

  // Sırt şeridi: kemer bölgesindeki orta hat (eğri burunda sırt yana kayabilir, şerit bu yüzden ±4 mm). Şerit kemer
  // aracının ölçekleyicisini aldığı yerle aynıdır (HUMP_SD_RANGE, HUMP_RIDGE_HALF_WIDTH_MM): Δ = değer olur.
  const ridge: number[] = [];
  for (let i = 0; i < count; i++) {
    if (Math.abs(x[i]) <= mm(HUMP_RIDGE_HALF_WIDTH_MM) && sd[i] >= HUMP_SD_RANGE[0] && sd[i] <= HUMP_SD_RANGE[1] && hd[i] >= -mm(3)) ridge.push(i);
  }
  return { vertices, ridge: Uint32Array.from(ridge) };
}
