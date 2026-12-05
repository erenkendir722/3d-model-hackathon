// Kanat (ala) ölçümü (F6): kanat araçlarının pencereleri burun uzunluğuna değil, ölçülen kanat genişliğine
// göre kurulur. Sahip: Anıl.
// Kanat genişliği burun uzunluğuyla orantılı değildir: FLAME şablonunda burun 39 mm (ölçek 0,87) iken
// alare orta hattan ~17 mm yandadır; uzunlukla ölçeklenen pencere 14,7 mm'de bitip kanadı %20-40 oynatıyordu.
//
// alare = kanadın en yan noktası. Gerçek burunda kanadın dış duvarı yanakla bir oluk (alar-facial groove)
// boyunca birleşir ve neredeyse tam yana bakar (FLAME şablonunda normalin yanal bileşeni 0,88-0,99); hemen
// yanındaki yanak öne bakar (0,2-0,56). Bu yüzden subnasale ile uç hizası arasında, normali yana bakan en dış
// vertex alare'dir. Derinlik eşiği kullanılmaz: yanağın ne kadar geriye kaçtığı yüzden yüze değişir.
//
// Ölçüm yalnız duvar keskinse kullanılır: en dış duvar noktası gevşek (0,6) ve sıkı (0,85) eşikte aynı yerdeyse
// (≤ 1,5 mm). Kanadı yüze yumuşakça karışan yüzeylerde (sentetik yüz, yer tutucu kafa) eşik değiştikçe nokta
// 6-8 mm kayar ya da hiç bulunmaz: alare orada tanımsızdır, kanat pencereleri burun uzunluğuyla ölçeklenir.

import type { NoseCoords, NoseFrame } from './noseFrame';

const MM = 0.001;
/** Ortalama yetişkin kanat yarı genişliği (alare → orta düzlem; al-al ≈ 34 mm). Kanat pencereleri buna göre yazılır. */
export const REFERENCE_ALAR_HALF_WIDTH_M = 17 * MM;
/** Yan duvar eşikleri: normalin yanal bileşeni. Sıkı eşik alare'yi verir, gevşek eşik duvarın keskinliğini sınar. */
const LOOSE_LATERAL_NORMAL = 0.6;
const STRICT_LATERAL_NORMAL = 0.85;
/** İki eşikteki en dış nokta en çok bu kadar ayrışabilir; daha çoksa duvar keskin değildir. */
const MAX_WALL_SPREAD = 1.5 * MM;
/** Arama bölgesi: orta hattan yanal uzaklık ve subnasale'nin gerisi. */
const SEARCH_MIN_X = 6 * MM;
const SEARCH_MAX_X = 24 * MM;
const SEARCH_BEHIND = 15 * MM;
/** En dış duvar noktasına bu kadar yakın duvar vertex'leri alare yüksekliğinin ortalamasına girer (tek vertex gürültüsü). */
const WALL_BAND = 1 * MM;
/** Makul kanat yarı genişliği; dışındaysa ölçüm yanlıştır. */
const MIN_HALF_WIDTH = 12 * MM;
const MAX_HALF_WIDTH = 24 * MM;

export interface Alae {
  /** alare'nin orta düzlemden uzaklığı, bulunan tarafların ortalaması (m). */
  halfWidth: number;
  /** alare'nin subnasale'ye göre yüksekliği (m). */
  dy: number;
  /** alare'nin subnasale'ye göre ilerilik (m). */
  dz: number;
  /** Taraf başına alare vertex'i (en dış keskin duvar noktası); o tarafta duvar keskin değilse null. Ölçümler kullanır. */
  left: number | null;
  right: number | null;
}

interface Side {
  halfWidth: number;
  dy: number;
  dz: number;
  vertex: number;
}

function measureSide(coords: NoseCoords, normals: ArrayLike<number>, top: number, side: 1 | -1): Side | null {
  const { count, x, dy, dz } = coords;
  const inRegion = (i: number) => {
    const lateral = side * x[i];
    return (
      lateral >= SEARCH_MIN_X && lateral <= SEARCH_MAX_X && dy[i] >= 0 && dy[i] <= top && dz[i] >= -SEARCH_BEHIND
    );
  };
  let loose = -Infinity;
  let strict = -Infinity;
  let vertex = -1;
  for (let i = 0; i < count; i++) {
    if (!inRegion(i)) continue;
    const facing = side * normals[3 * i];
    const lateral = side * x[i];
    if (facing >= LOOSE_LATERAL_NORMAL && lateral > loose) loose = lateral;
    if (facing >= STRICT_LATERAL_NORMAL && lateral > strict) {
      strict = lateral;
      vertex = i;
    }
  }
  if (!Number.isFinite(strict) || loose - strict > MAX_WALL_SPREAD) return null;
  let sumDy = 0;
  let sumDz = 0;
  let hits = 0;
  for (let i = 0; i < count; i++) {
    if (!inRegion(i) || side * normals[3 * i] < STRICT_LATERAL_NORMAL || side * x[i] < strict - WALL_BAND) continue;
    sumDy += dy[i];
    sumDz += dz[i];
    hits += 1;
  }
  return { halfWidth: strict, dy: sumDy / hits, dz: sumDz / hits, vertex };
}

/**
 * Kanatları ölçer. `normals`: kaynak vertex normalleri, dışa bakan (sourceNormals). Bulunan taraflar
 * ortalanır: simetrik araçların alanı yalnız |x|'e bağlıdır. Kanat duvarı keskin değilse ya da sonuç makul
 * değilse null; o zaman kanat pencereleri burun uzunluğuyla ölçeklenir.
 */
export function measureAlae(coords: NoseCoords, normals: ArrayLike<number>, frame: NoseFrame): Alae | null {
  if (normals.length < 3 * coords.count) return null;
  const top = frame.anchors.pronasale[1] - frame.anchors.subnasale[1];
  if (!(top > 0)) return null;
  const left = measureSide(coords, normals, top, 1);
  const right = measureSide(coords, normals, top, -1);
  const sides = [left, right].filter((s): s is Side => s !== null);
  if (sides.length === 0) return null;
  const mean = (key: 'halfWidth' | 'dy' | 'dz') => sides.reduce((sum, s) => sum + s[key], 0) / sides.length;
  const halfWidth = mean('halfWidth');
  if (halfWidth < MIN_HALF_WIDTH || halfWidth > MAX_HALF_WIDTH) return null;
  return { halfWidth, dy: mean('dy'), dz: mean('dz'), left: left?.vertex ?? null, right: right?.vertex ?? null };
}
