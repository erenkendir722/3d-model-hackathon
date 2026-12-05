// Ölçüm noktaları (F15): burun ve çevresindeki anatomik noktalar. Sahip: Anıl.
// Noktalar düzenlenmemiş yüzeyde bir kez bulunur ve kaynak (FLAME) vertex'i olarak izlenir: araç burnu
// oynatınca nokta dokuyla birlikte gider. Öncesi = kaynak konum, sonrası = kaynak + yer değiştirme.
// Arama burun çerçevesinin koordinatlarıyla (noseFrame) ve kişinin burun uzunluğuna ölçekli pencerelerle yapılır:
// FLAME'de, sentetik yüzde ve yer tutucu GLB'de aynı kod çalışır. Bölge listesi gerekmez.
// Genişlik noktaları (kanat, kanat tabanı, uç, sırt) ilgili aracın tam etkili bölgesinde aranır; böylece araç
// değeri ölçüme birebir yansır (PLAN: ölçüm Δ = kaydırıcı değeri). FLAME'in burundaki ~2,5 mm'lik ağı uç
// kubbelerini ve sırt çizgilerini ayırt etmez. Bu yüzden uç ve sırt genişliği, araçların tanımladığı yerden
// ölçülür: uç hizasında orta hattın 6 mm, rhinion hizasında 7 mm yanı (burun uzunluğuyla ölçekli).

import type { BufferGeometry } from 'three';
import { buildNoseFrame, noseCoords } from '../deform/noseFrame';
import { nearestSource, sourceConcavity, sourceNeighbors, sourceNormals, type SourceMesh } from '../deform/sourceMesh';

const MM = 0.001;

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
  const { x, sd, hd, sb, hb, dy, dz } = noseCoords(source, frame);
  const mm = (value: number) => value * MM * frame.scale;
  const normals = sourceNormals(geometry, mesh);
  const concavity = sourceConcavity(mesh, normals, sourceNeighbors(geometry, mesh));
  const yOf = (i: number) => source[3 * i + 1];
  const zOf = (i: number) => source[3 * i + 2];
  const facesForward = (i: number) => normals[3 * i + 2] > 0.2;
  const midline = (i: number) => Math.abs(x[i]) <= mm(2);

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

  const nasion = nearestSource(source, anchors.nasion);
  const pronasale = nearestSource(source, anchors.pronasale);
  const subnasale = nearestSource(source, anchors.subnasale);
  const nasionY = yOf(nasion);
  const tipY = yOf(pronasale);
  const vertices: Partial<Record<LandmarkId, number>> = { nasion, pronasale, subnasale };
  const put = (id: LandmarkId, index: number | undefined) => {
    if (index !== undefined) vertices[id] = index;
  };

  // Glabella: kaşlar arasının en öndeki noktası, nasion'un 5–30 mm üstünde.
  put(
    'glabella',
    best((i) => midline(i) && facesForward(i) && yOf(i) - nasionY >= mm(5) && yOf(i) - nasionY <= mm(30), zOf),
  );
  // Rhinion: kemik–kıkırdak birleşimi; sırt boyunca kökten uca ~%45, sırtın en üstteki noktası.
  put('rhinion', best((i) => midline(i) && Math.abs(sd[i] - 0.45) <= 0.06, (i) => hd[i]));
  // Kolumella noktası: subnasale'den kolumellaya çizilen teğetin değdiği nokta (uç–subnasale arasının orta yarısı).
  // Burun–dudak açısının kolu bu teğettir. Pencere uç kalkıklığı aracının katı dönen bölgesindedir: açı tam değer kadar değişir.
  put(
    'columella',
    best(
      (i) => midline(i) && sb[i] >= 0.25 && sb[i] <= 0.75 && yOf(i) < tipY,
      (i) => Math.atan2(hb[i], (1 - sb[i]) * frame.baseLength),
    ),
  );
  // Labrale superius: üst dudağın en öndeki noktası, subnasale'nin 3–20 mm altında.
  put(
    'labrale_superius',
    best((i) => midline(i) && facesForward(i) && dy[i] <= -mm(3) && dy[i] >= -mm(20), zOf),
  );

  for (const [side, name] of SIDES) {
    const lateral = (i: number) => side * x[i];
    // Kanat kıvrımı (alar crease): kanadın yüze birleştiği oluğun en çukur noktası. Pencere, kanat tabanı
    // aracının tam etkili bölgesi (subnasale hizası, orta hattan 11–17 mm).
    put(
      `alar_crease_${name}`,
      best(
        (i) =>
          facesForward(i) &&
          lateral(i) >= mm(11.3) &&
          lateral(i) <= mm(17) &&
          dy[i] >= -mm(1.8) &&
          dy[i] <= mm(5.8) &&
          dz[i] >= -mm(9.8) &&
          dz[i] <= mm(7.8),
        (i) => concavity[i],
      ),
    );
    // Alare: kanadın en yandaki noktası, yani normali en çok yana bakan nokta (dışbükey kanatta destek noktası).
    // Pencere, kanat tabanı ve kanat açıklığı araçlarının ikisinin de tam etkili olduğu bölge.
    put(
      `alare_${name}`,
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
    // Uç genişliği noktası: uç hizasında, orta hattın 6 mm yanındaki ön yüzey (uç genişliği aracının tam bölgesi).
    put(
      `tip_${name}`,
      best(
        (i) => facesForward(i) && lateral(i) >= mm(5.2) && lateral(i) <= mm(7) && sd[i] >= 0.86 && sb[i] <= 0.38,
        (i) => -Math.abs(yOf(i) - tipY) - 0.5 * Math.abs(lateral(i) - mm(6)),
      ),
    );
    // Sırt genişliği noktası: rhinion hizasında, orta hattın 7 mm yanındaki yan duvar (sırt genişliği aracının tam bölgesi).
    put(
      `dorsum_${name}`,
      best(
        (i) =>
          facesForward(i) &&
          lateral(i) >= mm(6.3) &&
          lateral(i) <= mm(9.5) &&
          sd[i] >= 0.35 &&
          sd[i] <= 0.55 &&
          hd[i] >= -mm(9.5),
        (i) => -Math.abs(sd[i] - 0.45) * frame.length - 0.5 * Math.abs(lateral(i) - mm(7)),
      ),
    );
  }

  // Sırt şeridi: kökle uç arasındaki orta hat (eğri burunda sırt yana kayabilir, şerit bu yüzden ±4 mm).
  const ridge: number[] = [];
  for (let i = 0; i < count; i++) {
    if (Math.abs(x[i]) <= mm(4) && sd[i] >= 0.1 && sd[i] <= 0.9 && hd[i] >= -mm(3)) ridge.push(i);
  }
  return { vertices, ridge: Uint32Array.from(ridge) };
}
