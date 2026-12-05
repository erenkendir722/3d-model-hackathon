import { describe, expect, it } from 'vitest';
import { BufferAttribute, BufferGeometry } from 'three';
import { createSyntheticFace, type SyntheticFaceOptions } from '../../dev/syntheticFace';
import { createDeformer, type ToolValueInput } from '../deform/deformer';
import { HUMP_SD_RANGE } from '../deform/fields';
import { buildNoseFrame, noseCoords } from '../deform/noseFrame';
import { FLAME_LANDMARKS, FLAME_VERTEX_COUNT, type FlameLandmarkId } from './flameLandmarks';
import { findLandmarks, LANDMARK_IDS, type LandmarkId } from './landmarks';
import { compareMeasurements, measure, pointsOf, type MeasurementId } from './measurements';

const MM = 0.001;

/**
 * FLAME topolojisinde bir kafa: 2 mm'lik sentetik yüz, uzak (üçgensiz) vertex'lerle 5023'e tamamlanır ve
 * indeksler, verilen noktalardaki vertex'ler FLAME indekslerine düşecek biçimde yeniden sıralanır.
 */
function flameLikeFace(targets: readonly [FlameLandmarkId, number, number][]) {
  const face = createSyntheticFace({ spacingMm: 2 });
  const grid = face.geometry.getAttribute('position').array as Float32Array;
  const gridCount = grid.length / 3;
  const all = new Float32Array(FLAME_VERTEX_COUNT * 3);
  all.set(grid);
  for (let k = gridCount; k < FLAME_VERTEX_COUNT; k++) all.set([(k - gridCount) * 1e-4, 0, -1], 3 * k);

  const { nx, spacing, x0, y0 } = face.grid;
  const newOf = Array.from({ length: FLAME_VERTEX_COUNT }, (_, i) => i);
  const oldOf = [...newOf];
  for (const [id, xMm, yMm] of targets) {
    const old = Math.round((yMm * MM - y0) / spacing) * nx + Math.round((xMm * MM - x0) / spacing);
    const wanted = FLAME_LANDMARKS[id];
    const displaced = oldOf[wanted];
    const previous = newOf[old];
    newOf[old] = wanted;
    oldOf[wanted] = old;
    newOf[displaced] = previous;
    oldOf[previous] = displaced;
  }
  const positions = new Float32Array(all.length);
  for (let old = 0; old < FLAME_VERTEX_COUNT; old++) positions.set(all.subarray(3 * old, 3 * old + 3), 3 * newOf[old]);
  const index = Array.from(face.geometry.getIndex()!.array, (old) => newOf[old]);
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(positions, 3));
  geometry.setIndex(index);
  const at = (i: number) => [positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]];
  const pivot = { nasion: at(FLAME_LANDMARKS.nasion), pronasale: at(FLAME_LANDMARKS.pronasale), subnasale: at(FLAME_LANDMARKS.subnasale) };
  const deformer = createDeformer(geometry, { vertexMap: Array.from({ length: FLAME_VERTEX_COUNT }, (_, i) => i), pivot });
  return { geometry, deformer, positions };
}

/** Sentetik yüzde FLAME noktalarının yerleri (mm, x ve y; yüzeydeki ızgara vertex'i). */
const FLAME_PLACES: [FlameLandmarkId, number, number][] = [
  ['nasion', 0, 30],
  ['pronasale', 0, -10],
  ['subnasale', 0, -22],
  ['glabella', 0, 44],
  ['rhinion', 0, 12],
  ['columella_point', 0, -16],
  ['labrale_superius', 0, -34],
  ['alare_left', 14, -16],
  ['alare_right', -14, -16],
  ['alar_crease_left', 16, -20],
  ['alar_crease_right', -16, -20],
];

describe('FLAME topolojisinde noktalar shared/flame_regions.json indekslerinden', () => {
  const { geometry, deformer, positions } = flameLikeFace(FLAME_PLACES);
  const landmarks = findLandmarks(geometry, deformer)!;

  it('kök, uç, taban motorun noktaları; rhinion, kolumella ve kanat noktaları tam FLAME indeksi', () => {
    expect(landmarks).not.toBeNull();
    const v = landmarks.vertices;
    expect([v.nasion, v.pronasale, v.subnasale]).toEqual([FLAME_LANDMARKS.nasion, FLAME_LANDMARKS.pronasale, FLAME_LANDMARKS.subnasale]);
    expect(v.rhinion).toBe(FLAME_LANDMARKS.rhinion);
    expect(v.columella).toBe(FLAME_LANDMARKS.columella_point);
    for (const id of ['alare_left', 'alare_right', 'alar_crease_left', 'alar_crease_right'] as const) {
      expect(v[id], id).toBe(FLAME_LANDMARKS[id]);
    }
  });

  it('glabella ve üst dudak yerel aramayla en çok bir halka komşuya kayar (≤ 3 mm), orta hatta kalır', () => {
    for (const [id, seed] of [['glabella', FLAME_LANDMARKS.glabella], ['labrale_superius', FLAME_LANDMARKS.labrale_superius]] as const) {
      const found = landmarks.vertices[id]!;
      const d = Math.hypot(...[0, 1, 2].map((k) => positions[3 * found + k] - positions[3 * seed + k]));
      expect(d, id).toBeLessThanOrEqual(3 * MM + 1e-9);
      expect(Math.abs(positions[3 * found]), id).toBeLessThan(2.1 * MM);
    }
  });

  it('FLAME noktalarıyla da ölçümler hesaplanır ve araç farkları ölçüme yansır', () => {
    const before = measure(landmarks, pointsOf(deformer.source));
    deformer.apply({ alar_base_width: -3 });
    const after = measure(landmarks, pointsOf(deformer.source, deformer.displacement));
    deformer.apply({});
    expect(before.alar_width?.value).toBeCloseTo(28, 4); // ±14 mm (Float32 konumlar)
    expect((after.alar_base_width?.value ?? NaN) - (before.alar_base_width?.value ?? NaN)).toBeCloseTo(-3, 2);
  });

  it('5023 vertex ama FLAME uç indeksi motorun ucunda değilse geometriden aranır (başka bir mesh)', () => {
    const wrong = FLAME_PLACES.map(([id, x, y]): [FlameLandmarkId, number, number] =>
      id === 'pronasale' ? [id, 0, 0] : id.startsWith('alare') ? [id, Math.sign(x) * 30, 0] : [id, x, y],
    );
    const other = flameLikeFace(wrong);
    // Motorun noktaları gerçek burundan (pivot); FLAME ucu (3564) ise y = 0'da, sırtın ortasında: tutarsız.
    const deformer2 = createDeformer(other.geometry, {
      vertexMap: Array.from({ length: FLAME_VERTEX_COUNT }, (_, i) => i),
      pivot: createSyntheticFace().anchors,
    });
    const found = findLandmarks(other.geometry, deformer2)!;
    expect(found.vertices.alare_left).not.toBe(FLAME_LANDMARKS.alare_left);
    expect(found.vertices.alare_right).not.toBe(FLAME_LANDMARKS.alare_right);
  });
});

function setup(options: SyntheticFaceOptions) {
  const face = createSyntheticFace(options);
  const deformer = createDeformer(face.geometry, { vertexMap: face.vertexMap, pivot: face.anchors });
  const landmarks = findLandmarks(face.geometry, deformer)!;
  const before = measure(landmarks, pointsOf(deformer.source));
  const delta = (values: ToolValueInput, id: MeasurementId) => {
    deformer.apply(values);
    const after = measure(landmarks, pointsOf(deformer.source, deformer.displacement));
    deformer.apply({});
    return compareMeasurements(before, after).find((r) => r.id === id)?.delta ?? NaN;
  };
  return { face, deformer, landmarks, before, delta };
}

const WIDTH_CASES: [ToolValueInput, MeasurementId, number][] = [
  [{ tip_width: -2 }, 'tip_width', -2],
  [{ dorsum_width: -2 }, 'dorsum_width', -2],
  [{ alar_base_width: -3 }, 'alar_base_width', -3],
  [{ alar_flare: 2 }, 'alar_width', 2],
  [{ tip_rotation: 10 }, 'nasolabial_angle', 10],
];

describe('seyrek ağ (2,5 mm, FLAME burnu ≈ 2-2,5 mm)', () => {
  const sparse = setup({ spacingMm: 2.5 });
  const dense = setup({});

  it('bütün noktalar bulunur; sol–sağ çiftleri ayna simetrik', () => {
    for (const id of LANDMARK_IDS) expect(sparse.landmarks.vertices[id], id).toBeTypeOf('number');
    const at = pointsOf(sparse.deformer.source);
    const pairs: [LandmarkId, LandmarkId][] = [['tip_left', 'tip_right'], ['dorsum_left', 'dorsum_right'], ['alare_left', 'alare_right']];
    for (const [left, right] of pairs) {
      const l = at(sparse.landmarks.vertices[left]!);
      const r = at(sparse.landmarks.vertices[right]!);
      expect(l[0] + r[0], left).toBeCloseTo(0, 9);
      expect(l[1], left).toBeCloseTo(r[1], 9);
    }
  });

  it.each(WIDTH_CASES)('%o → %s farkı = %d', (values, id, expected) => {
    expect(Math.abs(sparse.delta(values, id) - expected)).toBeLessThan(0.005);
  });

  it('kolumella noktası ağ aralığıyla bir ağ aralığından az kayar (önce 6,9 → 14,0 mm)', () => {
    const a = dense.before.columella_length?.value ?? NaN;
    const b = sparse.before.columella_length?.value ?? NaN;
    expect(Math.abs(a - b)).toBeLessThan(2.5);
  });
});

describe('keskin kanatlı yüz: kanat noktaları ölçülen kanada göre', () => {
  it.each([14, 20])('%i mm kanatta alare duvarda; kanat genişliği ve araç farkları tam değer', (width) => {
    const s = setup({ alarHalfWidthMm: width });
    expect(Math.abs((s.before.alar_width?.value ?? NaN) - 2 * width)).toBeLessThanOrEqual(2);
    for (const [values, id, expected] of WIDTH_CASES) {
      expect(Math.abs(s.delta(values, id) - expected), `${JSON.stringify(values)} ${id}`).toBeLessThan(0.005);
    }
  });
});

it('sırt şeridi kemer aracının bölgesinde (HUMP_SD_RANGE): ölçülen tepe aracın tam etkili yerinde', () => {
  const s = setup({ humpMm: 3 });
  const frame = buildNoseFrame(s.deformer.anchors!)!;
  const { sd } = noseCoords(s.deformer.source, frame);
  expect(s.landmarks.ridge.length).toBeGreaterThan(20);
  for (const i of s.landmarks.ridge) {
    expect(sd[i]).toBeGreaterThanOrEqual(HUMP_SD_RANGE[0]);
    expect(sd[i]).toBeLessThanOrEqual(HUMP_SD_RANGE[1]);
  }
});

describe('eğri burun: ayna değişmezliği', () => {
  // Burnun sola ya da sağa eğik olması ölçümü değiştirmemeli. Çok eğik burunda (≳ 3 mm) uç çifti bulunamayabilir
  // (pencereler ve genişlik araçları yüzün orta hattına göre); o zaman iki yönde de "ölçülemedi" olmalı.
  const ids: [ToolValueInput, MeasurementId][] = [
    [{ tip_width: -2 }, 'tip_width'],
    [{ dorsum_width: -2 }, 'dorsum_width'],
  ];
  it.each([
    [2, undefined],
    [3, undefined],
    [4, undefined],
    [2, 2.5],
    [3, 2.5],
    [4, 2.5],
  ])('%i mm sapma, ağ %s: sola ve sağa eğik burunda genişlik ve araç farkı aynı', (deviation, spacingMm) => {
    const left = setup({ deviationMm: deviation, humpMm: 2, spacingMm });
    const right = setup({ deviationMm: -deviation, humpMm: 2, spacingMm });
    for (const [values, id] of ids) {
      const a = [left.before[id]?.value ?? NaN, left.delta(values, id)];
      const b = [right.before[id]?.value ?? NaN, right.delta(values, id)];
      for (let k = 0; k < 2; k++) {
        if (Number.isNaN(a[k])) expect(b[k], `${id} ${k ? 'fark' : 'önce'}`).toBeNaN();
        else expect(b[k], `${id} ${k ? 'fark' : 'önce'}`).toBeCloseTo(a[k], 6);
      }
    }
  });
});

describe('uç üstü dolgun burun: kemer aracı ölçülen kemere göre', () => {
  // Kemer bölgesinin hemen ucundaki geçiş bölgesine (sd ≈ 0,74-0,78) bir tümsek: oradaki yükseklik araç ölçekleyicisine
  // girerse sınır ölçülen kemerden büyük, ölçülen fark değerden küçük olur.
  it.each([
    [0.74, 2],
    [0.76, 2.5],
    [0.78, 3],
  ])('tümsek sd %d, %d mm: sınır = ölçülen kemer, fark = değer', (at, amplitudeMm) => {
    const face = createSyntheticFace({ humpMm: 1 });
    const position = face.geometry.getAttribute('position');
    const { sd, x } = noseCoords(position.array, buildNoseFrame(face.anchors)!);
    for (let i = 0; i < position.count; i++) {
      const w = Math.exp(-(((sd[i] - at) / 0.035) ** 2) / 2) * Math.exp(-((x[i] / (5 * MM)) ** 2) / 2);
      position.setZ(i, position.getZ(i) + amplitudeMm * MM * w);
    }
    const deformer = createDeformer(face.geometry, { vertexMap: face.vertexMap, pivot: face.anchors });
    const landmarks = findLandmarks(face.geometry, deformer)!;
    const before = measure(landmarks, pointsOf(deformer.source)).hump_height?.value ?? NaN;
    expect(before).toBeGreaterThan(0.5);
    expect(deformer.limits.dorsal_hump?.min).toBe(-Math.floor(before * 10) / 10);
    for (const value of [-0.3, deformer.limits.dorsal_hump!.min, 1]) {
      deformer.apply({ dorsal_hump: value });
      const after = measure(landmarks, pointsOf(deformer.source, deformer.displacement)).hump_height?.value ?? NaN;
      deformer.apply({});
      expect(after - before, `değer ${value}`).toBeCloseTo(value, 3);
    }
  });
});
