// Deformasyon motoru (F6): kaydırıcı değerlerini kafa mesh'ine uygular. Sahip: Anıl.
// pos = taban + Σ araç(değer). Her araç tabandan hesaplanır, sonuçlar toplanır: sıra önemsizdir ve her
// aracın birim tamlığı (en büyük yer değiştirme = değer) ötekilerden bağımsız korunur.
// Hesap kaynak (FLAME) vertex'lerinde yapılır, metadata.vertex_map ile GLB vertex'lerine dağıtılır:
// UV dikişinde çoğalan kopyalar aynı yer değiştirmeyi alır, dikiş yırtılmaz.

import { BufferAttribute, type BufferGeometry } from 'three';
import { TOOL_IDS, TOOLS, type ToolId } from '../../config/tools';
import { computeSeamlessNormals, weldGroups, type WeldGroups } from '../../three/headModel';
import { measureAlae } from './alae';
import { buildToolFields, type ToolField, type ToolRange } from './fields';
import { createFoldGuard } from './foldGuard';
import {
  anchorsFromPivot,
  buildNoseFrame,
  estimateAnchors,
  noseCoords,
  snapToSurface,
  type NoseAnchors,
} from './noseFrame';
import { sourceNormals } from './sourceMesh';

export type ToolValueInput = Readonly<Partial<Record<ToolId, number>>>;

export interface DeformerOptions {
  /** metadata.vertex_map (GLB vertex → FLAME vertex). Yoksa ya da bozuksa aynı konumdaki vertex'ler birleştirilir. */
  vertexMap?: ArrayLike<number> | null;
  /** metadata.pivot: {nasion, pronasale, subnasale} (m). Yoksa burun mesh'in orta hat profilinden tahmin edilir. */
  pivot?: unknown;
}

export interface Deformer {
  /** Burun bulunamadıysa false; apply hiçbir şey yapmaz, model düzenlenmemiş hâliyle görünür. */
  readonly ready: boolean;
  /** Kullanılan (yüzeye oturtulmuş) burun noktaları. */
  readonly anchors: NoseAnchors | null;
  /** Bu modelde çalışan araçlar. */
  readonly tools: readonly ToolId[];
  /** Araç aralığından dar olan geçerli aralıklar (ör. kemer en çok kendi yüksekliği kadar azalır). */
  readonly limits: Readonly<Partial<Record<ToolId, ToolRange>>>;
  /** Son uygulanan yer değiştirme, kaynak vertex başına xyz (m). Fark haritası ve ölçümler okur; değiştirmeyin. */
  readonly displacement: Float64Array;
  /** Son uygulamada katlanma korumasının yumuşatma turu (0 = gerek olmadı). Tanı ve testler için. */
  readonly foldFixRounds: number;
  /** Kaynak vertex'lerin düzenlenmemiş konumları, xyz (m). */
  readonly source: Float64Array;
  /** GLB vertex → kaynak vertex. */
  readonly sourceOf: Uint32Array;
  /** Değerleri (arayüz birimleri: mm, °, %) uygular; konumlar ve normaller güncellenir. Değerler aynıysa iş yapmaz. */
  apply(values: ToolValueInput): void;
}

/** Değeri aracın aralığına kırpar; sayı değilse 0. Arayüzden gelen bozuk bir değer akışı bozamaz. */
export function clampToolValue(id: ToolId, value: number | undefined): number {
  if (value === undefined || !Number.isFinite(value)) return 0;
  const { min, max } = TOOLS[id];
  return Math.min(max, Math.max(min, value));
}

/** Konum özniteliğini düz Float32 BufferAttribute yapar (sıkıştırılmış ya da iç içe GLB'ler için). */
function float32Positions(geometry: BufferGeometry): BufferAttribute {
  const current = geometry.getAttribute('position');
  if (current instanceof BufferAttribute && current.array instanceof Float32Array && current.itemSize === 3 && !current.normalized) {
    return current;
  }
  const array = new Float32Array(current.count * 3);
  for (let i = 0; i < current.count; i++) {
    array[3 * i] = current.getX(i);
    array[3 * i + 1] = current.getY(i);
    array[3 * i + 2] = current.getZ(i);
  }
  const attribute = new BufferAttribute(array, 3);
  geometry.setAttribute('position', attribute);
  return attribute;
}

const BASE_KEY = 'deformBase';

/**
 * Düzenlenmemiş konumlar. İlk motor kopyasını geometry.userData'ya koyar; sonraki motorlar (ör. pivot
 * geldi, motor yeniden kuruldu) aynı tabanı kullanır ve geometriyi önce tabana döndürür.
 */
function basePositions(geometry: BufferGeometry, position: BufferAttribute): { base: Float32Array; restored: boolean } {
  const array = position.array as Float32Array;
  const stored: unknown = geometry.userData[BASE_KEY];
  if (stored instanceof Float32Array && stored.length === array.length) {
    array.set(stored);
    position.needsUpdate = true;
    return { base: stored, restored: true };
  }
  const base = Float32Array.from(array);
  geometry.userData[BASE_KEY] = base;
  return { base, restored: false };
}

function groupsFromVertexMap(vertexMap: ArrayLike<number> | null | undefined, count: number): WeldGroups | null {
  if (!vertexMap || vertexMap.length !== count) return null;
  const groupOf = new Uint32Array(count);
  let groupCount = 0;
  for (let i = 0; i < count; i++) {
    const value = vertexMap[i];
    if (!Number.isInteger(value) || value < 0 || value > 10_000_000) return null;
    groupOf[i] = value;
    if (value + 1 > groupCount) groupCount = value + 1;
  }
  return { groupOf, groupCount };
}

/** Üçgenleri kaynak vertex üçlülerine çevirir; yalnız en az bir köşesi oynayabilenler (index yoksa ardışık üçlüler). */
function sourceTriangles(geometry: BufferGeometry, groupOf: Uint32Array, movable: Uint8Array): Uint32Array {
  const index = geometry.getIndex();
  const count = index ? index.count : groupOf.length;
  const out: number[] = [];
  for (let t = 0; t + 2 < count; t += 3) {
    const a = groupOf[index ? index.getX(t) : t];
    const b = groupOf[index ? index.getX(t + 1) : t + 1];
    const c = groupOf[index ? index.getX(t + 2) : t + 2];
    if (a === undefined || b === undefined || c === undefined || a === b || b === c || a === c) continue;
    if (movable[a] || movable[b] || movable[c]) out.push(a, b, c);
  }
  return Uint32Array.from(out);
}

function resolveAnchors(pivot: unknown, positions: Float32Array): NoseAnchors | null {
  const anchors = anchorsFromPivot(pivot) ?? estimateAnchors(positions);
  if (!anchors) return null;
  return {
    nasion: snapToSurface(anchors.nasion, positions),
    pronasale: snapToSurface(anchors.pronasale, positions),
    subnasale: snapToSurface(anchors.subnasale, positions),
  };
}

export function createDeformer(geometry: BufferGeometry, options: DeformerOptions = {}): Deformer {
  const position = float32Positions(geometry);
  const count = position.count;
  const { base, restored } = basePositions(geometry, position);
  // Normaller, yüklemedeki gibi konuma göre birleştirilmiş gruplarla hesaplanır (ilk kaydırmada ışık sıçramasın).
  const welded = weldGroups(new BufferAttribute(base, 3));
  if (restored) computeSeamlessNormals(geometry, welded);
  const groups = groupsFromVertexMap(options.vertexMap, count) ?? welded;
  const { groupOf, groupCount } = groups;

  const source = new Float64Array(groupCount * 3);
  for (let i = 0; i < count; i++) {
    const g = 3 * groupOf[i];
    source[g] = base[3 * i];
    source[g + 1] = base[3 * i + 1];
    source[g + 2] = base[3 * i + 2];
  }

  const anchors = resolveAnchors(options.pivot, base);
  const frame = anchors ? buildNoseFrame(anchors) : null;
  let built: ReturnType<typeof buildToolFields> = { fields: {}, limits: {} };
  if (frame) {
    const coords = noseCoords(source, frame);
    // Kanat pencereleri ölçülen kanat genişliğine göre (alae.ts); ölçülemezse burun uzunluğuna göre.
    const normals = sourceNormals(geometry, { anchors: frame.anchors, source, sourceOf: groupOf });
    built = buildToolFields(coords, frame, measureAlae(coords, normals, frame));
  }
  const active: [ToolId, ToolField][] = TOOL_IDS.flatMap((id) => {
    const field = built.fields[id];
    return field ? [[id, field] as [ToolId, ToolField]] : [];
  });

  // Herhangi bir aracın oynatabileceği GLB vertex'leri: her uygulamada yalnız bunlar yazılır.
  const movable = new Uint8Array(groupCount);
  for (const [, field] of active) for (const s of field.indices) movable[s] = 1;
  const touched: number[] = [];
  for (let i = 0; i < count; i++) if (movable[groupOf[i]]) touched.push(i);
  const affected = Uint32Array.from(touched);
  // Birkaç araç uç değerde aynı bölgede toplanınca katlanmayı önler (foldGuard.ts).
  const guard = active.length > 0 ? createFoldGuard(sourceTriangles(geometry, groupOf, movable), movable, source) : null;
  let foldFixRounds = 0;

  const displacement = new Float64Array(groupCount * 3);
  const array = position.array as Float32Array;
  let lastKey = active.map(() => 0).join(',');

  return {
    ready: active.length > 0,
    anchors: frame ? frame.anchors : null,
    tools: active.map(([id]) => id),
    limits: built.limits,
    displacement,
    get foldFixRounds() {
      return foldFixRounds;
    },
    source,
    sourceOf: groupOf,
    apply(values) {
      const current = active.map(([id]) => clampToolValue(id, values[id]));
      const key = current.join(',');
      if (key === lastKey) return;
      lastKey = key;
      displacement.fill(0);
      active.forEach(([, field], t) => {
        if (current[t] !== 0) field.accumulate(current[t], source, displacement);
      });
      foldFixRounds = guard ? guard.apply(displacement) : 0;
      for (let k = 0; k < affected.length; k++) {
        const i = affected[k];
        const o = 3 * i;
        const g = 3 * groupOf[i];
        array[o] = base[o] + displacement[g];
        array[o + 1] = base[o + 1] + displacement[g + 1];
        array[o + 2] = base[o + 2] + displacement[g + 2];
      }
      position.needsUpdate = true;
      computeSeamlessNormals(geometry, welded);
      geometry.boundingSphere = null; // three.js gerekince yeniden hesaplar (görüş alanı kırpması, ışın)
      geometry.boundingBox = null;
    },
  };
}
