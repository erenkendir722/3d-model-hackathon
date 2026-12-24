// GLB'deki kafa mesh'i, dikişsiz normaller ve görüntüleme malzemeleri. Sahip: Anıl.
// DOM gerektirmeyen saf fonksiyonlar; vitest ile node ortamında test edilir.

import {
  BufferAttribute,
  type BufferGeometry,
  DoubleSide,
  type InterleavedBufferAttribute,
  type Material,
  Matrix4,
  type Mesh,
  MeshStandardMaterial,
  type Object3D,
  type Texture,
} from 'three';
import type { Vec3 } from './cameraPresets';

/** 'texture' = fotoğraflardan gelen ten dokusu; 'clay' = dokusuz kil, yalnız biçimi gösterir. */
export type ShadingMode = 'texture' | 'clay';

export interface HeadModel {
  /** Kopya geometri: düğüm dönüşümü işlenmiş, metre, kanonik çerçeve. Vertex sırası GLB ile aynı (vertex_map geçerli). */
  geometry: BufferGeometry;
  /** Ten dokusu (baseColor); GLB'de yoksa null. */
  map: Texture | null;
  /** GLB'de vertex rengi (COLOR_0) var mı; doku yoksa yedek olarak kullanılır. */
  hasVertexColors: boolean;
  /** Vertex renginin alfası var mı (COLOR_0 dört bileşenli): mesh kenarında saydamlaşır. */
  hasVertexAlpha: boolean;
}

/**
 * Kafa dışındaki mesh (Faz 2.8: taramanın saçı, GLB'de `hair` düğümü; dokulu saçta opak bölüm ve saydamlaşan kenar ayrı
 * mesh'lerdir). Deforme edilmez, düzenlemeye ve ölçüme girmez; görüntüleyici ve pafta kafayla birlikte çizer.
 */
export interface ExtraMesh extends HeadModel {
  name: string;
}

export interface WeldGroups {
  /** vertex → grup; aynı konumdaki vertex'ler (UV dikişi kopyaları) aynı gruptadır. */
  groupOf: Uint32Array;
  groupCount: number;
}

/** GLB'de kafanın düğüm adı (docs/api.md, backend export.py). */
export const HEAD_NODE_NAME = 'head';
export const CLAY_COLOR = '#cbc2ba';
const CLAY_ROUGHNESS = 0.85;
const TEXTURE_ROUGHNESS = 0.9;
/** Eğik bakılan yüzeyde (saçın yanı, yanak) doku tek yönde bulanıklaşmasın; three.js ekran kartının sınırına kırpar. */
const TEXTURE_ANISOTROPY = 8;
const IDENTITY = new Matrix4();

type PositionLike = BufferAttribute | InterleavedBufferAttribute;

function isMesh(object: Object3D): object is Mesh {
  return (object as Mesh).isMesh === true;
}

function vertexCount(mesh: Mesh): number {
  return mesh.geometry.getAttribute('position')?.count ?? 0;
}

function textureOf(material: Material | Material[]): Texture | null {
  const first = Array.isArray(material) ? material[0] : material;
  return (first as { map?: Texture | null } | undefined)?.map ?? null;
}

/** GLTFLoader tek primitive'li düğümde mesh'e düğümün adını verir; çok primitive'lide adı taşıyan üst gruptur. */
function underHeadNode(object: Object3D): boolean {
  for (let node: Object3D | null = object; node; node = node.parent) if (node.name === HEAD_NODE_NAME) return true;
  return false;
}

function largest(meshes: Mesh[]): Mesh | null {
  return meshes.reduce<Mesh | null>((best, mesh) => (best && vertexCount(best) >= vertexCount(mesh) ? best : mesh), null);
}

function describe(geometry: BufferGeometry, material: Material | Material[]): HeadModel {
  const color = geometry.hasAttribute('color') ? geometry.getAttribute('color') : null;
  const map = textureOf(material);
  if (map) map.anisotropy = TEXTURE_ANISOTROPY;
  return {
    geometry,
    map,
    hasVertexColors: color !== null,
    hasVertexAlpha: color?.itemSize === 4,
  };
}

/**
 * Kafa mesh'i: `head` düğümündeki (çok primitive'liyse en çok vertex'li) mesh; adlı düğüm yoksa sahnedeki en çok
 * vertex'li mesh (eski ya da dışarıdan gelen GLB). Saç kafadan çok vertex'li olabilir: yalnız boyuta bakılamaz.
 * Dünya matrisleri güncellenir.
 */
export function findHeadMesh(root: Object3D): Mesh | null {
  root.updateMatrixWorld(true);
  const meshes: Mesh[] = [];
  root.traverse((object) => {
    if (isMesh(object)) meshes.push(object);
  });
  return largest(meshes.filter(underHeadNode)) ?? largest(meshes);
}

/**
 * Kafa mesh'ini (findHeadMesh) çıkarır. Geometri kopyalanır: yükleyici önbelleğindeki asıl GLB değişmez,
 * deformasyon kopyada yapılır.
 */
export function extractHeadModel(root: Object3D): HeadModel | null {
  const head = findHeadMesh(root);
  if (!head) return null;

  const geometry = head.geometry.clone();
  if (!head.matrixWorld.equals(IDENTITY)) geometry.applyMatrix4(head.matrixWorld);
  // GLB'deki normaller dikişteki kopyalar için ayrı ayrı hesaplanmış olabilir; ışıkta dikiş görünmesin.
  computeSeamlessNormals(geometry);
  return describe(geometry, head.material);
}

/** Kafa dışındaki mesh'ler (ExtraMesh): kopya geometri, düğüm dönüşümü işlenmiş. Kafa yoksa boş. */
export function extractExtraMeshes(root: Object3D): ExtraMesh[] {
  const head = findHeadMesh(root);
  if (!head) return [];
  const extras: ExtraMesh[] = [];
  root.traverse((object) => {
    if (!isMesh(object) || object === head) return;
    const geometry = object.geometry.clone();
    if (!object.matrixWorld.equals(IDENTITY)) geometry.applyMatrix4(object.matrixWorld);
    extras.push({ name: object.name, ...describe(geometry, object.material) });
  });
  return extras;
}

/** Aynı konumdaki vertex'leri gruplar. Konumlar 1 µm'lik ızgaraya yuvarlanarak karşılaştırılır. */
export function weldGroups(position: PositionLike, tolerance = 1e-6): WeldGroups {
  const inverse = 1 / tolerance;
  const ids = new Map<string, number>();
  const groupOf = new Uint32Array(position.count);
  for (let i = 0; i < position.count; i++) {
    const key = `${Math.round(position.getX(i) * inverse)},${Math.round(position.getY(i) * inverse)},${Math.round(position.getZ(i) * inverse)}`;
    let group = ids.get(key);
    if (group === undefined) {
      group = ids.size;
      ids.set(key, group);
    }
    groupOf[i] = group;
  }
  return { groupOf, groupCount: ids.size };
}

function accumulate(sums: Float64Array, group: number, x: number, y: number, z: number): void {
  sums[3 * group] += x;
  sums[3 * group + 1] += y;
  sums[3 * group + 2] += z;
}

/**
 * Alanla ağırlıklı vertex normalleri; aynı konumdaki kopyalar ortak normal alır, dikişte ışık kırılmaz.
 * Deformasyon motoru her güncellemede çağırabilir: grupları bir kez hesaplayıp ikinci argümanla verin.
 */
export function computeSeamlessNormals(
  geometry: BufferGeometry,
  groups: WeldGroups = weldGroups(geometry.getAttribute('position')),
): void {
  const position = geometry.getAttribute('position');
  const index = geometry.getIndex();
  const { groupOf, groupCount } = groups;
  const sums = new Float64Array(groupCount * 3);
  const triangles = Math.floor((index ? index.count : position.count) / 3);

  for (let t = 0; t < triangles; t++) {
    const a = index ? index.getX(3 * t) : 3 * t;
    const b = index ? index.getX(3 * t + 1) : 3 * t + 1;
    const c = index ? index.getX(3 * t + 2) : 3 * t + 2;
    const ax = position.getX(a);
    const ay = position.getY(a);
    const az = position.getZ(a);
    const ux = position.getX(b) - ax;
    const uy = position.getY(b) - ay;
    const uz = position.getZ(b) - az;
    const vx = position.getX(c) - ax;
    const vy = position.getY(c) - ay;
    const vz = position.getZ(c) - az;
    // (b − a) × (c − a): uzunluğu üçgen alanının iki katı, böylece normaller alanla ağırlıklanır.
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    accumulate(sums, groupOf[a], nx, ny, nz);
    accumulate(sums, groupOf[b], nx, ny, nz);
    accumulate(sums, groupOf[c], nx, ny, nz);
  }

  let normal = geometry.getAttribute('normal');
  if (
    !(normal instanceof BufferAttribute) ||
    !(normal.array instanceof Float32Array) ||
    normal.itemSize !== 3 ||
    normal.count !== position.count
  ) {
    normal = new BufferAttribute(new Float32Array(position.count * 3), 3);
    geometry.setAttribute('normal', normal);
  }
  const out = normal.array as Float32Array;
  for (let i = 0; i < position.count; i++) {
    const g = 3 * groupOf[i];
    const length = Math.hypot(sums[g], sums[g + 1], sums[g + 2]) || 1;
    out[3 * i] = sums[g] / length;
    out[3 * i + 1] = sums[g + 1] / length;
    out[3 * i + 2] = sums[g + 2] / length;
  }
  normal.needsUpdate = true;
}

function isVec3(value: unknown): value is Vec3 {
  return Array.isArray(value) && value.length === 3 && value.every((v) => Number.isFinite(v));
}

/** metadata.pivot landmark'larının ortalaması (≈ burnun ortası); görüntüleyici bu nokta etrafında döner. */
export function pivotCenter(pivot: Readonly<Record<string, unknown>> | null | undefined): Vec3 {
  const points = Object.values(pivot ?? {}).filter(isVec3);
  if (points.length === 0) return [0, 0, 0];
  let x = 0;
  let y = 0;
  let z = 0;
  for (const [px, py, pz] of points) {
    x += px;
    y += py;
    z += pz;
  }
  return [x / points.length, y / points.length, z / points.length];
}

// Alt görünümde boyun açıklığından içeri bakılınca arka yüzler kaybolup delik görünmesin diye çift yüz.
const SURFACE = { metalness: 0, side: DoubleSide } as const;

export function createClayMaterial(): MeshStandardMaterial {
  return new MeshStandardMaterial({ ...SURFACE, color: CLAY_COLOR, roughness: CLAY_ROUGHNESS });
}

/** Fark haritası (F16): renk vertex renginden (features/heatmap), ışık kildeki gibi biçimi gösterir. */
export function createHeatmapMaterial(): MeshStandardMaterial {
  return new MeshStandardMaterial({ ...SURFACE, vertexColors: true, roughness: CLAY_ROUGHNESS });
}

/**
 * Görüntüleme malzemesi. Doku modunda doku yoksa vertex rengine, o da yoksa kile düşer.
 * GLB'nin kendi malzemesi kullanılmaz: glTF'te metallic varsayılanı 1'dir ve ortam haritası
 * olmadan kafayı karartır. Bu yüzden değerleri burada biz veririz.
 * Alfalı vertex renginde (saçın kenarı, docs/api.md: rengi beyaz) kenar iki kipte de saydamlaşır.
 */
export function createHeadMaterial(model: HeadModel, mode: ShadingMode): MeshStandardMaterial {
  const fade = model.hasVertexAlpha ? { vertexColors: true, transparent: true } : {};
  if (mode === 'texture' && model.map) {
    return new MeshStandardMaterial({ ...SURFACE, ...fade, map: model.map, roughness: TEXTURE_ROUGHNESS });
  }
  if (mode === 'texture' && model.hasVertexColors) {
    return new MeshStandardMaterial({ ...SURFACE, ...fade, vertexColors: true, roughness: TEXTURE_ROUGHNESS });
  }
  return new MeshStandardMaterial({ ...SURFACE, ...fade, color: CLAY_COLOR, roughness: CLAY_ROUGHNESS });
}
