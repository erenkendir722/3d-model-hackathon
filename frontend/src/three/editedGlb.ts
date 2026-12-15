// Düzenlenmiş modelin GLB'si (F12, "Düzenlenmiş model (GLB)"). Sahip: Anıl.
// Orijinal GLB'nin kopyasında yalnız kafa mesh'inin konum (POSITION) ve normal (NORMAL) baytları değiştirilir,
// konumların min/max'ı güncellenir; doku, UV, indeksler ve öteki her şey bayt bayt aynı kalır. Deformasyon,
// görüntüleyicideki motorla aynı girdilerle (araç değerleri, vertex_map, pivot) kurulur: sonuç ekrandakinin aynısıdır.
// Görüntüleyici gibi düğümün dünya dönüşümünü işler: konumlar dünyaya taşınır, motor uygulanır, yerele geri döner.
// Nicemlenmiş (KHR_mesh_quantization) ya da alışılmadık düzende bir GLB'de (ör. konum erişimcisini başka bir
// primitive de kullanıyor) baytlar yerinde değiştirilemez; o zaman three.js ile yüklenip GLTFExporter ile yeniden
// yazılır (geometri aynı, dosya düzeni farklı). Draco ve meshopt çözücüsü yüklenmez: o dosyalar reject eder
// (görüntüleyici de açamaz; backend'in GLB'si sıkıştırılmamıştır).

import { BufferAttribute, BufferGeometry, Matrix3, Matrix4, Quaternion, Vector3 } from 'three';
import { TOOL_IDS } from '../config/tools';
import { clampToolValue, createDeformer, type ToolValueInput } from '../features/deform/deformer';
import { extractHeadModel, findHeadMesh, HEAD_NODE_NAME } from './headModel';

export const GLB_MIME = 'model/gltf-binary';

export interface EditedGlbInput {
  /** Sunucudaki model.glb'nin baytları (değiştirilmez). */
  original: ArrayBuffer;
  /** Onaylı araç değerleri, arayüz birimleriyle (SONRASI görüntüleyicisine verilenler). */
  values: ToolValueInput;
  /** metadata.vertex_map ve metadata.pivot: görüntüleyiciye verilenlerin aynısı. */
  vertexMap: ArrayLike<number> | null;
  pivot: Readonly<Record<string, unknown>> | null;
}

const GLB_MAGIC = 0x46546c67; // 'glTF'
const CHUNK_JSON = 0x4e4f534a;
const CHUNK_BIN = 0x004e4942;
const FLOAT = 5126;
const INDEX_TYPES: Readonly<Record<number, number>> = { 5121: 1, 5123: 2, 5125: 4 };
const TRIANGLES = 4;
/** Bu uzantılarla baytlar yerinde değiştirilemez. */
const PACKED_EXTENSIONS = ['KHR_draco_mesh_compression', 'EXT_meshopt_compression', 'KHR_mesh_quantization'];

interface GltfAccessor {
  bufferView?: number;
  byteOffset?: number;
  componentType: number;
  normalized?: boolean;
  count: number;
  type: string;
  min?: number[];
  max?: number[];
  sparse?: unknown;
}
interface GltfPrimitive {
  attributes: Record<string, number>;
  indices?: number;
  mode?: number;
  extensions?: Record<string, unknown>;
}
interface GltfNode {
  name?: string;
  mesh?: number;
  children?: number[];
  matrix?: number[];
  translation?: number[];
  rotation?: number[];
  scale?: number[];
}
interface GltfJson {
  scene?: number;
  scenes?: { nodes?: number[] }[];
  nodes?: GltfNode[];
  meshes?: { primitives: GltfPrimitive[] }[];
  accessors?: GltfAccessor[];
  bufferViews?: { buffer?: number; byteOffset?: number; byteLength: number; byteStride?: number }[];
  buffers?: { uri?: string; byteLength: number }[];
  extensionsUsed?: string[];
}

interface Glb {
  json: GltfJson;
  /** JSON parçasının bayt uzunluğu (dolgu dahil). */
  jsonLength: number;
  /** BIN verisinin dosyadaki başlangıcı ve uzunluğu; BIN yoksa null. */
  bin: { start: number; length: number } | null;
}

/** Değerler (aralığa kırpılmış) hiçbir aracı oynatmıyorsa false. */
function hasEdits(values: ToolValueInput): boolean {
  return TOOL_IDS.some((id) => clampToolValue(id, values[id]) !== 0);
}

/** GLB kabını okur. GLB değilse Error. */
function parseGlb(buffer: ArrayBuffer): Glb {
  const view = new DataView(buffer);
  if (buffer.byteLength < 20 || view.getUint32(0, true) !== GLB_MAGIC || view.getUint32(4, true) !== 2) {
    throw new Error('GLB değil (glTF 2.0 ikili kabı bekleniyordu)');
  }
  const total = Math.min(view.getUint32(8, true), buffer.byteLength);
  const jsonLength = view.getUint32(12, true);
  if (view.getUint32(16, true) !== CHUNK_JSON || 20 + jsonLength > total) throw new Error('GLB JSON parçası bozuk');
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, jsonLength))) as GltfJson;
  const binHeader = 20 + jsonLength;
  let bin: Glb['bin'] = null;
  if (binHeader + 8 <= total && view.getUint32(binHeader + 4, true) === CHUNK_BIN) {
    const length = view.getUint32(binHeader, true);
    if (binHeader + 8 + length <= total) bin = { start: binHeader + 8, length };
  }
  return { json, jsonLength, bin };
}

function localMatrix(node: GltfNode): Matrix4 {
  if (node.matrix?.length === 16) return new Matrix4().fromArray(node.matrix);
  const [tx = 0, ty = 0, tz = 0] = node.translation ?? [];
  const [qx = 0, qy = 0, qz = 0, qw = 1] = node.rotation ?? [];
  const [sx = 1, sy = 1, sz = 1] = node.scale ?? [];
  return new Matrix4().compose(new Vector3(tx, ty, tz), new Quaternion(qx, qy, qz, qw), new Vector3(sx, sy, sz));
}

/**
 * Görüntüleyicinin kafa saydığı primitive (findHeadMesh): `head` düğümündeki en çok vertex'li; adlı düğüm yoksa
 * sahnedeki en çok vertex'li; eşitlikte ilk. Sahne ağacı three.js'in gezdiği sırayla (derinlik öncelikli) dolaşılır;
 * düğümün dünya matrisi de bulunur.
 */
function headPrimitive(json: GltfJson): { primitive: GltfPrimitive; world: Matrix4 } | null {
  const roots = json.scenes?.[json.scene ?? 0]?.nodes;
  if (!roots) return null;
  // Atama iç fonksiyonda yapılıyor: tür, ilk değerle null'a daraltılmasın diye açıkça verilir.
  let found = null as { primitive: GltfPrimitive; world: Matrix4; count: number; named: boolean } | null;
  const visit = (index: number, parent: Matrix4, depth: number, parentNamed: boolean) => {
    const node = json.nodes?.[index];
    if (!node || depth > 64) return;
    const world = parent.clone().multiply(localMatrix(node));
    const named = parentNamed || node.name === HEAD_NODE_NAME;
    for (const primitive of node.mesh !== undefined ? (json.meshes?.[node.mesh]?.primitives ?? []) : []) {
      const count = json.accessors?.[primitive.attributes.POSITION]?.count ?? 0;
      const better = !found || (named && !found.named) || (named === found.named && count > found.count);
      if (better) found = { primitive, world, count, named };
    }
    for (const child of node.children ?? []) visit(child, world, depth + 1, named);
  };
  for (const root of roots) visit(root, new Matrix4(), 0, false);
  return found;
}

/** Float32 VEC3 erişimcisinin BIN içindeki yeri (adım dahil); yerinde yazılamıyorsa null. */
function vec3Layout(glb: Glb, index: number | undefined): { offset: number; stride: number; count: number } | null {
  const { json, bin } = glb;
  const accessor = index === undefined ? undefined : json.accessors?.[index];
  if (!bin || !accessor || accessor.sparse || accessor.normalized || accessor.bufferView === undefined) return null;
  if (accessor.componentType !== FLOAT || accessor.type !== 'VEC3') return null;
  const view = json.bufferViews?.[accessor.bufferView];
  if (!view || (view.buffer ?? 0) !== 0 || json.buffers?.[0]?.uri !== undefined) return null;
  const stride = view.byteStride ?? 12;
  const offset = bin.start + (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0);
  const end = offset + stride * Math.max(0, accessor.count - 1) + 12;
  if (stride < 12 || end > bin.start + bin.length) return null;
  return { offset, stride, count: accessor.count };
}

function readIndices(glb: Glb, buffer: ArrayBuffer, index: number): Uint32Array | null {
  const { json, bin } = glb;
  const accessor = json.accessors?.[index];
  const size = accessor ? INDEX_TYPES[accessor.componentType] : undefined;
  if (!bin || !accessor || !size || accessor.sparse || accessor.type !== 'SCALAR' || accessor.bufferView === undefined) return null;
  const view = json.bufferViews?.[accessor.bufferView];
  if (!view || (view.buffer ?? 0) !== 0) return null;
  const offset = bin.start + (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0);
  if (offset + size * accessor.count > bin.start + bin.length) return null;
  const data = new DataView(buffer);
  const out = new Uint32Array(accessor.count);
  for (let k = 0; k < accessor.count; k++) {
    const at = offset + k * size;
    out[k] = size === 1 ? data.getUint8(at) : size === 2 ? data.getUint16(at, true) : data.getUint32(at, true);
  }
  return out;
}

/** Yerinde değiştirme. Bu GLB'de olanaksızsa null (çağıran three.js ile yeniden yazar). */
function patchInPlace(glb: Glb, input: EditedGlbInput): ArrayBuffer | null {
  const { json } = glb;
  if (json.extensionsUsed?.some((name) => PACKED_EXTENSIONS.includes(name))) return null;
  const head = headPrimitive(json);
  if (!head || head.primitive.extensions || (head.primitive.mode ?? TRIANGLES) !== TRIANGLES) return null;
  const position = vec3Layout(glb, head.primitive.attributes.POSITION);
  if (!position) return null;
  // Konum ya da normal erişimcisini başka bir primitive de kullanıyorsa yerinde yazmak onu da bozar (yalnız kafanın
  // üçgenleriyle hesaplanan normaller, burunda oynayan ortak vertex'ler). Görüntüleyici yalnız kafayı çizer.
  const shared = [head.primitive.attributes.POSITION, head.primitive.attributes.NORMAL].filter((a) => a !== undefined);
  const others = (json.meshes ?? []).flatMap((mesh) => mesh.primitives).filter((p) => p !== head.primitive);
  if (others.some((p) => Object.values(p.attributes).some((a) => shared.includes(a)))) return null;
  const normal = vec3Layout(glb, head.primitive.attributes.NORMAL);
  if (head.primitive.attributes.NORMAL !== undefined && (!normal || normal.count !== position.count)) return null;
  const indices = head.primitive.indices === undefined ? undefined : readIndices(glb, input.original, head.primitive.indices);
  if (indices === null) return null;

  // Konumlar dünya çerçevesine (görüntüleyici gibi: extractHeadModel düğüm dönüşümünü geometriye işler).
  const source = new DataView(input.original);
  const { world } = head;
  const identity = world.equals(new Matrix4());
  const positions = new Float32Array(position.count * 3);
  const v = new Vector3();
  for (let i = 0; i < position.count; i++) {
    const at = position.offset + i * position.stride;
    v.set(source.getFloat32(at, true), source.getFloat32(at + 4, true), source.getFloat32(at + 8, true));
    if (!identity) v.applyMatrix4(world);
    positions[3 * i] = v.x;
    positions[3 * i + 1] = v.y;
    positions[3 * i + 2] = v.z;
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(positions, 3));
  if (indices) geometry.setIndex(new BufferAttribute(indices, 1));
  const deformer = createDeformer(geometry, { vertexMap: input.vertexMap, pivot: input.pivot });
  deformer.apply(input.values);
  const moved = deformer.displacement.some((d) => d !== 0);
  const normals = geometry.getAttribute('normal');
  if (!moved || !normals) return input.original.slice(0); // burun bulunamadı ya da araçlar bu modelde etkisiz

  // Yerel çerçeveye geri dönüş: konum M⁻¹ ile, normal Mᵀ ile (ters-devrik matrisin tersi).
  const inverse = world.clone().invert();
  const normalBack = new Matrix3().setFromMatrix4(world).transpose();
  const out = input.original.slice(0);
  const target = new DataView(out);
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < position.count; i++) {
    v.set(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]);
    if (!identity) v.applyMatrix4(inverse);
    const at = position.offset + i * position.stride;
    [v.x, v.y, v.z].forEach((value, axis) => {
      target.setFloat32(at + 4 * axis, value, true);
      const stored = Math.fround(value);
      if (stored < min[axis]) min[axis] = stored;
      if (stored > max[axis]) max[axis] = stored;
    });
    v.set(normals.getX(i), normals.getY(i), normals.getZ(i));
    // Hiçbir üçgende olmayan vertex'in normali sıfır çıkar: dosyadaki birim normal korunur.
    if (normal && (v.x !== 0 || v.y !== 0 || v.z !== 0)) {
      if (!identity) v.applyMatrix3(normalBack).normalize();
      const nat = normal.offset + i * normal.stride;
      target.setFloat32(nat, v.x, true);
      target.setFloat32(nat + 4, v.y, true);
      target.setFloat32(nat + 8, v.z, true);
    }
  }
  const accessor = json.accessors![head.primitive.attributes.POSITION];
  accessor.min = min;
  accessor.max = max;
  return withJson(out, glb.jsonLength, json);
}

/** JSON parçasını yenisiyle değiştirir (4 bayta boşlukla doldurulur); ardındaki parçalar olduğu gibi kalır. */
function withJson(buffer: ArrayBuffer, oldJsonLength: number, json: GltfJson): ArrayBuffer {
  const text = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = Math.ceil(text.length / 4) * 4;
  const rest = new Uint8Array(buffer, 20 + oldJsonLength);
  const out = new Uint8Array(20 + jsonLength + rest.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, GLB_MAGIC, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, out.length, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, CHUNK_JSON, true);
  out.fill(0x20, 20, 20 + jsonLength);
  out.set(text, 20);
  out.set(rest, 20 + jsonLength);
  return out.buffer;
}

/** Yedek yol: three.js ile yükle, kafa geometrisini düzenlenmiş olanla değiştir, GLTFExporter ile yaz. */
async function exportWithThree(input: EditedGlbInput): Promise<ArrayBuffer> {
  const [{ GLTFLoader }, { GLTFExporter }] = await Promise.all([
    import('three/examples/jsm/loaders/GLTFLoader.js'),
    import('three/examples/jsm/exporters/GLTFExporter.js'),
  ]);
  const gltf = await new GLTFLoader().parseAsync(input.original.slice(0), '');
  const head = findHeadMesh(gltf.scene);
  const model = extractHeadModel(gltf.scene);
  if (!head || !model) throw new Error('GLB içinde mesh yok');
  createDeformer(model.geometry, { vertexMap: input.vertexMap, pivot: input.pivot }).apply(input.values);
  const geometry = model.geometry;
  geometry.userData = {}; // motorun taban kopyası dosyaya (extras) yazılmasın
  if (!head.matrixWorld.equals(new Matrix4())) geometry.applyMatrix4(head.matrixWorld.clone().invert());
  head.geometry.dispose();
  head.geometry = geometry;
  const result = await new GLTFExporter().parseAsync(gltf.scene, { binary: true });
  if (!(result instanceof ArrayBuffer)) throw new Error('GLTFExporter ikili çıktı vermedi');
  return result;
}

/**
 * Düzenlenmiş modeli GLB olarak verir (type: model/gltf-binary). Değerler hiçbir aracı oynatmıyorsa orijinalin
 * aynısıdır. Hata olursa reject eder (GLB değil, bozuk ya da yeniden yazılamadı); senkron atmaz.
 * FLAME şablonunda (5023 vertex, yerinde yol) ölçülen süre 10–30 ms.
 */
export async function buildEditedGlb(input: EditedGlbInput): Promise<Blob> {
  const glb = parseGlb(input.original);
  if (!hasEdits(input.values)) return new Blob([input.original.slice(0)], { type: GLB_MIME });
  const patched = patchInPlace(glb, input);
  return new Blob([patched ?? (await exportWithThree(input))], { type: GLB_MIME });
}
