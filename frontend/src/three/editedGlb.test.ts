import { describe, expect, it } from 'vitest';
import { Matrix3, Matrix4, Quaternion, Vector3, type BufferAttribute } from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { createSyntheticFace } from '../dev/syntheticFace';
import { createDeformer, type ToolValueInput } from '../features/deform/deformer';
import { buildEditedGlb, GLB_MIME } from './editedGlb';
import { findHeadMesh } from './headModel';

const VALUES: ToolValueInput = { nose_length: 3, tip_rotation: 8, alar_flare: -1.5, dorsal_hump: 1 };
const FACE = { spacingMm: 2, seamXmm: 4 } as const;

interface GlbOptions {
  /** Düğümün dönüşümü: GLB'deki konumlar yerel (M⁻¹ · dünya), görüntüleyici M ile dünyaya taşır. */
  matrix?: Matrix4;
  /** Konum ve normal tek bufferView'da, 24 bayt adımlı. */
  interleave?: boolean;
  extensionsUsed?: string[];
  /** Aynı konum/normal erişimcilerini kullanan ikinci bir primitive (ilk 30 üçgen, ayrı indeks). */
  secondPrimitive?: boolean;
  /** Sahnede kafadan önce, kafadan çok vertex'li `hair` düğümü (Faz 2.8; kendi konum ve indeks erişimcileri). */
  hair?: boolean;
}

/** Sentetik yüzden bir GLB: konum, normal, UV, indeks ve hiçbir yerden başvurulmayan 64 baytlık ek veri. */
function makeGlb(options: GlbOptions = {}) {
  const face = createSyntheticFace(FACE);
  const world = face.geometry.getAttribute('position') as BufferAttribute;
  const worldNormal = face.geometry.getAttribute('normal') as BufferAttribute;
  const count = world.count;
  const inverse = options.matrix?.clone().invert();
  const toLocalNormal = options.matrix ? new Matrix3().setFromMatrix4(options.matrix).transpose() : null;
  const positions = new Float32Array(count * 3);
  const normals = new Float32Array(count * 3);
  const v = new Vector3();
  for (let i = 0; i < count; i++) {
    v.fromBufferAttribute(world, i);
    if (inverse) v.applyMatrix4(inverse);
    positions.set([v.x, v.y, v.z], 3 * i);
    v.fromBufferAttribute(worldNormal, i);
    if (toLocalNormal) v.applyMatrix3(toLocalNormal).normalize();
    normals.set([v.x, v.y, v.z], 3 * i);
  }
  const uvs = Float32Array.from({ length: count * 2 }, (_, k) => (k % 997) / 997);
  const indices = Uint32Array.from(face.geometry.getIndex()!.array);
  const extra = Uint8Array.from({ length: 64 }, (_, k) => (k * 37) % 251);

  const parts: Uint8Array[] = [];
  let offset = 0;
  const views: { byteOffset: number; byteLength: number; byteStride?: number }[] = [];
  const push = (bytes: Uint8Array, byteStride?: number) => {
    views.push({ byteOffset: offset, byteLength: bytes.length, ...(byteStride ? { byteStride } : {}) });
    parts.push(bytes);
    offset += bytes.length;
    const pad = (4 - (offset % 4)) % 4;
    if (pad) {
      parts.push(new Uint8Array(pad));
      offset += pad;
    }
    return views.length - 1;
  };
  let positionView: number;
  let normalView: number;
  let normalOffset = 0;
  if (options.interleave) {
    const mixed = new Float32Array(count * 6);
    for (let i = 0; i < count; i++) {
      mixed.set(positions.subarray(3 * i, 3 * i + 3), 6 * i);
      mixed.set(normals.subarray(3 * i, 3 * i + 3), 6 * i + 3);
    }
    positionView = normalView = push(new Uint8Array(mixed.buffer), 24);
    normalOffset = 12;
  } else {
    positionView = push(new Uint8Array(positions.buffer));
    normalView = push(new Uint8Array(normals.buffer));
  }
  const uvView = push(new Uint8Array(uvs.buffer));
  const indexView = push(new Uint8Array(indices.buffer));
  const extraView = push(extra);
  const secondIndices = indices.slice(0, 90);
  const secondView = options.secondPrimitive ? push(new Uint8Array(secondIndices.buffer)) : -1;
  const hairPositions = Float32Array.from({ length: count * 6 }, (_, k) => 0.1 + ((k * 7919) % 1000) / 10000);
  const hairIndices = Uint32Array.from({ length: 3 * count }, (_, k) => k % (2 * count));
  const hairView = options.hair ? push(new Uint8Array(hairPositions.buffer)) : -1;
  const hairIndexView = options.hair ? push(new Uint8Array(hairIndices.buffer)) : -1;
  const min = [0, 1, 2].map((a) => Math.min(...positions.filter((_, k) => k % 3 === a)));
  const max = [0, 1, 2].map((a) => Math.max(...positions.filter((_, k) => k % 3 === a)));
  const json = {
    asset: { version: '2.0' },
    ...(options.extensionsUsed ? { extensionsUsed: options.extensionsUsed } : {}),
    scene: 0,
    scenes: [{ nodes: options.hair ? [1, 0] : [0] }],
    nodes: [
      { mesh: 0, name: 'head', ...(options.matrix ? { matrix: options.matrix.toArray() } : {}) },
      ...(options.hair ? [{ mesh: 1, name: 'hair' }] : []),
    ],
    meshes: [
      {
        primitives: [
          { attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, mode: 4 },
          ...(options.secondPrimitive ? [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 4, mode: 4 }] : []),
        ],
      },
      ...(options.hair ? [{ primitives: [{ attributes: { POSITION: 4 }, indices: 5, mode: 4 }] }] : []),
    ],
    accessors: [
      { bufferView: positionView, componentType: 5126, count, type: 'VEC3', min, max },
      { bufferView: normalView, byteOffset: normalOffset, componentType: 5126, count, type: 'VEC3' },
      { bufferView: uvView, componentType: 5126, count, type: 'VEC2' },
      { bufferView: indexView, componentType: 5125, count: indices.length, type: 'SCALAR' },
      ...(options.secondPrimitive
        ? [{ bufferView: secondView, componentType: 5125, count: secondIndices.length, type: 'SCALAR' }]
        : []),
      ...(options.hair
        ? [
            { bufferView: hairView, componentType: 5126, count: 2 * count, type: 'VEC3' },
            { bufferView: hairIndexView, componentType: 5125, count: hairIndices.length, type: 'SCALAR' },
          ]
        : []),
    ],
    bufferViews: views.map((view) => ({ buffer: 0, ...view })),
    buffers: [{ byteLength: offset }],
    extras: { extraView },
  };
  const bin = new Uint8Array(offset);
  let at = 0;
  for (const part of parts) {
    bin.set(part, at);
    at += part.length;
  }
  return { buffer: glbOf(json, bin), face, extraView, uvView, indexView, hairView, json };
}

function glbOf(json: object, bin: Uint8Array): ArrayBuffer {
  const text = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = Math.ceil(text.length / 4) * 4;
  const out = new Uint8Array(28 + jsonLength + bin.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, out.length, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  out.fill(0x20, 20, 20 + jsonLength);
  out.set(text, 20);
  view.setUint32(20 + jsonLength, bin.length, true);
  view.setUint32(24 + jsonLength, 0x004e4942, true);
  out.set(bin, 28 + jsonLength);
  return out.buffer;
}

interface Parsed {
  json: {
    accessors: { bufferView: number; byteOffset?: number; count: number; min?: number[]; max?: number[] }[];
    bufferViews: { byteOffset: number; byteLength: number; byteStride?: number }[];
  };
  binStart: number;
  data: DataView;
  bytes: Uint8Array;
}

function parse(buffer: ArrayBuffer): Parsed {
  const data = new DataView(buffer);
  const jsonLength = data.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, jsonLength)));
  return { json, binStart: 28 + jsonLength, data, bytes: new Uint8Array(buffer) };
}

function readVec3(p: Parsed, accessorIndex: number): Float32Array {
  const accessor = p.json.accessors[accessorIndex];
  const view = p.json.bufferViews[accessor.bufferView];
  const stride = view.byteStride ?? 12;
  const start = p.binStart + view.byteOffset + (accessor.byteOffset ?? 0);
  const out = new Float32Array(accessor.count * 3);
  for (let i = 0; i < accessor.count; i++) {
    for (let a = 0; a < 3; a++) out[3 * i + a] = p.data.getFloat32(start + i * stride + 4 * a, true);
  }
  return out;
}

function viewBytes(p: Parsed, viewIndex: number): Uint8Array {
  const view = p.json.bufferViews[viewIndex];
  return p.bytes.slice(p.binStart + view.byteOffset, p.binStart + view.byteOffset + view.byteLength);
}

/** Görüntüleyicideki sonuç: aynı sentetik yüzde motor doğrudan uygulanır (dünya çerçevesi). */
function reference(values: ToolValueInput) {
  const face = createSyntheticFace(FACE);
  createDeformer(face.geometry, { vertexMap: face.vertexMap, pivot: face.anchors }).apply(values);
  return {
    positions: face.geometry.getAttribute('position').array as Float32Array,
    normals: face.geometry.getAttribute('normal').array as Float32Array,
  };
}

const maxDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let worst = 0;
  for (let k = 0; k < a.length; k++) worst = Math.max(worst, Math.abs(a[k] - b[k]));
  return worst;
};

async function edited(glb: ReturnType<typeof makeGlb>, values: ToolValueInput) {
  const { face } = glb;
  const blob = await buildEditedGlb({ original: glb.buffer, values, vertexMap: face.vertexMap, pivot: { ...face.anchors } });
  expect(blob.type).toBe(GLB_MIME);
  return blob.arrayBuffer();
}

describe('düzenlenmiş GLB (yerinde)', () => {
  it('değerler bir aracı oynatmıyorsa orijinalin bayt bayt aynısı', async () => {
    const glb = makeGlb();
    for (const values of [{}, { nose_length: 0 }, { radix: Number.NaN }]) {
      expect(new Uint8Array(await edited(glb, values))).toEqual(new Uint8Array(glb.buffer));
    }
  });

  it('konumlar ve normaller görüntüleyicideki motorla aynı; UV, indeksler ve ek veri bayt bayt korunur', async () => {
    const glb = makeGlb();
    const before = parse(glb.buffer);
    const after = parse(await edited(glb, VALUES));
    const expected = reference(VALUES);
    expect(maxDiff(readVec3(after, 0), expected.positions)).toBe(0);
    expect(maxDiff(readVec3(after, 1), expected.normals)).toBe(0);
    expect(maxDiff(readVec3(after, 0), readVec3(before, 0))).toBeGreaterThan(0.001); // gerçekten değişti (≈1.9 mm)
    for (const view of [glb.uvView, glb.indexView, glb.extraView]) expect(viewBytes(after, view)).toEqual(viewBytes(before, view));
  });

  it('saç düğümü kafadan çok vertex\'li olsa da kafa adıyla bulunur; saç baytları korunur (Faz 2.8)', async () => {
    const glb = makeGlb({ hair: true });
    const out = parse(await edited(glb, VALUES));
    expect(maxDiff(readVec3(out, 0), reference(VALUES).positions)).toBeLessThan(1e-6);
    expect(viewBytes(out, glb.hairView)).toEqual(viewBytes(parse(glb.buffer), glb.hairView));
  });

  it('konumların min/max değerleri yeni sınırlar', async () => {
    const after = parse(await edited(makeGlb(), VALUES));
    const positions = readVec3(after, 0);
    for (let a = 0; a < 3; a++) {
      const axis = positions.filter((_, k) => k % 3 === a);
      expect(after.json.accessors[0].min![a]).toBe(Math.min(...axis));
      expect(after.json.accessors[0].max![a]).toBe(Math.max(...axis));
    }
  });

  it('düğüm dönüşümlü GLB: dünyada deforme edilir, yerel çerçeveye geri yazılır', async () => {
    const matrix = new Matrix4().compose(
      new Vector3(0.01, 0.02, -0.03),
      new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), Math.PI / 6),
      new Vector3(2, 2, 2),
    );
    const after = parse(await edited(makeGlb({ matrix }), VALUES));
    const expected = reference(VALUES);
    const positions = readVec3(after, 0);
    const normals = readVec3(after, 1);
    const toWorldNormal = new Matrix3().setFromMatrix4(matrix).invert().transpose();
    const v = new Vector3();
    let worstPosition = 0;
    let worstNormal = 0;
    for (let i = 0; i < positions.length / 3; i++) {
      v.fromArray(positions, 3 * i).applyMatrix4(matrix);
      worstPosition = Math.max(worstPosition, maxDiff(v.toArray(), expected.positions.subarray(3 * i, 3 * i + 3)));
      v.fromArray(normals, 3 * i).applyMatrix3(toWorldNormal).normalize();
      worstNormal = Math.max(worstNormal, maxDiff(v.toArray(), expected.normals.subarray(3 * i, 3 * i + 3)));
    }
    expect(worstPosition).toBeLessThan(1e-6); // 1 µm (Float32 gidiş-dönüş)
    expect(worstNormal).toBeLessThan(1e-5);
  });

  it('konum ve normal iç içe (24 bayt adım) olsa da yalnız kendi baytları yazılır', async () => {
    const glb = makeGlb({ interleave: true });
    const after = parse(await edited(glb, VALUES));
    const expected = reference(VALUES);
    expect(maxDiff(readVec3(after, 0), expected.positions)).toBe(0);
    expect(maxDiff(readVec3(after, 1), expected.normals)).toBe(0);
  });

  it('burun noktaları bozuksa (çerçeve kurulamaz) orijinal aynen döner', async () => {
    const glb = makeGlb();
    const point = [0, 0, 0.1];
    const blob = await buildEditedGlb({ original: glb.buffer, values: VALUES, vertexMap: glb.face.vertexMap, pivot: { nasion: point, pronasale: point, subnasale: point } });
    expect(new Uint8Array(await blob.arrayBuffer())).toEqual(new Uint8Array(glb.buffer));
  });

  it('GLB değilse reject eder, senkron atmaz', async () => {
    const promise = buildEditedGlb({ original: new Uint8Array(64).buffer, values: VALUES, vertexMap: null, pivot: null });
    await expect(promise).rejects.toThrow('GLB değil');
  });
});

/** Node'da FileReader yok (GLTFExporter ikili çıktıyı onunla okur); tarayıcıda vardır. Test süresince eklenir. */
async function withFileReader<T>(run: () => Promise<T>): Promise<T> {
  const g = globalThis as { FileReader?: unknown };
  const had = g.FileReader;
  g.FileReader ??= class {
    result: ArrayBuffer | null = null;
    onloadend: (() => void) | null = null;
    readAsArrayBuffer(blob: Blob) {
      void blob.arrayBuffer().then((buffer) => {
        this.result = buffer;
        this.onloadend?.();
      });
    }
  };
  try {
    return await run();
  } finally {
    if (had === undefined) delete g.FileReader;
  }
}

/** Çıktıyı yazan araç (asset.generator): yerinde yolda orijinalinki kalır, yedek yolda GLTFExporter yazar. */
function generatorOf(buffer: ArrayBuffer): string {
  const length = new DataView(buffer).getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, length))) as { asset?: { generator?: string } };
  return json.asset?.generator ?? '';
}

describe('düzenlenmiş GLB (yedek yol: GLTFExporter)', () => {
  it('yerinde yolda dosyayı yazan araç değişmez', async () => {
    expect(generatorOf(await edited(makeGlb(), VALUES))).not.toContain('GLTFExporter');
  });

  it('sıkıştırma uzantısı varsa three.js ile yeniden yazılır; geometri görüntüleyicidekiyle aynı', async () => {
    await withFileReader(async () => {
      const glb = makeGlb({ extensionsUsed: ['KHR_mesh_quantization'] });
      const out = await edited(glb, VALUES);
      expect(generatorOf(out)).toContain('GLTFExporter'); // yedek yol gerçekten çalıştı
      const gltf = await new GLTFLoader().parseAsync(out, '');
      const head = findHeadMesh(gltf.scene)!;
      const positions = head.geometry.getAttribute('position').array as Float32Array;
      expect(maxDiff(positions, reference(VALUES).positions)).toBeLessThan(1e-9);
      expect(head.geometry.getAttribute('uv')).toBeDefined();
    });
  });

  it('konum/normal erişimcisini başka bir primitive de kullanıyorsa yerinde yazılmaz (öteki bozulmasın)', async () => {
    await withFileReader(async () => {
      const out = await edited(makeGlb({ secondPrimitive: true }), VALUES);
      expect(generatorOf(out)).toContain('GLTFExporter');
      const gltf = await new GLTFLoader().parseAsync(out, '');
      const head = findHeadMesh(gltf.scene)!;
      const positions = head.geometry.getAttribute('position').array as Float32Array;
      expect(maxDiff(positions, reference(VALUES).positions)).toBeLessThan(1e-9);
    });
  });
});
