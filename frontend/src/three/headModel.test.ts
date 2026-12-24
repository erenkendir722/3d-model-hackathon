import { describe, expect, it } from 'vitest';
import {
  BoxGeometry,
  BufferAttribute,
  BufferGeometry,
  Color,
  DoubleSide,
  Group,
  Mesh,
  MeshStandardMaterial,
  Texture,
  Vector3,
} from 'three';
import {
  CLAY_COLOR,
  computeSeamlessNormals,
  createHeadMaterial,
  extractExtraMeshes,
  extractHeadModel,
  pivotCenter,
  weldGroups,
  type HeadModel,
} from './headModel';

/** Çatı: sırtı ortak iki üçgen. Sırttaki vertex'ler UV dikişindeki gibi kopyalanmış (indekssiz). */
function seamRoof(): BufferGeometry {
  const ridgeLow = [0, 0, 1];
  const ridgeHigh = [0, 1, 1];
  const left = [-1, 0, 0];
  const right = [1, 0, 0];
  const positions = [...ridgeLow, ...ridgeHigh, ...left, ...ridgeLow, ...right, ...ridgeHigh];
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(new Float32Array(positions), 3));
  return geometry;
}

function normalAt(geometry: BufferGeometry, i: number): Vector3 {
  return new Vector3().fromBufferAttribute(geometry.getAttribute('normal'), i);
}

function model(overrides: Partial<HeadModel>): HeadModel {
  return { geometry: new BufferGeometry(), map: null, hasVertexColors: false, hasVertexAlpha: false, ...overrides };
}

describe('dikişsiz normaller', () => {
  it('aynı konumdaki kopyalar aynı gruba düşer', () => {
    const { groupOf, groupCount } = weldGroups(seamRoof().getAttribute('position'));
    expect(groupCount).toBe(4);
    expect(groupOf[0]).toBe(groupOf[3]);
    expect(groupOf[1]).toBe(groupOf[5]);
    expect(groupOf[2]).not.toBe(groupOf[4]);
  });

  it('dikişteki kopyalar ortak normal alır (three.js computeVertexNormals almaz)', () => {
    const naive = seamRoof();
    naive.computeVertexNormals();
    expect(normalAt(naive, 0).distanceTo(normalAt(naive, 3))).toBeGreaterThan(1);

    const geometry = seamRoof();
    computeSeamlessNormals(geometry);
    const ridge = normalAt(geometry, 0);
    expect(ridge.distanceTo(new Vector3(0, 0, 1))).toBeCloseTo(0, 6);
    expect(normalAt(geometry, 3).distanceTo(ridge)).toBeCloseTo(0, 6);
    expect(normalAt(geometry, 5).distanceTo(normalAt(geometry, 1))).toBeCloseTo(0, 6);
    // Dikişte olmayan köşe yalnız kendi üçgeninin normalini alır.
    expect(normalAt(geometry, 2).distanceTo(new Vector3(-1, 0, 1).normalize())).toBeCloseTo(0, 6);
  });

  it('indeksli geometride normaller birim uzunlukta ve dışa bakar', () => {
    const box = new BoxGeometry(1, 1, 1);
    computeSeamlessNormals(box);
    const position = box.getAttribute('position');
    for (let i = 0; i < position.count; i++) {
      const n = normalAt(box, i);
      expect(n.length()).toBeCloseTo(1, 6);
      expect(n.dot(new Vector3().fromBufferAttribute(position, i))).toBeGreaterThan(0);
    }
  });
});

describe('kafa mesh\'i çıkarma', () => {
  it('en büyük mesh\'i seçer, düğüm dönüşümünü işler, asıl GLB\'ye dokunmaz', () => {
    const root = new Group();
    const small = new Mesh(new BoxGeometry(0.01, 0.01, 0.01));
    const head = new Mesh(new BoxGeometry(0.2, 0.2, 0.2, 4, 4, 4));
    head.position.set(0, 0.05, 0);
    const parent = new Group();
    parent.position.set(0.01, 0, 0);
    parent.add(head);
    root.add(small, parent);

    const result = extractHeadModel(root);
    expect(result).not.toBeNull();
    const geometry = result!.geometry;
    expect(geometry.getAttribute('position').count).toBe(head.geometry.getAttribute('position').count);
    // Konumlar Float32Array'de: 1 µm (6 basamak) tolerans, mm hassasiyetinin çok altında.
    geometry.computeBoundingBox();
    const center = geometry.boundingBox!.getCenter(new Vector3());
    expect(center.x).toBeCloseTo(0.01, 6);
    expect(center.y).toBeCloseTo(0.05, 6);
    expect(center.z).toBeCloseTo(0, 6);

    head.geometry.computeBoundingBox();
    expect(head.geometry.boundingBox!.getCenter(new Vector3()).length()).toBeCloseTo(0, 6);
  });

  it('dokuyu ve vertex rengini bulur', () => {
    const texture = new Texture();
    const geometry = new BoxGeometry();
    const position = geometry.getAttribute('position');
    geometry.setAttribute('color', new BufferAttribute(new Float32Array(position.count * 3), 3));
    const result = extractHeadModel(new Mesh(geometry, new MeshStandardMaterial({ map: texture })));
    expect(result?.map).toBe(texture);
    expect(result?.hasVertexColors).toBe(true);
  });

  it('mesh yoksa null döner', () => {
    expect(extractHeadModel(new Group())).toBeNull();
    expect(extractExtraMeshes(new Group())).toEqual([]);
  });

  it('kafayı düğüm adıyla seçer: saç daha çok vertex\'li olsa da (Faz 2.8)', () => {
    const root = new Group();
    const head = new Mesh(new BoxGeometry(0.2, 0.2, 0.2, 2, 2, 2));
    head.name = 'head';
    const hairGeometry = new BoxGeometry(0.22, 0.22, 0.22, 8, 8, 8);
    const colors = new Float32Array(hairGeometry.getAttribute('position').count * 3).fill(0.1);
    hairGeometry.setAttribute('color', new BufferAttribute(colors, 3));
    const hair = new Mesh(hairGeometry);
    hair.name = 'hair';
    hair.position.set(0, 0.02, 0);
    root.add(hair, head);
    expect(hairGeometry.getAttribute('position').count).toBeGreaterThan(head.geometry.getAttribute('position').count);

    const result = extractHeadModel(root);
    expect(result?.geometry.getAttribute('position').count).toBe(head.geometry.getAttribute('position').count);
    const extras = extractExtraMeshes(root);
    expect(extras.map((e) => e.name)).toEqual(['hair']);
    expect(extras[0].hasVertexColors).toBe(true);
    // Düğüm dönüşümü kopyaya işlenir; asıl geometri değişmez.
    extras[0].geometry.computeBoundingBox();
    expect(extras[0].geometry.boundingBox!.getCenter(new Vector3()).y).toBeCloseTo(0.02, 6);
    hairGeometry.computeBoundingBox();
    expect(hairGeometry.boundingBox!.getCenter(new Vector3()).y).toBeCloseTo(0, 6);
    expect(createHeadMaterial(extras[0], 'texture').vertexColors).toBe(true);
    expect(createHeadMaterial(extras[0], 'texture').transparent).toBe(false);
  });

  it('dokulu saçın iki mesh\'i de alınır: opak bölüm ve dört bileşenli renkle saydamlaşan kenar', () => {
    const root = new Group();
    const head = new Mesh(new BoxGeometry(0.2, 0.2, 0.2));
    head.name = 'head';
    const hair = new Group(); // GLTFLoader: iki primitive'li düğüm gruptur
    hair.name = 'hair';
    const map = new Texture();
    const edgeGeometry = new BoxGeometry(0.22, 0.22, 0.22);
    const rgba = new Uint8Array(edgeGeometry.getAttribute('position').count * 4).fill(255);
    edgeGeometry.setAttribute('color', new BufferAttribute(rgba, 4, true));
    hair.add(
      new Mesh(new BoxGeometry(0.21, 0.21, 0.21), new MeshStandardMaterial({ map })),
      new Mesh(edgeGeometry, new MeshStandardMaterial({ map, transparent: true })),
    );
    root.add(hair, head);

    const extras = extractExtraMeshes(root);
    expect(extras.map((e) => [e.hasVertexColors, e.hasVertexAlpha])).toEqual([
      [false, false],
      [true, true],
    ]);
    const [solid, edge] = extras.map((e) => createHeadMaterial(e, 'texture'));
    expect([solid.map, solid.transparent, solid.vertexColors]).toEqual([map, false, false]);
    expect([edge.map, edge.transparent, edge.vertexColors, edge.depthWrite]).toEqual([map, true, true, true]);
  });
});

describe('malzeme', () => {
  it('doku modu dokuyu kullanır; metal değil, çift yüzlü', () => {
    const texture = new Texture();
    const material = createHeadMaterial(model({ map: texture }), 'texture');
    expect(material.map).toBe(texture);
    expect(material.metalness).toBe(0);
    expect(material.side).toBe(DoubleSide);
  });

  it('doku yoksa vertex rengine, o da yoksa kile düşer', () => {
    const colored = createHeadMaterial(model({ hasVertexColors: true }), 'texture');
    expect(colored.vertexColors).toBe(true);
    expect(colored.map).toBeNull();

    const bare = createHeadMaterial(model({}), 'texture');
    expect(bare.map).toBeNull();
    expect(bare.vertexColors).toBe(false);
    expect(bare.color.equals(new Color(CLAY_COLOR))).toBe(true);
  });

  it('kil modu dokuyu yok sayar', () => {
    const material = createHeadMaterial(model({ map: new Texture(), hasVertexColors: true }), 'clay');
    expect(material.map).toBeNull();
    expect(material.vertexColors).toBe(false);
    expect(material.color.equals(new Color(CLAY_COLOR))).toBe(true);
  });

  it('kil modunda da saydamlaşan kenar saydam kalır', () => {
    const edge = model({ map: new Texture(), hasVertexColors: true, hasVertexAlpha: true });
    const material = createHeadMaterial(edge, 'clay');
    expect([material.map, material.transparent, material.vertexColors]).toEqual([null, true, true]);
    expect(material.color.equals(new Color(CLAY_COLOR))).toBe(true);
  });
});

describe('pivot merkezi', () => {
  it('landmark\'ların ortalamasını alır (docs/api.md örneği)', () => {
    const [x, y, z] = pivotCenter({
      nasion: [0, 0.03, 0.09],
      pronasale: [0, 0, 0.11],
      subnasale: [0, -0.015, 0.095],
    });
    expect(x).toBeCloseTo(0, 9);
    expect(y).toBeCloseTo(0.005, 9);
    expect(z).toBeCloseTo(0.295 / 3, 9);
  });

  it('bozuk girdide çökmez: geçersiz noktaları atlar, hiç yoksa orijin', () => {
    expect(pivotCenter({ a: [0, 0, 0.1], b: null, c: [1, 2], d: [Number.NaN, 0, 0], e: 'x' })).toEqual([
      0, 0, 0.1,
    ]);
    expect(pivotCenter(null)).toEqual([0, 0, 0]);
    expect(pivotCenter(undefined)).toEqual([0, 0, 0]);
    expect(pivotCenter({})).toEqual([0, 0, 0]);
  });
});
