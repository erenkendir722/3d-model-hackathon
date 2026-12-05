// Kaynak (FLAME) mesh'inin yüzey bilgileri: normal, komşuluk, eğrilik. Sahip: Anıl.
// Motorun kaynak vertex'leri üzerinde çalışır (deformer.source, deformer.sourceOf): UV dikişindeki kopyalar tek
// vertex sayılır. Fark haritası (işaret) ve ölçümler (kanat kıvrımı, kanat tepesi) bunları kullanır.

import type { BufferGeometry } from 'three';
import type { Deformer } from './deformer';

/** Motorun, yüzey hesaplarının okuduğu kısmı. */
export type SourceMesh = Pick<Deformer, 'anchors' | 'source' | 'sourceOf'>;

function forEachTriangle(geometry: BufferGeometry, sourceOf: Uint32Array, visit: (a: number, b: number, c: number) => void) {
  const index = geometry.getIndex();
  const triangles = Math.floor((index ? index.count : sourceOf.length) / 3);
  for (let t = 0; t < triangles; t++) {
    visit(
      sourceOf[index ? index.getX(3 * t) : 3 * t],
      sourceOf[index ? index.getX(3 * t + 1) : 3 * t + 1],
      sourceOf[index ? index.getX(3 * t + 2) : 3 * t + 2],
    );
  }
}

/** Noktaya en yakın kaynak vertex'i. Motorun noktaları bir GLB vertex'ine oturtulduğundan sonuç tam o vertex'tir. */
export function nearestSource(source: Float64Array, [x, y, z]: readonly number[]): number {
  let best = 0;
  let bestDistance = Infinity;
  for (let s = 0; s < source.length / 3; s++) {
    const d = (source[3 * s] - x) ** 2 + (source[3 * s + 1] - y) ** 2 + (source[3 * s + 2] - z) ** 2;
    if (d < bestDistance) {
      bestDistance = d;
      best = s;
    }
  }
  return best;
}

/**
 * Düzenlenmemiş yüzeyin kaynak vertex normalleri (alanla ağırlıklı, birim). Dışa bakar: üçgen sarımı ters
 * bir GLB'de burun ucundaki normal içe döner; o zaman hepsi çevrilir. Çift yüzlü malzeme ters sarımı ışıkta
 * gizlediği için bu denetim olmadan "dışa/içe" sessizce terslenirdi.
 */
export function sourceNormals(geometry: BufferGeometry, mesh: SourceMesh): Float64Array {
  const { source, sourceOf } = mesh;
  const normals = new Float64Array(source.length);
  forEachTriangle(geometry, sourceOf, (sa, sb, sc) => {
    const a = 3 * sa;
    const b = 3 * sb;
    const c = 3 * sc;
    const ux = source[b] - source[a];
    const uy = source[b + 1] - source[a + 1];
    const uz = source[b + 2] - source[a + 2];
    const vx = source[c] - source[a];
    const vy = source[c + 1] - source[a + 1];
    const vz = source[c + 2] - source[a + 2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    for (const o of [a, b, c]) {
      normals[o] += nx;
      normals[o + 1] += ny;
      normals[o + 2] += nz;
    }
  });
  for (let o = 0; o < normals.length; o += 3) {
    const length = Math.hypot(normals[o], normals[o + 1], normals[o + 2]);
    if (length > 0) {
      normals[o] /= length;
      normals[o + 1] /= length;
      normals[o + 2] /= length;
    }
  }

  const anchors = mesh.anchors;
  if (anchors) {
    const { nasion: n, pronasale: p, subnasale: s } = anchors;
    const tip = 3 * nearestSource(source, p);
    const outward =
      (p[0] - (n[0] + s[0]) / 2) * normals[tip] +
      (p[1] - (n[1] + s[1]) / 2) * normals[tip + 1] +
      (p[2] - (n[2] + s[2]) / 2) * normals[tip + 2];
    if (outward < 0) for (let o = 0; o < normals.length; o++) normals[o] = -normals[o];
  }
  return normals;
}

/** Kaynak vertex komşulukları (kenar paylaşanlar), CSR biçiminde: neighbors[offsets[s] .. offsets[s + 1]). */
export interface SourceNeighbors {
  offsets: Uint32Array;
  neighbors: Uint32Array;
}

export function sourceNeighbors(geometry: BufferGeometry, mesh: SourceMesh): SourceNeighbors {
  const count = mesh.source.length / 3;
  const sets: Set<number>[] = Array.from({ length: count }, () => new Set<number>());
  forEachTriangle(geometry, mesh.sourceOf, (a, b, c) => {
    sets[a].add(b).add(c);
    sets[b].add(a).add(c);
    sets[c].add(a).add(b);
  });
  const offsets = new Uint32Array(count + 1);
  for (let s = 0; s < count; s++) {
    sets[s].delete(s); // dejenere üçgen
    offsets[s + 1] = offsets[s] + sets[s].size;
  }
  const neighbors = new Uint32Array(offsets[count]);
  for (let s = 0; s < count; s++) neighbors.set([...sets[s]], offsets[s]);
  return { offsets, neighbors };
}

/**
 * Vertex başına içbükeylik (m): komşu ortalamasının vertex'e göre normal yönündeki uzaklığı.
 * + = çukur (oluk, kıvrım), − = tümsek. Kanat kıvrımı en çukur, kanat tepesi en tümsek noktadır.
 */
export function sourceConcavity(mesh: SourceMesh, normals: Float64Array, adjacency: SourceNeighbors): Float64Array {
  const { source } = mesh;
  const { offsets, neighbors } = adjacency;
  const count = source.length / 3;
  const concavity = new Float64Array(count);
  for (let s = 0; s < count; s++) {
    const from = offsets[s];
    const to = offsets[s + 1];
    if (to === from) continue;
    let mx = 0;
    let my = 0;
    let mz = 0;
    for (let k = from; k < to; k++) {
      const o = 3 * neighbors[k];
      mx += source[o];
      my += source[o + 1];
      mz += source[o + 2];
    }
    const n = to - from;
    const o = 3 * s;
    concavity[s] =
      (mx / n - source[o]) * normals[o] + (my / n - source[o + 1]) * normals[o + 1] + (mz / n - source[o + 2]) * normals[o + 2];
  }
  return concavity;
}
