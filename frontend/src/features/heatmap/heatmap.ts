// Fark haritası (F16): düzenlenmemiş modele göre her noktanın yer değiştirmesi, mm. Sahip: Anıl.
// Değer |sonrası − öncesi|, işareti düzenlenmemiş yüzeyin normaline göre: dışa +, içe −.
// Hareket yüzeye teğete yakınsa işaret belirsizdir; orada değer yumuşakça 0'a iner: |d|·sin(90°·cos θ).
// Örnek: uç dönerken ucun önü yüzey boyunca kayar, biçim orada değişmez. Sert işaret (±|d|) normali hızlı
// dönen kaba bir mesh'te (FLAME'in ucu) komşular arasında kırmızıdan maviye sıçrar; bu geçiş sıçramaz.
// Hesap kaynak (FLAME) vertex'lerinde yapılır, vertex_map ile dağıtılır: dikiş kopyaları aynı rengi alır.
// Harita kendi geometrisinde çizilir: konum ve normal her güncellemede asıldan kopyalanır, renk kendisinindir.
// Böylece GLB'nin kendi vertex renkleri bozulmaz ve harita kapanınca asıl geometriye hiç dokunulmamış olur.

import { BufferAttribute, BufferGeometry } from 'three';
import type { Deformer } from '../deform/deformer';
import { writeHeatmapColor } from './colorScale';

/** Motorun, fark haritasının okuduğu kısmı. */
export type DisplacementSource = Pick<Deformer, 'anchors' | 'displacement' | 'source' | 'sourceOf'>;

const M_TO_MM = 1000;

/**
 * Bir noktanın işaretli farkı (girdi ve çıktı aynı birimde): |d|·sin(90°·cos θ), θ hareketle normal arası açı.
 * θ = 0° → +|d|, 30° → +0,98|d|, 60° → +0,71|d|, 90° (teğet) → 0, 180° → −|d|. n birim vektördür.
 * cos θ'ya göre eğimi en çok π/2: normal bir kenar boyunca 30° dönse bile değer en çok ≈ 0,8|d| değişir.
 */
export function signedDifference(dx: number, dy: number, dz: number, nx: number, ny: number, nz: number): number {
  const length = Math.sqrt(dx * dx + dy * dy + dz * dz);
  if (length === 0) return 0;
  const cos = Math.max(-1, Math.min(1, (dx * nx + dy * ny + dz * nz) / length));
  return length * Math.sin((Math.PI / 2) * cos);
}

export interface Heatmap {
  /** Haritanın çizildiği geometri; görüntüleyici fark haritası açıkken bunu çizer. */
  readonly geometry: BufferGeometry;
  /** Kaynak vertex başına işaretli fark, mm (+ dışa, − içe). update() ile yenilenir. */
  readonly valuesMm: Float32Array;
  /** Son güncellemedeki en büyük |fark|, mm. */
  readonly maxAbsMm: number;
  /** Asıl geometrinin son hâlinden konumları, normalleri ve renkleri yeniler. Motorun apply'ından sonra çağrılır. */
  update(): void;
  dispose(): void;
}

/** Konum ya da normal özniteliğini düz Float32 diziye kopyalar (sıkıştırılmış ya da iç içe olabilir). */
function copyInto(attribute: BufferGeometry['attributes'][string] | undefined, target: Float32Array): void {
  if (!attribute) return;
  if (
    attribute instanceof BufferAttribute &&
    attribute.array instanceof Float32Array &&
    attribute.itemSize === 3 &&
    attribute.array.length === target.length
  ) {
    target.set(attribute.array);
    return;
  }
  const count = Math.min(attribute.count, target.length / 3);
  for (let i = 0; i < count; i++) {
    target[3 * i] = attribute.getX(i);
    target[3 * i + 1] = attribute.getY(i);
    target[3 * i + 2] = attribute.getZ(i);
  }
}

function nearestSource(source: Float64Array, [x, y, z]: readonly number[]): number {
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
 * gizlediği için bu denetim olmadan haritanın işareti sessizce terslenirdi.
 */
function sourceNormals(geometry: BufferGeometry, deformer: DisplacementSource): Float64Array {
  const { source, sourceOf } = deformer;
  const normals = new Float64Array(source.length);
  const index = geometry.getIndex();
  const triangles = Math.floor((index ? index.count : sourceOf.length) / 3);
  for (let t = 0; t < triangles; t++) {
    const a = 3 * sourceOf[index ? index.getX(3 * t) : 3 * t];
    const b = 3 * sourceOf[index ? index.getX(3 * t + 1) : 3 * t + 1];
    const c = 3 * sourceOf[index ? index.getX(3 * t + 2) : 3 * t + 2];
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
  }
  for (let o = 0; o < normals.length; o += 3) {
    const length = Math.hypot(normals[o], normals[o + 1], normals[o + 2]);
    if (length > 0) {
      normals[o] /= length;
      normals[o + 1] /= length;
      normals[o + 2] /= length;
    }
  }

  const anchors = deformer.anchors;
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

/**
 * Fark haritasını kurar. deformer null ise (burun bulunamadı) her yer nötr görünür. Kurulum ~1 ms;
 * update() asıl geometri kadar vertex için ~0,2 ms.
 */
export function createHeatmap(geometry: BufferGeometry, deformer: DisplacementSource | null): Heatmap {
  const count = geometry.getAttribute('position').count;
  const positions = new Float32Array(count * 3);
  const normals = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const heat = new BufferGeometry();
  const index = geometry.getIndex();
  if (index) heat.setIndex(new BufferAttribute(index.array.slice(), 1));
  const positionAttribute = new BufferAttribute(positions, 3);
  const normalAttribute = new BufferAttribute(normals, 3);
  const colorAttribute = new BufferAttribute(colors, 3);
  heat.setAttribute('position', positionAttribute);
  heat.setAttribute('normal', normalAttribute);
  heat.setAttribute('color', colorAttribute);

  const usable = deformer && deformer.sourceOf.length === count ? deformer : null;
  const baseNormals = usable ? sourceNormals(geometry, usable) : null;
  const valuesMm = new Float32Array(usable ? usable.source.length / 3 : 0);
  let maxAbsMm = 0;

  const heatmap: Heatmap = {
    geometry: heat,
    valuesMm,
    get maxAbsMm() {
      return maxAbsMm;
    },
    update() {
      copyInto(geometry.getAttribute('position'), positions);
      copyInto(geometry.getAttribute('normal'), normals);
      maxAbsMm = 0;
      if (usable && baseNormals) {
        const d = usable.displacement;
        for (let s = 0; s < valuesMm.length; s++) {
          const o = 3 * s;
          const value =
            signedDifference(d[o], d[o + 1], d[o + 2], baseNormals[o], baseNormals[o + 1], baseNormals[o + 2]) *
            M_TO_MM;
          valuesMm[s] = value;
          if (Math.abs(value) > maxAbsMm) maxAbsMm = Math.abs(value);
        }
        const { sourceOf } = usable;
        for (let i = 0; i < count; i++) writeHeatmapColor(valuesMm[sourceOf[i]], colors, 3 * i);
      } else {
        for (let i = 0; i < count; i++) writeHeatmapColor(0, colors, 3 * i);
      }
      positionAttribute.needsUpdate = true;
      normalAttribute.needsUpdate = true;
      colorAttribute.needsUpdate = true;
      heat.boundingSphere = null; // three.js gerekince yeniden hesaplar
      heat.boundingBox = null;
    },
    dispose() {
      heat.dispose();
    },
  };
  heatmap.update();
  return heatmap;
}
