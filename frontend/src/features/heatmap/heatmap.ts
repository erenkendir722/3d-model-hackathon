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
import { sourceNormals } from '../deform/sourceMesh';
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

/**
 * Geri çağrıyı yalnız değer değişince çağıran sarmalayıcı (HeadViewer `onHeatmapMax`): aynı değer art arda
 * bildirilmez (kaydırıcı en büyük sapmayı değiştirmeyen bir aracı oynatınca çağrı yok). İlk değer her zaman
 * bildirilir. Karşılaştırma Object.is ile: null → null bildirilmez, sayı → null bildirilir.
 */
export function changeReporter<T>(report: ((value: T) => void) | undefined): (value: T) => void {
  let last: { value: T } | null = null;
  return (value) => {
    if (!report || (last !== null && Object.is(last.value, value))) return;
    last = { value };
    report(value);
  };
}
