// Katlanma koruması (F6). Sahip: Anıl.
// Her araç tek başına katlanmaz (fields.ts: düşüş ≥ 2,3 × hareket), ama birkaç araç uç değerde aynı bölgede
// toplanınca eğimler toplanır ve üçgenler ters dönebilir (karanlık lekeler, iç içe geçen yüzey). Toplam yer
// değiştirmede izdüşüm alanı ilk hâlinin MIN_AREA_RATIO'sunun altına inen üçgen varsa, yer değiştirme
// yalnız o çevrede komşu ortalamasıyla yumuşatılır; sorun sürerse bölge halka halka büyütülür.
// Tek araçlar ve olağan birleşimler bu sınıra yaklaşmaz: onlarda hiçbir şey değişmez (birim tamlığı korunur).

/** Üçgenin izdüşüm alanı ilk alanının bu oranının altına inerse "katlanıyor" sayılır (0 = ters dönme). */
export const MIN_AREA_RATIO = 0.1;
/** En çok bu kadar tur: her tur bölgeyi bir halka büyütür ve birkaç kez yumuşatır. */
const MAX_ROUNDS = 24;
const ITERATIONS_PER_ROUND = 4;

export interface FoldGuard {
  /**
   * `displacement`ı (kaynak vertex başına xyz, m) yerinde düzeltir. Kaç tur yumuşatıldığını döndürür
   * (0 = katlanma yoktu, hiçbir şey değişmedi).
   */
  apply(displacement: Float64Array): number;
}

/**
 * @param triangles kaynak vertex üçlüleri (en az bir köşesi oynayabilen üçgenler)
 * @param movable herhangi bir aracın oynatabildiği kaynak vertex'ler; yalnız bunlar yumuşatılır
 * @param source düzenlenmemiş kaynak konumları (xyz, m)
 */
export function createFoldGuard(triangles: Uint32Array, movable: Uint8Array, source: Float64Array): FoldGuard | null {
  // İlk normaller (ham çarpım; uzunluğu 2 × alan). Alanı sıfır üçgenler atlanır.
  const kept: number[] = [];
  const rest: number[] = [];
  const restNorm2: number[] = [];
  for (let t = 0; t + 2 < triangles.length; t += 3) {
    const [nx, ny, nz] = restCross(source, triangles[t], triangles[t + 1], triangles[t + 2]);
    const norm2 = nx * nx + ny * ny + nz * nz;
    if (!(norm2 > 0)) continue;
    kept.push(triangles[t], triangles[t + 1], triangles[t + 2]);
    rest.push(nx, ny, nz);
    restNorm2.push(norm2);
  }
  if (kept.length === 0) return null;
  const tris = Uint32Array.from(kept);
  const restNormals = Float64Array.from(rest);
  const restArea2 = Float64Array.from(restNorm2);
  const { offsets, neighbors } = adjacency(tris, movable.length);
  const active = new Uint8Array(movable.length);

  const badTriangles = (displacement: Float64Array): number[] => {
    const bad: number[] = [];
    // Her kaydırmada çalışır: dizi ayırmadan, satır içi.
    for (let k = 0; k < tris.length / 3; k++) {
      const a = 3 * tris[3 * k];
      const b = 3 * tris[3 * k + 1];
      const c = 3 * tris[3 * k + 2];
      const ax = source[a] + displacement[a];
      const ay = source[a + 1] + displacement[a + 1];
      const az = source[a + 2] + displacement[a + 2];
      const ux = source[b] + displacement[b] - ax;
      const uy = source[b + 1] + displacement[b + 1] - ay;
      const uz = source[b + 2] + displacement[b + 2] - az;
      const vx = source[c] + displacement[c] - ax;
      const vy = source[c + 1] + displacement[c + 1] - ay;
      const vz = source[c + 2] + displacement[c + 2] - az;
      const projected =
        (uy * vz - uz * vy) * restNormals[3 * k] +
        (uz * vx - ux * vz) * restNormals[3 * k + 1] +
        (ux * vy - uy * vx) * restNormals[3 * k + 2];
      if (projected < MIN_AREA_RATIO * restArea2[k]) bad.push(k);
    }
    return bad;
  };

  return {
    apply(displacement) {
      let bad = badTriangles(displacement);
      if (bad.length === 0) return 0;
      active.fill(0);
      const list: number[] = [];
      const activate = (v: number) => {
        if (movable[v] && !active[v]) {
          active[v] = 1;
          list.push(v);
        }
      };
      let rounds = 0;
      while (bad.length > 0 && rounds < MAX_ROUNDS) {
        rounds++;
        for (const k of bad) for (let c = 0; c < 3; c++) activate(tris[3 * k + c]);
        // Bir halka büyüt: yumuşatma sorunlu üçgenin çevresine yayılsın, sınırda yeni basamak açmasın.
        const size = list.length;
        for (let a = 0; a < size; a++) {
          const v = list[a];
          for (let e = offsets[v]; e < offsets[v + 1]; e++) activate(neighbors[e]);
        }
        const next = new Float64Array(3 * list.length);
        for (let it = 0; it < ITERATIONS_PER_ROUND; it++) {
          for (let a = 0; a < list.length; a++) {
            const v = list[a];
            const degree = offsets[v + 1] - offsets[v];
            let sx = 0;
            let sy = 0;
            let sz = 0;
            for (let e = offsets[v]; e < offsets[v + 1]; e++) {
              const o = 3 * neighbors[e];
              sx += displacement[o];
              sy += displacement[o + 1];
              sz += displacement[o + 2];
            }
            const o = 3 * v;
            // Yarı yarıya: vertex'in kendisi ile komşularının ortalaması (Jacobi, ani sıçrama yok).
            next[3 * a] = degree > 0 ? 0.5 * displacement[o] + (0.5 * sx) / degree : displacement[o];
            next[3 * a + 1] = degree > 0 ? 0.5 * displacement[o + 1] + (0.5 * sy) / degree : displacement[o + 1];
            next[3 * a + 2] = degree > 0 ? 0.5 * displacement[o + 2] + (0.5 * sz) / degree : displacement[o + 2];
          }
          for (let a = 0; a < list.length; a++) {
            const o = 3 * list[a];
            displacement[o] = next[3 * a];
            displacement[o + 1] = next[3 * a + 1];
            displacement[o + 2] = next[3 * a + 2];
          }
        }
        bad = badTriangles(displacement);
      }
      return rounds;
    },
  };
}

/** Düzenlenmemiş konumlarda (b − a) × (c − a); uzunluğu 2 × alan. */
function restCross(source: Float64Array, a: number, b: number, c: number): [number, number, number] {
  const ux = source[3 * b] - source[3 * a];
  const uy = source[3 * b + 1] - source[3 * a + 1];
  const uz = source[3 * b + 2] - source[3 * a + 2];
  const vx = source[3 * c] - source[3 * a];
  const vy = source[3 * c + 1] - source[3 * a + 1];
  const vz = source[3 * c + 2] - source[3 * a + 2];
  return [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
}

/** Üçgen kenarlarından komşuluk (CSR). Aynı kenar iki üçgende geçse de komşu bir kez yazılır. */
function adjacency(tris: Uint32Array, vertexCount: number): { offsets: Uint32Array; neighbors: Uint32Array } {
  const sets = new Map<number, Set<number>>();
  const link = (a: number, b: number) => {
    let set = sets.get(a);
    if (!set) sets.set(a, (set = new Set()));
    set.add(b);
  };
  for (let t = 0; t < tris.length; t += 3) {
    for (const [a, b] of [[tris[t], tris[t + 1]], [tris[t + 1], tris[t + 2]], [tris[t + 2], tris[t]]]) {
      link(a, b);
      link(b, a);
    }
  }
  const offsets = new Uint32Array(vertexCount + 1);
  for (let v = 0; v < vertexCount; v++) offsets[v + 1] = offsets[v] + (sets.get(v)?.size ?? 0);
  const neighbors = new Uint32Array(offsets[vertexCount]);
  for (const [v, set] of sets) {
    let e = offsets[v];
    for (const n of set) neighbors[e++] = n;
  }
  return { offsets, neighbors };
}
