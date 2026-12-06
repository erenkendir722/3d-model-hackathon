import { describe, expect, it } from 'vitest';
import { BufferAttribute, type BufferGeometry } from 'three';
import { createSyntheticFace, type SyntheticFaceOptions } from '../../dev/syntheticFace';
import { createDeformer, type Deformer } from '../deform/deformer';
import { HEATMAP_LIMIT_MM, HEATMAP_STOPS, heatmapCss, legendGradient, writeHeatmapColor } from './colorScale';
import { changeReporter, createHeatmap, signedDifference } from './heatmap';

const DEG = Math.PI / 180;

function setup(options: SyntheticFaceOptions = {}, prepare?: (geometry: BufferGeometry) => void) {
  const face = createSyntheticFace(options);
  prepare?.(face.geometry);
  const deformer = createDeformer(face.geometry, { vertexMap: face.vertexMap, pivot: face.anchors });
  const heatmap = createHeatmap(face.geometry, deformer);
  return { face, deformer, heatmap };
}

type Setup = ReturnType<typeof setup>;

function show(s: Setup, values: Parameters<Deformer['apply']>[0]): void {
  s.deformer.apply(values);
  s.heatmap.update();
}

/** GLB vertex'inin değeri (mm). */
function valueAt(s: Setup, vertex: number): number {
  return s.heatmap.valuesMm[s.deformer.sourceOf[vertex]];
}

function tipSource({ deformer }: Setup): number {
  const anchors = deformer.anchors;
  if (!anchors) throw new Error('burun noktaları yok');
  const [x, y, z] = anchors.pronasale;
  let best = 0;
  let bestDistance = Infinity;
  for (let s = 0; s < deformer.source.length / 3; s++) {
    const d = Math.hypot(deformer.source[3 * s] - x, deformer.source[3 * s + 1] - y, deformer.source[3 * s + 2] - z);
    if (d < bestDistance) {
      bestDistance = d;
      best = s;
    }
  }
  return best;
}

function colorOf(valueMm: number): number[] {
  const out = new Float32Array(3);
  writeHeatmapColor(valueMm, out, 0);
  return Array.from(out);
}

function colors(s: Setup): Float32Array {
  return (s.heatmap.geometry.getAttribute('color') as BufferAttribute).array as Float32Array;
}

/** Doğrusal sRGB rengin OKLab açıklığı (L). */
function lightness([r, g, b]: number[]): number {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return 0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s;
}

describe('renk ölçeği', () => {
  it('0 nötr gri, duraklar birebir, aralık dışı kırpılır, sayı değilse nötr', () => {
    expect(heatmapCss(0)).toBe('#efefef');
    HEATMAP_STOPS.forEach((hex, k) => {
      expect(heatmapCss(-HEATMAP_LIMIT_MM + (2 * HEATMAP_LIMIT_MM * k) / (HEATMAP_STOPS.length - 1))).toBe(hex);
    });
    expect(heatmapCss(-9)).toBe(HEATMAP_STOPS[0]);
    expect(heatmapCss(12)).toBe(HEATMAP_STOPS[HEATMAP_STOPS.length - 1]);
    expect(heatmapCss(Number.NaN)).toBe('#efefef');
    expect(colorOf(Number.NaN)).toEqual(colorOf(0));
  });

  it('dışa kırmızı, içe mavi', () => {
    const [outR, , outB] = colorOf(3);
    const [inR, , inB] = colorOf(-3);
    expect(outR).toBeGreaterThan(outB);
    expect(inB).toBeGreaterThan(inR);
  });

  it('her kolda açıklık sıfırdan uzaklaştıkça azalır; iki kol aynı açıklıkta (simetrik)', () => {
    let previousOut = lightness(colorOf(0));
    let previousIn = previousOut;
    for (let v = 0.1; v <= HEATMAP_LIMIT_MM + 1e-9; v += 0.1) {
      const out = lightness(colorOf(v));
      const inward = lightness(colorOf(-v));
      expect(out).toBeLessThan(previousOut);
      expect(inward).toBeLessThan(previousIn);
      expect(Math.abs(out - inward)).toBeLessThan(0.01);
      previousOut = out;
      previousIn = inward;
    }
  });

  it('lejant çubuğu haritayla aynı renkleri kullanır', () => {
    const gradient = legendGradient();
    expect(gradient.startsWith('linear-gradient(to right,')).toBe(true);
    expect(gradient).toContain(`${HEATMAP_STOPS[0]} 0%`);
    expect(gradient).toContain('#efefef 50%');
    expect(gradient).toContain(`${HEATMAP_STOPS[HEATMAP_STOPS.length - 1]} 100%`);
  });
});

describe('işaretli fark', () => {
  it('normal yönünde +|d|, ters yönde −|d|, teğette 0; arada yumuşak ve tekdüze', () => {
    const at = (angleDeg: number) =>
      signedDifference(2 * Math.sin(angleDeg * DEG), 0, 2 * Math.cos(angleDeg * DEG), 0, 0, 1);
    expect(at(0)).toBeCloseTo(2, 12);
    expect(at(180)).toBeCloseTo(-2, 12);
    expect(at(90)).toBeCloseTo(0, 12);
    expect(signedDifference(0, 0, 0, 0, 0, 1)).toBe(0);
    expect(at(30) / 2).toBeGreaterThan(0.97); // normale yakın hareket ≈ tam büyüklük
    expect(at(60) / 2).toBeCloseTo(Math.SQRT1_2, 9);
    for (let angle = 0; angle < 180; angle += 5) expect(at(angle + 5)).toBeLessThan(at(angle));
  });
});

describe('fark haritası (sentetik yüz, kişisel veri yok)', () => {
  it('değer yokken her yer nötr, en büyük fark 0', () => {
    const s = setup();
    show(s, {});
    expect(s.heatmap.maxAbsMm).toBe(0);
    const neutral = colorOf(0);
    const c = colors(s);
    for (let i = 0; i < c.length; i += 3) expect([c[i], c[i + 1], c[i + 2]]).toEqual(neutral);
  });

  it('uç çıkıklığı ±4 mm: uçta ±4 mm, en büyük fark kaydırıcı değerine eşit (±%1)', () => {
    const s = setup();
    const tip = tipSource(s);
    for (const value of [4, -4]) {
      show(s, { tip_projection: value });
      expect(s.heatmap.valuesMm[tip]).toBeCloseTo(value, 1);
      expect(s.heatmap.maxAbsMm / Math.abs(value)).toBeCloseTo(1, 2);
    }
  });

  it('kemer azaltma sırtı içe (−) boyar, en büyük fark azaltma miktarı kadar', () => {
    const s = setup({ humpMm: 3 });
    show(s, { dorsal_hump: -2 });
    const values = Array.from(s.heatmap.valuesMm);
    expect(Math.min(...values) / -2).toBeCloseTo(1, 2);
    expect(Math.max(...values)).toBeLessThan(0.1);
  });

  it('kanat tabanı daraltma: iki yan içe ve ayna simetrik', () => {
    const s = setup();
    show(s, { alar_base_width: -4 });
    const { nx, ny } = s.face.grid;
    let worst = 0;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        worst = Math.max(worst, Math.abs(valueAt(s, j * nx + i) - valueAt(s, j * nx + (nx - 1 - i))));
      }
    }
    expect(worst).toBeLessThan(1e-4);
    expect(Math.min(...s.heatmap.valuesMm)).toBeLessThan(-1.5);
  });

  it('uç kalkıklığında renk titremez: işaret değişen komşular yumuşak geçer', () => {
    // −15°: uç aşağı ve öne gider; ucun önü dışa (+), hemen üstündeki sırt içe (−) boyanır, arada işaret döner.
    // +15°: uç yukarı ve geriye gider; bölgenin tamamı içe boyanır.
    // Sentetik yüzün uç çizgisinde 29°'lik bir kırışık var: kaba bir FLAME ucundaki kenar başına normal dönüşü kadar.
    const s = setup();
    const { nx, ny } = s.face.grid;
    const { displacement, sourceOf } = s.deformer;
    const moveMm = (vertex: number) => {
      const o = 3 * sourceOf[vertex];
      return Math.hypot(displacement[o], displacement[o + 1], displacement[o + 2]) * 1000;
    };
    let flips = 0;
    for (const value of [-15, 15]) {
      show(s, { tip_rotation: value });
      let worstRatio = 0;
      const check = (a: number, b: number) => {
        const va = valueAt(s, a);
        const vb = valueAt(s, b);
        if (va * vb >= 0) return;
        flips++;
        worstRatio = Math.max(worstRatio, Math.abs(va - vb) / Math.max(moveMm(a), moveMm(b)));
      };
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          if (i + 1 < nx) check(j * nx + i, j * nx + i + 1);
          if (j + 1 < ny) check(j * nx + i, (j + 1) * nx + i);
        }
      }
      console.log(
        `uç kalkıklığı ${value}°: en büyük fark ${s.heatmap.maxAbsMm.toFixed(2)} mm, işaret değişen komşularda sıçrama / yer değiştirme en çok ${worstRatio.toFixed(2)}`,
      );
      // Sert işaretle (±|d|) bu oran ≈ 2 olurdu (kırmızıdan maviye tam atlama); yumuşak geçişte 1'in altında.
      expect(worstRatio).toBeLessThan(1);
    }
    expect(flips).toBeGreaterThan(0); // test gerçekten bir işaret dönüşünü sınıyor
  });

  it('dikiş kopyaları asıllarıyla aynı rengi alır', () => {
    const s = setup({ seamXmm: 3 });
    show(s, { tip_width: 4, tip_projection: 3 });
    const c = colors(s);
    const { sourceOf } = s.deformer;
    const grid = s.face.grid.nx * s.face.grid.ny;
    let colored = 0;
    for (let copy = grid; copy < sourceOf.length; copy++) {
      const original = sourceOf[copy];
      expect([c[3 * copy], c[3 * copy + 1], c[3 * copy + 2]]).toEqual([
        c[3 * original],
        c[3 * original + 1],
        c[3 * original + 2],
      ]);
      if (s.heatmap.valuesMm[original] !== 0) colored++;
    }
    expect(colored).toBeGreaterThan(0);
  });

  it('üçgen sarımı ters bir mesh\'te de dışa doğru hareket + çıkar', () => {
    const s = setup({}, (geometry) => {
      const index = geometry.getIndex();
      if (!index) throw new Error('indeks yok');
      for (let t = 0; t < index.count; t += 3) {
        const b = index.getX(t + 1);
        index.setX(t + 1, index.getX(t + 2));
        index.setX(t + 2, b);
      }
    });
    show(s, { tip_projection: 4 });
    expect(s.heatmap.valuesMm[tipSource(s)]).toBeCloseTo(4, 1);
  });

  it('motor yoksa (burun bulunamadı) her yer nötr, çökmez', () => {
    const face = createSyntheticFace();
    const heatmap = createHeatmap(face.geometry, null);
    expect(() => heatmap.update()).not.toThrow();
    expect(heatmap.maxAbsMm).toBe(0);
    const c = (heatmap.geometry.getAttribute('color') as BufferAttribute).array as Float32Array;
    expect(Array.from(c.subarray(0, 3))).toEqual(colorOf(0));
    heatmap.dispose();
  });

  it('asıl geometriye ve GLB\'nin kendi vertex renklerine dokunmaz; konum ve normal kopyalanır', () => {
    const s = setup({}, (geometry) => {
      const count = geometry.getAttribute('position').count;
      geometry.setAttribute('color', new BufferAttribute(new Float32Array(count * 3).fill(0.5), 3));
    });
    show(s, { tip_projection: 4 });
    const own = s.face.geometry.getAttribute('color') as BufferAttribute;
    expect((own.array as Float32Array).every((v) => v === 0.5)).toBe(true);
    for (const name of ['position', 'normal'] as const) {
      const main = s.face.geometry.getAttribute(name) as BufferAttribute;
      const heat = s.heatmap.geometry.getAttribute(name) as BufferAttribute;
      expect(heat.array).not.toBe(main.array);
      expect(heat.array).toEqual(main.array);
    }
  });

  it('güncelleme hızlı (<8 ms)', () => {
    const s = setup();
    s.deformer.apply({ tip_projection: 4, dorsal_hump: -1 });
    // Isınma: ilk turlar JIT derlemesini de sayar.
    for (let k = 0; k < 5; k++) s.heatmap.update();
    const runs = 50;
    const start = performance.now();
    for (let k = 0; k < runs; k++) s.heatmap.update();
    const perUpdate = (performance.now() - start) / runs;
    console.log(`fark haritası güncellemesi: ${perUpdate.toFixed(3)} ms (${s.deformer.sourceOf.length} vertex)`);
    // 60 fps'de yarım kare: kaydırıcı akıcılığı için anlamlı, yük altında kırılmaz (hız bütçesi kalktı, #49).
    // Yanlışlıkla O(n²) bir şey girerse bu boyutta saniyeler sürer; gerileme yine yakalanır.
    expect(perUpdate).toBeLessThan(8);
  });
});

describe('en büyük sapma bildirimi (onHeatmapMax)', () => {
  it('yalnız değer değişince çağrılır; ilk değer ve null geçişleri bildirilir', () => {
    const calls: (number | null)[] = [];
    const report = changeReporter<number | null>((value) => calls.push(value));
    for (const value of [null, null, 0, 0, 2.5, 2.5, 2.5, 4, null, null, 4]) report(value);
    expect(calls).toEqual([null, 0, 2.5, 4, null, 4]);
  });

  it('geri çağrı yoksa sessiz', () => {
    expect(() => changeReporter<number>(undefined)(1)).not.toThrow();
  });
});
