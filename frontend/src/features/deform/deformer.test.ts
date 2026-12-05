import { describe, expect, it } from 'vitest';
import { BufferAttribute } from 'three';
import { TOOL_IDS, TOOLS, type ToolId } from '../../config/tools';
import { createSyntheticFace, type SyntheticFaceOptions } from '../../dev/syntheticFace';
import { clampToolValue, createDeformer } from './deformer';
import { buildNoseFrame, estimateAnchors } from './noseFrame';

const MM = 0.001;
const DEG = Math.PI / 180;
/** Genişlik araçlarında değer toplam değişimdir: her taraf değer/2. */
const WIDTH_TOOLS: readonly ToolId[] = ['tip_width', 'alar_base_width', 'dorsum_width'];
const SYMMETRIC_TOOLS = TOOL_IDS.filter((id) => TOOLS[id].symmetric);

function setup(options: SyntheticFaceOptions = {}) {
  const face = createSyntheticFace(options);
  const deformer = createDeformer(face.geometry, { vertexMap: face.vertexMap, pivot: face.anchors });
  const position = face.geometry.getAttribute('position') as BufferAttribute;
  const base = Float32Array.from(position.array as Float32Array);
  return { face, deformer, position, base };
}

type Setup = ReturnType<typeof setup>;

function delta({ position, base }: Setup, i: number): [number, number, number] {
  const p = position.array as Float32Array;
  return [p[3 * i] - base[3 * i], p[3 * i + 1] - base[3 * i + 1], p[3 * i + 2] - base[3 * i + 2]];
}

function largestMove(s: Setup): { distance: number; index: number } {
  let distance = 0;
  let index = -1;
  for (let i = 0; i < s.position.count; i++) {
    const d = Math.hypot(...delta(s, i));
    if (d > distance) {
      distance = d;
      index = i;
    }
  }
  return { distance, index };
}

function nearestVertex({ base }: Setup, point: readonly number[]): number {
  let best = 0;
  let bestDistance = Infinity;
  for (let i = 0; i < base.length / 3; i++) {
    const d = Math.hypot(base[3 * i] - point[0], base[3 * i + 1] - point[1], base[3 * i + 2] - point[2]);
    if (d < bestDistance) {
      bestDistance = d;
      best = i;
    }
  }
  return best;
}

/** Aracın uç değerleri: sıfır olmayan min ve max. */
function extremes(id: ToolId): number[] {
  return [TOOLS[id].min, TOOLS[id].max].filter((v) => v !== 0);
}

// Kemer azaltmanın tam aralığını (−4 mm) sınamak için kemeri 4 mm'den yüksek bir burun.
const HUMPY: SyntheticFaceOptions = { humpMm: 6 };

describe('birim tamlığı: en büyük yer değiştirme = kaydırıcı değeri (±%1)', () => {
  const s = setup(HUMPY);
  const linearTools = TOOL_IDS.filter((id) => id !== 'tip_rotation' && id !== 'deviation');

  it('bu burunda 12 aracın hepsi çalışıyor', () => {
    expect(s.deformer.ready).toBe(true);
    expect(new Set(s.deformer.tools)).toEqual(new Set(TOOL_IDS.filter((id) => id !== 'deviation'))); // burun düz
  });

  for (const id of linearTools) {
    it(`${id}: uç değerlerde en büyük hareket = değer${WIDTH_TOOLS.includes(id) ? '/2 (her taraf)' : ''}`, () => {
      for (const value of extremes(id)) {
        s.deformer.apply({ [id]: value });
        const expected = (Math.abs(value) * MM) / (WIDTH_TOOLS.includes(id) ? 2 : 1);
        expect(largestMove(s).distance / expected).toBeCloseTo(1, 2);
      }
      s.deformer.apply({});
    });
  }

  it('tip_rotation: uç, subnasale çevresinde tam değer kadar döner; + yukarı', () => {
    const tip = nearestVertex(s, s.face.anchors.pronasale);
    const [, sy, sz] = s.face.anchors.subnasale;
    for (const value of [15, -15, 5]) {
      s.deformer.apply({ tip_rotation: value });
      const [, dy, dz] = delta(s, tip);
      const y0 = s.base[3 * tip + 1] - sy;
      const z0 = s.base[3 * tip + 2] - sz;
      const turned = Math.atan2(y0 + dy, z0 + dz) - Math.atan2(y0, z0);
      expect(turned / DEG / value).toBeCloseTo(1, 2);
      expect(Math.sign(dy)).toBe(Math.sign(value));
    }
    s.deformer.apply({});
  });

  it('tip_projection: pronasale tam değer kadar öne/arkaya gider', () => {
    const tip = nearestVertex(s, s.face.anchors.pronasale);
    s.deformer.apply({ tip_projection: 3 });
    expect(delta(s, tip)[2] / MM).toBeCloseTo(3, 2);
    s.deformer.apply({ tip_projection: -2 });
    expect(delta(s, tip)[2] / MM).toBeCloseTo(-2, 2);
    s.deformer.apply({});
  });

  it('nose_length: nasion→pronasale uzunluğu tam değer kadar değişir', () => {
    const tip = nearestVertex(s, s.face.anchors.pronasale);
    const root = nearestVertex(s, s.face.anchors.nasion);
    const length = () => {
      const p = s.position.array as Float32Array;
      return Math.hypot(p[3 * tip] - p[3 * root], p[3 * tip + 1] - p[3 * root + 1], p[3 * tip + 2] - p[3 * root + 2]);
    };
    const before = length();
    for (const value of [5, -5]) {
      s.deformer.apply({ nose_length: value });
      expect((length() - before) / MM).toBeCloseTo(value, 2);
    }
    s.deformer.apply({});
  });

  it('genişlik araçları: ayna çifti arası uzaklık tam değer kadar değişir', () => {
    for (const id of WIDTH_TOOLS) {
      for (const value of extremes(id)) {
        s.deformer.apply({ [id]: value });
        const { index } = largestMove(s);
        const mirror = mirrorOf(s, index);
        const p = s.position.array as Float32Array;
        const width = p[3 * index] - p[3 * mirror];
        const before = s.base[3 * index] - s.base[3 * mirror];
        expect((Math.abs(width) - Math.abs(before)) / MM).toBeCloseTo(value, 2);
      }
    }
    s.deformer.apply({});
  });

  it('yönler sözleşmedeki gibi (docs/conventions.md)', () => {
    const direction = (id: ToolId, value: number) => {
      s.deformer.apply({ [id]: value });
      const { index } = largestMove(s);
      const d = delta(s, index);
      const x = s.base[3 * index];
      s.deformer.apply({});
      return { d, x };
    };
    expect(direction('radix', 2).d[2]).toBeGreaterThan(0); // yükseltir = öne
    expect(direction('dorsal_hump', 2).d[2]).toBeGreaterThan(0); // kemer artar = dışa
    expect(direction('dorsal_hump', -2).d[2]).toBeLessThan(0);
    expect(direction('supratip', 2).d[2]).toBeGreaterThan(0); // doldurur
    expect(direction('columella', 2).d[1]).toBeLessThan(0); // aşağı indirir
    const narrow = direction('alar_base_width', -2); // daraltır: x orta hatta yaklaşır
    expect(Math.sign(narrow.d[0])).toBe(-Math.sign(narrow.x));
    const flare = direction('alar_flare', 2); // açar: dışa
    expect(Math.sign(flare.d[0])).toBe(Math.sign(flare.x));
  });
});

function mirrorOf(s: Setup, i: number): number {
  const { nx, spacing, x0 } = s.face.grid;
  if (i >= nx * nx) i = s.face.vertexMap[i]; // dikiş kopyası → asıl
  const column = i % nx;
  const row = Math.floor(i / nx);
  const mirrored = Math.round((-(x0 + column * spacing) - x0) / spacing);
  return row * nx + mirrored;
}

describe('PDF §6.3 kuralları', () => {
  it('simetrik araçlar iki tarafı eşit etkiler (ayna çiftleri)', () => {
    const s = setup(HUMPY);
    const { nx } = s.face.grid;
    for (const id of SYMMETRIC_TOOLS) {
      for (const value of extremes(id)) {
        s.deformer.apply({ [id]: value });
        let worst = 0;
        for (let i = 0; i < nx * nx; i++) {
          const [ax, ay, az] = delta(s, i);
          const [bx, by, bz] = delta(s, mirrorOf(s, i));
          worst = Math.max(worst, Math.abs(ax + bx), Math.abs(ay - by), Math.abs(az - bz));
        }
        expect(worst, `${id} ${value}`).toBeLessThan(1e-7);
      }
    }
  });

  it('bölge dışında hareket yok: burundan 6 cm ötesi ve alın, dudak, yanaklar sabit', () => {
    const s = setup(HUMPY);
    const values = Object.fromEntries(TOOL_IDS.map((id) => [id, TOOLS[id].min])) as Record<ToolId, number>;
    s.deformer.apply(values);
    const [, ny] = s.face.anchors.nasion;
    const [, sy] = s.face.anchors.subnasale;
    for (let i = 0; i < s.position.count; i++) {
      const x = s.base[3 * i];
      const y = s.base[3 * i + 1];
      const far = Math.hypot(x, y - (ny + sy) / 2) > 0.06;
      const forehead = y > ny + 0.02; // kök alanı glabellaya doğru ~17 mm'de söner
      const lip = y < sy - 0.012;
      const cheek = Math.abs(x) > 0.03;
      if (far || forehead || lip || cheek) expect(delta(s, i), `vertex ${i}`).toEqual([0, 0, 0]);
    }
  });

  it('basamak yok: komşu vertex\'lerin hareket farkı aralarındaki uzaklıktan küçük', () => {
    const s = setup(HUMPY);
    const index = s.face.geometry.getIndex()!.array;
    const slopes: string[] = [];
    for (const id of TOOL_IDS) {
      for (const value of extremes(id)) {
        s.deformer.apply({ [id]: value });
        let worst = 0;
        for (let t = 0; t < index.length; t += 3) {
          for (const [a, b] of [[index[t], index[t + 1]], [index[t + 1], index[t + 2]], [index[t + 2], index[t]]]) {
            const da = delta(s, a);
            const db = delta(s, b);
            const step = Math.hypot(da[0] - db[0], da[1] - db[1], da[2] - db[2]);
            const edge = Math.hypot(s.base[3 * a] - s.base[3 * b], s.base[3 * a + 1] - s.base[3 * b + 1], s.base[3 * a + 2] - s.base[3 * b + 2]);
            worst = Math.max(worst, step / edge);
          }
        }
        slopes.push(`${id} ${value}: ${worst.toFixed(2)}`);
        // Eğim < 1: 1 mm'lik kenar boyunca en çok 1 mm fark (kaydırıcının uç değerinde bile); yüzey katlanmaz.
        expect(worst, `${id} ${value}`).toBeLessThan(1);
      }
    }
    console.info(`en dik hareket eğimi: ${slopes.join(', ')}`);
  });

  it('kemer azaltma kök–uç çizgisinin altına inmez; sınır = kemer yüksekliği', () => {
    const s = setup({ humpMm: 2 });
    const frame = buildNoseFrame(s.face.anchors)!;
    const limit = s.deformer.limits.dorsal_hump;
    expect(limit).toBeDefined();
    const height = -limit!.min; // mm, 0,1'e aşağı yuvarlanmış
    expect(height).toBeGreaterThan(1.4);
    expect(height).toBeLessThan(2);

    const above = (array: ArrayLike<number>, i: number) => {
      const [, ny, nz] = frame.anchors.nasion;
      return (array[3 * i + 1] - ny) * frame.dorsalNormal[1] + (array[3 * i + 2] - nz) * frame.dorsalNormal[2];
    };
    s.deformer.apply({ dorsal_hump: -4 }); // kemerden fazla azaltma istendi
    expect(largestMove(s).distance / MM).toBeLessThan(2);
    for (let i = 0; i < s.position.count; i++) {
      if (above(s.base, i) > 0) expect(above(s.position.array, i)).toBeGreaterThan(-1e-6);
    }
    s.deformer.apply({ dorsal_hump: -1 }); // sınırın içinde birim tamlığı sürer
    expect(largestMove(s).distance / MM).toBeCloseTo(1, 2);
  });

  it('uç kalkıklığı uç üstünde çentik açmaz (en uç değerde bile)', () => {
    // Orta hat profili: kemer tepesinden (y = 10 mm) yeni uca çekilen kirişin ne kadar altına iniyor?
    const s = setup({ humpMm: 3 });
    const { nx, spacing, y0 } = s.face.grid;
    const middle = (nx - 1) / 2;
    const row = (yMm: number) => Math.round((yMm * MM - y0) / spacing);
    const point = (j: number) => {
      const p = s.position.array as Float32Array;
      const i = j * nx + middle;
      return [p[3 * i + 1], p[3 * i + 2]] as const;
    };
    for (const value of [15, -15]) {
      s.deformer.apply({ tip_rotation: value });
      let tipRow = row(-16);
      for (let j = row(-16); j <= row(10); j++) if (point(j)[1] > point(tipRow)[1]) tipRow = j;
      const apex = point(row(10));
      const tip = point(tipRow);
      const dy = tip[0] - apex[0];
      const dz = tip[1] - apex[1];
      let notch = 0;
      for (let j = tipRow + 1; j < row(10); j++) {
        const [y, z] = point(j);
        notch = Math.max(notch, ((z - apex[1]) * dy - (y - apex[0]) * dz) / Math.hypot(dy, dz));
      }
      expect(notch / MM, `${value}°`).toBeLessThan(1); // hafif uç üstü kırılımı doğal; 2–3 mm çentik değil
    }
  });

  it('kemersiz burunda azaltma bir şey yapmaz, artırma çalışır', () => {
    const s = setup({ humpMm: 0 });
    expect(s.deformer.limits.dorsal_hump?.min ?? 0).toBeGreaterThan(-0.3);
    s.deformer.apply({ dorsal_hump: 2 });
    expect(largestMove(s).distance / MM).toBeCloseTo(2, 2);
  });
});

describe('eğrilik düzeltme', () => {
  it('%100 sırtı orta hatta çeker, %50 yarısını düzeltir', () => {
    const shift = 3; // mm, uca doğru artan
    const s = setup({ deviationMm: shift, humpMm: 2 });
    expect(s.deformer.tools).toContain('deviation');
    const { nx, spacing, x0, y0 } = s.face.grid;
    // Sırtın orta ve alt kısmındaki satırlar (nasion 30 mm, uç −10 mm).
    for (const [percent, remaining] of [[100, 0], [50, 0.5]] as const) {
      s.deformer.apply({ deviation: percent });
      for (const yMm of [0, 5, 10]) {
        const row = Math.round((yMm * MM - y0) / spacing);
        const t = Math.min(1, Math.max(0, (30 - yMm) / 40));
        const ridgeShift = shift * t * t * (3 - 2 * t); // sentetik yüzdeki kayma
        const column = Math.round((ridgeShift * MM - x0) / spacing);
        const [dx] = delta(s, row * nx + column);
        const after = ridgeShift + dx / MM;
        expect(Math.abs(after - remaining * ridgeShift), `y=${yMm} %${percent}`).toBeLessThan(0.15 * ridgeShift);
      }
    }
  });
});

describe('dağıtım ve güvenlik', () => {
  it('vertex_map: dikiş kopyaları asıllarıyla aynı konum ve normali alır (yırtılma yok)', () => {
    const s = setup({ humpMm: 3, seamXmm: 4 });
    const values = Object.fromEntries(TOOL_IDS.map((id) => [id, TOOLS[id].max])) as Record<ToolId, number>;
    s.deformer.apply(values);
    const p = s.position.array as Float32Array;
    const normal = s.face.geometry.getAttribute('normal').array as Float32Array;
    const { nx } = s.face.grid;
    let moved = 0;
    for (let copy = nx * nx; copy < s.position.count; copy++) {
      const original = s.face.vertexMap[copy];
      for (let k = 0; k < 3; k++) {
        expect(p[3 * copy + k]).toBe(p[3 * original + k]);
        expect(normal[3 * copy + k]).toBeCloseTo(normal[3 * original + k], 6);
      }
      if (Math.hypot(...delta(s, copy)) > 0) moved++;
    }
    expect(moved).toBeGreaterThan(10); // dikiş burnun içinden geçiyor
  });

  it('değerler sıfırken mesh bit bit aynı; geri sıfırlayınca tabana döner', () => {
    const s = setup(HUMPY);
    s.deformer.apply({});
    expect(Array.from(s.position.array)).toEqual(Array.from(s.base));
    s.deformer.apply({ tip_projection: 4, dorsum_width: -2, tip_rotation: 10 });
    s.deformer.apply(Object.fromEntries(TOOL_IDS.map((id) => [id, 0])));
    expect(Array.from(s.position.array)).toEqual(Array.from(s.base));
  });

  it('bozuk değerler akışı bozmaz: NaN = 0, aralık dışı kırpılır', () => {
    expect(clampToolValue('tip_projection', Number.NaN)).toBe(0);
    expect(clampToolValue('tip_projection', 100)).toBe(4);
    expect(clampToolValue('dorsal_hump', -100)).toBe(-4);
    const s = setup(HUMPY);
    s.deformer.apply({ tip_projection: 100, radix: Number.POSITIVE_INFINITY });
    expect(largestMove(s).distance / MM).toBeCloseTo(4, 2);
    for (const value of s.position.array as Float32Array) expect(Number.isFinite(value)).toBe(true);
  });

  it('burun noktaları bozuksa araçlar kapanır, mesh olduğu gibi kalır', () => {
    const face = createSyntheticFace();
    const point = [0, 0, 0.1] as const;
    const deformer = createDeformer(face.geometry, { pivot: { nasion: point, pronasale: point, subnasale: point } });
    expect(deformer.ready).toBe(false);
    const before = Float32Array.from(face.geometry.getAttribute('position').array as Float32Array);
    deformer.apply({ tip_projection: 4 });
    expect(Array.from(face.geometry.getAttribute('position').array)).toEqual(Array.from(before));
  });

  it('motor yeniden kurulunca geometri önce tabana döner', () => {
    const s = setup(HUMPY);
    s.deformer.apply({ tip_projection: 4 });
    createDeformer(s.face.geometry, { vertexMap: s.face.vertexMap, pivot: s.face.anchors });
    expect(Array.from(s.position.array)).toEqual(Array.from(s.base));
  });

  it('pivot yoksa burun noktaları mesh\'ten bulunur', () => {
    const face = createSyntheticFace({ humpMm: 2 });
    const estimated = estimateAnchors(face.geometry.getAttribute('position').array as Float32Array);
    expect(estimated).not.toBeNull();
    for (const key of ['nasion', 'pronasale', 'subnasale'] as const) {
      const [ex, ey, ez] = estimated![key];
      const [x, y, z] = face.anchors[key];
      expect(Math.hypot(ex - x, ey - y, ez - z) / MM, key).toBeLessThan(4);
    }
    const deformer = createDeformer(face.geometry, { vertexMap: face.vertexMap });
    expect(deformer.ready).toBe(true);
  });

  // Kapalı kafa (FLAME gibi): alın ve kafa derisi seyrek ağdır; bazı 2 mm'lik yükseklik dilimlerinde orta hatta
  // yalnız ensenin vertex'leri kalır. Yalnız ön yarı aranmazsa "en derin" nokta ensede bulunur ve bütün kafa oynar.
  function closedHead() {
    const face = createSyntheticFace({ spacingMm: 2.5 });
    const front = face.geometry.getAttribute('position').array as Float32Array;
    const back: number[] = [];
    // Ense: yüzün 19 cm arkasında, dilimleri yüzünkilerin arasına düşen (1,25 mm kaydırılmış) bir yüzey.
    for (let y = -58.75; y <= 120; y += 2.5) for (let x = -60; x <= 60; x += 2.5) back.push(x * MM, y * MM, -100 * MM);
    const positions = new Float32Array(front.length + back.length);
    positions.set(front);
    positions.set(back, front.length);
    const geometry = face.geometry.clone();
    geometry.setAttribute('position', new BufferAttribute(positions, 3));
    return { face, geometry, positions, frontCount: front.length / 3 };
  }

  it('kapalı kafada burun noktaları yüzde bulunur, ense hiç oynamaz', () => {
    const { face, geometry, positions, frontCount } = closedHead();
    const estimated = estimateAnchors(positions);
    expect(estimated).not.toBeNull();
    for (const key of ['nasion', 'pronasale', 'subnasale'] as const) {
      const [ex, ey, ez] = estimated![key];
      const [x, y, z] = face.anchors[key];
      expect(Math.hypot(ex - x, ey - y, ez - z) / MM, key).toBeLessThan(4);
    }
    const deformer = createDeformer(geometry);
    expect(deformer.ready).toBe(true);
    deformer.apply(Object.fromEntries(TOOL_IDS.map((id) => [id, TOOLS[id].min])));
    const moved = geometry.getAttribute('position').array as Float32Array;
    let backMove = 0;
    for (let i = 3 * frontCount; i < moved.length; i++) backMove = Math.max(backMove, Math.abs(moved[i] - positions[i]));
    expect(backMove).toBe(0);
  });

  it('burun çerçevesi akla yatkın boyutta değilse kurulmaz (uzunluk ≤ 75 mm, taban ≤ 35 mm)', () => {
    const at = (y: number, z: number) => [0, y * MM, z * MM] as const;
    expect(buildNoseFrame({ nasion: at(30, 90), pronasale: at(-10, 112), subnasale: at(-22, 90) })).not.toBeNull();
    // Nasion ensede: uzunluk ~200 mm.
    expect(buildNoseFrame({ nasion: at(30, -100), pronasale: at(-10, 112), subnasale: at(-22, 90) })).toBeNull();
    // Subnasale çenede: taban ~50 mm.
    expect(buildNoseFrame({ nasion: at(30, 90), pronasale: at(-10, 112), subnasale: at(-60, 95) })).toBeNull();
  });

  it('hız: 12 araç birlikte, kaydırıcı başına < 2 ms hedefi (FLAME ≈ 5 bin vertex; burada ' + 'ızgara 2 mm)', () => {
    const s = setup({ spacingMm: 2, humpMm: 3 });
    const runs = 60;
    const start = performance.now();
    for (let r = 0; r < runs; r++) {
      const t = r / runs;
      s.deformer.apply(Object.fromEntries(TOOL_IDS.map((id) => [id, TOOLS[id].min + (TOOLS[id].max - TOOLS[id].min) * t])));
    }
    const perApply = (performance.now() - start) / runs;
    console.info(`deform.apply: ${perApply.toFixed(2)} ms / uygulama, ${s.position.count} vertex`);
    expect(perApply).toBeLessThan(8); // CI payı; gerçek ölçüm konsolda
  });
});
