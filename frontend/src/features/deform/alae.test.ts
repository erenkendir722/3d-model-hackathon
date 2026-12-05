import { describe, expect, it } from 'vitest';
import { createSyntheticFace, type SyntheticFaceOptions } from '../../dev/syntheticFace';
import { measureAlae } from './alae';
import { createDeformer } from './deformer';
import { buildToolFields } from './fields';
import { buildNoseFrame, noseCoords } from './noseFrame';
import { sourceNormals } from './sourceMesh';

const MM = 0.001;

function measured(options: SyntheticFaceOptions) {
  const face = createSyntheticFace(options);
  const deformer = createDeformer(face.geometry, { vertexMap: face.vertexMap, pivot: face.anchors });
  const frame = buildNoseFrame(deformer.anchors!)!;
  const coords = noseCoords(deformer.source, frame);
  const normals = sourceNormals(face.geometry, deformer);
  return { deformer, frame, coords, normals, alae: measureAlae(coords, normals, frame) };
}

describe('kanat ölçümü (alae.ts)', () => {
  // Sentetik kanadın duvarı 2 mm geniş, 4 mm yüksek: 1 mm ağda çözülür. 2 mm ağda tek vertex'e düşer ve ortalanmış
  // normali sıkı eşiğe varmaz (ölçüm null, eski davranış). FLAME'de duvar ~2 mm aralıkta da beş vertex'tir (n 0,88-0,99).
  it.each([14, 17, 20])("keskin kanat duvarında alare bulunur: %i mm (±1 mm), subnasale'nin ~5 mm üstünde", (width) => {
    const { alae } = measured({ alarHalfWidthMm: width });
    expect(alae).not.toBeNull();
    expect(Math.abs(alae!.halfWidth / MM - width)).toBeLessThanOrEqual(1);
    expect(Math.abs(alae!.dy / MM - 5)).toBeLessThanOrEqual(1.5);
  });

  it('eğri burunda da iki kanat bulunur (alare orta düzleme göre ölçülür)', () => {
    const { alae } = measured({ alarHalfWidthMm: 17, deviationMm: 3, humpMm: 2 });
    expect(alae).not.toBeNull();
    expect(Math.abs(alae!.halfWidth / MM - 17)).toBeLessThanOrEqual(1);
  });

  it('kanat yüze yumuşakça karışıyorsa ölçülmez: pencereler burun uzunluğuyla ölçeklenir', () => {
    for (const options of [{}, { spacingMm: 2.5 }, { spacingMm: 3 }, { humpMm: 2, deviationMm: 3, seamXmm: 0 }]) {
      expect(measured(options).alae, JSON.stringify(options)).toBeNull();
    }
  });

  it('normaller eksikse ölçülmez (akış bozulmaz)', () => {
    const { coords, frame } = measured({ alarHalfWidthMm: 17 });
    expect(measureAlae(coords, new Float64Array(0), frame)).toBeNull();
  });
});

describe('kanat araçları ölçülen kanada göre', () => {
  /** alare çevresindeki kaynak vertex'ler: en dış duvar noktasının 1 mm içi, alare yüksekliğinin ±1 mm'si. */
  function alareVertices(m: ReturnType<typeof measured>): number[] {
    const { coords, alae } = m;
    const found: number[] = [];
    for (let i = 0; i < coords.count; i++) {
      const lateral = Math.abs(coords.x[i]);
      if (lateral > alae!.halfWidth + 1e-9 || lateral < alae!.halfWidth - 1 * MM) continue;
      if (Math.abs(coords.dy[i] - alae!.dy) <= 1 * MM) found.push(i);
    }
    return found;
  }

  it.each([14, 20])('alar_flare, %i mm kanatta alare\'yi tam değer/2 oynatır (iki taraf, iki yön)', (width) => {
    const m = measured({ alarHalfWidthMm: width });
    const vertices = alareVertices(m);
    expect(vertices.some((i) => m.coords.x[i] > 0) && vertices.some((i) => m.coords.x[i] < 0)).toBe(true);
    for (const value of [-2, 2]) {
      m.deformer.apply({ alar_flare: value });
      for (const i of vertices) {
        const dx = m.deformer.displacement[3 * i] * Math.sign(m.coords.x[i]); // + = dışa
        expect(dx / MM, `vertex ${i}, değer ${value}`).toBeCloseTo(value / 2, 1);
      }
    }
    m.deformer.apply({});
  });

  it('geniş kanatta (20 mm) burun uzunluğuyla ölçekleme alare\'ye yetişmezdi: test gerçekten farkı sınıyor', () => {
    const m = measured({ alarHalfWidthMm: 20 });
    const legacy = buildToolFields(m.coords, m.frame, null).fields.alar_flare!;
    const out = new Float64Array(m.deformer.source.length);
    legacy.accumulate(2, m.deformer.source, out);
    const worst = Math.min(...alareVertices(m).map((i) => Math.abs(out[3 * i]) / MM));
    expect(worst).toBeLessThan(0.8); // değer/2 = 1 mm olmalıydı
  });

  it("dar kanatta (14 mm) yanak kıpırdamaz: alare'nin 6,5 mm ötesinde hareket yok", () => {
    const m = measured({ alarHalfWidthMm: 14 });
    for (const tool of ['alar_flare', 'alar_base_width'] as const) {
      m.deformer.apply({ [tool]: tool === 'alar_flare' ? 2 : -4 });
      let worst = 0;
      for (let i = 0; i < m.coords.count; i++) {
        if (Math.abs(m.coords.x[i]) < m.alae!.halfWidth + 6.5 * MM) continue;
        const o = 3 * i;
        worst = Math.max(worst, Math.hypot(m.deformer.displacement[o], m.deformer.displacement[o + 1], m.deformer.displacement[o + 2]));
      }
      expect(worst, tool).toBe(0);
    }
    m.deformer.apply({});
  });
});
