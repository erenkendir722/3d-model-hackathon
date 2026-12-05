import { describe, expect, it } from 'vitest';
import type { ToolValueInput } from '../deform/deformer';
import { createDeformer } from '../deform/deformer';
import { createSyntheticFace, type SyntheticFaceOptions } from '../../dev/syntheticFace';
import { LANDMARK_IDS, findLandmarks, type LandmarkId } from './landmarks';
import {
  MEASUREMENT_IDS,
  MEASUREMENTS,
  PLAUSIBLE_RANGES,
  compareMeasurements,
  formatMeasurement,
  measure,
  plausibleMeasurements,
  pointsOf,
  restrictMeasurements,
  type MeasurementId,
  type MeasurementSet,
} from './measurements';

function setup(options: SyntheticFaceOptions = {}) {
  const face = createSyntheticFace(options);
  const deformer = createDeformer(face.geometry, { vertexMap: face.vertexMap, pivot: face.anchors });
  const landmarks = findLandmarks(face.geometry, deformer);
  if (!landmarks) throw new Error('Noktalar bulunamadı');
  const before = measure(landmarks, pointsOf(deformer.source));
  const after = (values: ToolValueInput) => {
    deformer.apply(values);
    return measure(landmarks, pointsOf(deformer.source, deformer.displacement));
  };
  const delta = (values: ToolValueInput, id: MeasurementId) => {
    const row = compareMeasurements(before, after(values)).find((r) => r.id === id);
    if (!row || row.delta === null) throw new Error(`${id} ölçülemedi`);
    return row.delta;
  };
  return { face, deformer, landmarks, before, after, delta };
}

const flat = setup();

describe('ölçüm noktaları', () => {
  it('sentetik yüzde hepsi bulunur; sol ve sağ noktalar ayna simetrik', () => {
    for (const id of LANDMARK_IDS) expect(flat.landmarks.vertices[id], id).toBeTypeOf('number');
    const at = pointsOf(flat.deformer.source);
    const pairs: [LandmarkId, LandmarkId][] = [
      ['alare_left', 'alare_right'],
      ['alar_crease_left', 'alar_crease_right'],
      ['tip_left', 'tip_right'],
      ['dorsum_left', 'dorsum_right'],
    ];
    for (const [left, right] of pairs) {
      const l = at(flat.landmarks.vertices[left]!);
      const r = at(flat.landmarks.vertices[right]!);
      expect(l[0], left).toBeGreaterThan(0); // +X kişinin solu
      expect(l[0] + r[0]).toBeCloseTo(0, 9);
      expect(l[1]).toBeCloseTo(r[1], 9);
      expect(l[2]).toBeCloseTo(r[2], 9);
    }
    expect(flat.landmarks.ridge.length).toBeGreaterThan(20);
  });

  it('burun çerçevesi kurulamazsa null döner, çökmez', () => {
    const { geometry } = createSyntheticFace();
    const source = new Float64Array(3);
    expect(findLandmarks(geometry, { anchors: null, source, sourceOf: new Uint32Array(1) })).toBeNull();
  });
});

describe('ölçümler', () => {
  it('düzenlenmemiş yüzde değerler makul', () => {
    const value = (id: MeasurementId) => flat.before[id]?.value ?? NaN;
    console.info(
      'öncesi:',
      MEASUREMENT_IDS.map((id) => `${id} ${formatMeasurement(value(id), MEASUREMENTS[id].unit)}`).join(' | '),
    );
    for (const id of MEASUREMENT_IDS) expect(Number.isFinite(value(id)), id).toBe(true);
    expect(value('nose_length')).toBeCloseTo(45.58, 1);
    expect(value('nasofrontal_angle')).toBeGreaterThan(115);
    expect(value('nasofrontal_angle')).toBeLessThan(160);
    expect(value('nasolabial_angle')).toBeGreaterThan(80);
    expect(value('nasolabial_angle')).toBeLessThan(130);
    expect(value('tip_projection')).toBeGreaterThan(15);
    expect(value('goode_ratio')).toBeCloseTo(value('tip_projection') / value('nose_length'), 9);
    expect(Math.abs(value('hump_height'))).toBeLessThan(0.3); // düz sırt
    expect(value('midline_deviation')).toBeLessThan(1e-6);
    expect(value('alar_width')).toBeGreaterThan(value('tip_width'));
    expect(value('alar_base_width')).toBeGreaterThan(20);
    expect(value('columella_length')).toBeGreaterThan(3);
  });

  it('değerler sıfırken her fark tam 0', () => {
    const rows = compareMeasurements(flat.before, flat.after({}));
    for (const row of rows) expect(row.delta, row.id).toBe(0);
  });

  // PLAN: ölçüm Δ = kaydırıcı değeri. Genişlik araçlarında (kanat açıklığı dahil, docs/conventions.md)
  // her taraf değer/2 gider, toplam = değer.
  const cases: [ToolValueInput, MeasurementId, number][] = [
    [{ nose_length: 3 }, 'nose_length', 3],
    [{ nose_length: -4 }, 'nose_length', -4],
    [{ tip_projection: 2 }, 'tip_projection', 2],
    [{ tip_projection: -3 }, 'tip_projection', -3],
    [{ tip_rotation: 10 }, 'nasolabial_angle', 10],
    [{ tip_rotation: -12 }, 'nasolabial_angle', -12],
    [{ tip_width: -2 }, 'tip_width', -2],
    [{ tip_width: 1 }, 'tip_width', 1],
    [{ dorsum_width: -2 }, 'dorsum_width', -2],
    [{ dorsum_width: 1.5 }, 'dorsum_width', 1.5],
    [{ alar_base_width: -3 }, 'alar_base_width', -3],
    [{ alar_base_width: -3 }, 'alar_width', -3],
    [{ alar_base_width: 2 }, 'alar_base_width', 2],
    [{ alar_flare: 1.5 }, 'alar_width', 1.5],
    [{ alar_flare: -2 }, 'alar_width', -2],
  ];
  // Tolerans 0,005: ekranda gösterilen basamağın (0,1) çok altında. Uç çıkıklığında kanat kıvrımı uçla
  // değerin ~%0,01'i kadar oynar; fark bundandır ve gerçektir.
  it.each(cases)('%o → %s farkı = %d', (values, id, expected) => {
    expect(Math.abs(flat.delta(values, id) - expected)).toBeLessThan(0.005);
  });

  // Burun uzunluğu burada yok: kolumellayı da biraz sürükler, burun–dudak açısı ~0,25°/mm değişir (gerçek etki).
  it('araçlar birlikteyken de her ölçüm kendi aracının değeri kadar değişir', () => {
    const values: ToolValueInput = { radix: 1, tip_width: -1.5, dorsum_width: -1, alar_base_width: -2, tip_rotation: 5 };
    const rows = compareMeasurements(flat.before, flat.after(values));
    const delta = (id: MeasurementId) => rows.find((r) => r.id === id)?.delta ?? NaN;
    expect(delta('tip_width')).toBeCloseTo(-1.5, 6);
    expect(delta('dorsum_width')).toBeCloseTo(-1, 6);
    expect(delta('alar_base_width')).toBeCloseTo(-2, 6);
    expect(delta('nasolabial_angle')).toBeCloseTo(5, 6);
    // Uç subnasale çevresinde döner: kalkınca biraz geri gelir, çıkıklık azalır (+5° → ~−1,1 mm). Gerçek etki.
    expect(delta('tip_projection')).toBeLessThan(0);
  });

  it('kemer: azaltma yüksekliği değer kadar düşürür, artırma değer kadar yükseltir', () => {
    const hump = setup({ humpMm: 3 });
    const height = hump.before.hump_height?.value ?? NaN;
    console.info(`kemer öncesi ${height.toFixed(3)} mm`);
    // Sentetik kemer dikey (Z) eklenir; ölçüm kök–uç çizgisine diktir: 3 mm × cos 28,6° ≈ 2,6 mm.
    expect(height).toBeGreaterThan(2.4);
    expect(height).toBeLessThan(2.8);
    expect(hump.delta({ dorsal_hump: -2 }, 'hump_height')).toBeCloseTo(-2, 6);
    expect(hump.delta({ dorsal_hump: 1.5 }, 'hump_height')).toBeCloseTo(1.5, 6);
    // Tam düzleşmede kökle uç arasındaki yumuşak geçişte birkaç onda mm kalabilir.
    expect(hump.after({ dorsal_hump: -height }).hump_height?.value ?? NaN).toBeLessThan(0.3);
    // Düz sırtta yeni kemer sırtın ortasına eklenir; en yüksek nokta yer değiştirdiğinden fark ≈ değer.
    expect(Math.abs(flat.delta({ dorsal_hump: 2 }, 'hump_height') - 2)).toBeLessThan(0.1);
  });

  it('eğrilik düzeltme %100 ucu orta hatta getirir', () => {
    const bent = setup({ deviationMm: 3 });
    const deviation = bent.before.midline_deviation?.value ?? NaN;
    expect(deviation).toBeCloseTo(3, 1);
    const after = bent.after({ deviation: 100 }).midline_deviation?.value ?? NaN;
    console.info(`orta hattan sapma ${deviation.toFixed(2)} → ${after.toFixed(3)} mm`);
    expect(after).toBeLessThan(0.1);
  });

  // Kök nasion'u öne iter: burun uzunluğu ve alın–burun açısı değişir (beklenen). Genişlikler ve uç çıkıklığı değişmez.
  it('ilgisiz araçlar genişlikleri ve uç çıkıklığını değiştirmez', () => {
    const rows = compareMeasurements(flat.before, flat.after({ radix: 2, supratip: 1.5 }));
    for (const id of ['tip_width', 'alar_width', 'alar_base_width', 'dorsum_width', 'tip_projection'] as const) {
      expect(Math.abs(rows.find((r) => r.id === id)?.delta ?? NaN), id).toBeLessThan(1e-9);
    }
  });

  it('noktası eksik ölçüm atlanır, ötekiler hesaplanır', () => {
    const { pronasale, ...rest } = flat.landmarks.vertices;
    expect(pronasale).toBeTypeOf('number');
    const partial = measure({ vertices: rest, ridge: flat.landmarks.ridge }, pointsOf(flat.deformer.source));
    expect(partial.nose_length).toBeUndefined();
    expect(partial.tip_projection).toBeUndefined();
    expect(partial.goode_ratio).toBeUndefined();
    expect(partial.alar_width?.value).toBeCloseTo(flat.before.alar_width?.value ?? NaN, 9);
    const rows = compareMeasurements(flat.before, partial);
    expect(rows.find((r) => r.id === 'nose_length')).toMatchObject({ after: null, delta: null });
  });

  it('her ölçümün (Goode oranı dışında) bir çizimi vardır', () => {
    for (const id of MEASUREMENT_IDS) {
      const figure = flat.before[id]?.figure;
      if (id === 'goode_ratio') expect(figure).toBeNull();
      else expect(figure?.segments.length, id).toBeGreaterThan(0);
    }
  });

  it('biçim: Türkçe ondalık, birim, farkta işaret', () => {
    expect(formatMeasurement(31.25, 'mm')).toBe('31,3 mm');
    expect(formatMeasurement(104.46, 'deg')).toBe('104,5°');
    expect(formatMeasurement(0.587, 'ratio')).toBe('0,59');
    expect(formatMeasurement(2, 'mm', true)).toBe('+2,0 mm');
    expect(formatMeasurement(-0.00001, 'mm', true)).toBe('0,0 mm');
    expect(formatMeasurement(-0.01, 'mm')).toBe('0,0 mm');
    expect(formatMeasurement(-1.26, 'mm')).toBe('-1,3 mm');
  });

  it('hızlı: noktalar bir kez ~10 ms, ölçüm her kaydırmada ≪1 ms', () => {
    const face = createSyntheticFace();
    const deformer = createDeformer(face.geometry, { vertexMap: face.vertexMap, pivot: face.anchors });
    const t0 = performance.now();
    const landmarks = findLandmarks(face.geometry, deformer);
    const findMs = performance.now() - t0;
    if (!landmarks) throw new Error('Noktalar bulunamadı');
    const at = pointsOf(deformer.source, deformer.displacement);
    const t1 = performance.now();
    for (let k = 0; k < 100; k++) measure(landmarks, at);
    const measureMs = (performance.now() - t1) / 100;
    console.info(`noktalar ${findMs.toFixed(1)} ms, ölçüm ${measureMs.toFixed(3)} ms (${deformer.source.length / 3} vertex)`);
    expect(findMs).toBeLessThan(150);
    expect(measureMs).toBeLessThan(1);
  });
});

describe('akla yatkınlık sınırları (öncesi)', () => {
  /** Yalnız değeri olan ölçüm kümesi (çizim bu testlerde önemsiz). */
  const setOf = (values: Partial<Record<MeasurementId, number>>): MeasurementSet =>
    Object.fromEntries(Object.entries(values).map(([id, value]) => [id, { value, figure: null }]));
  const valuesOf = (set: MeasurementSet) => Object.fromEntries(Object.entries(set).map(([id, m]) => [id, m?.value]));

  it('sentetik yüzde 12 ölçümün hepsi akla yatkın', () => {
    expect(Object.keys(plausibleMeasurements(flat.before)).sort()).toEqual([...MEASUREMENT_IDS].sort());
  });

  it('FLAME şablonunun değerleri sınırların içinde (yerel doğrulamadan; alın–burun eski glabellayla 167,9°)', () => {
    const flame = setOf({
      nasofrontal_angle: 167.9,
      nasolabial_angle: 120.9,
      tip_projection: 23.5,
      goode_ratio: 0.6,
      nose_length: 39,
      hump_height: 1.9,
      midline_deviation: 0.2,
      alar_width: 33.7,
      dorsum_width: 13,
      tip_width: 8.2,
      alar_base_width: 22.9,
      columella_length: 19.7,
    });
    expect(Object.keys(plausibleMeasurements(flame))).toHaveLength(12);
  });

  it('yer tutucu kafanın olanaksız açıları ayıklanır (alın–burun 173,7°, burun–dudak 177,9°); ötekiler kalır', () => {
    const placeholder = setOf({ nasofrontal_angle: 173.69, nasolabial_angle: 177.89, nose_length: 42.02, tip_projection: 24.9, goode_ratio: 0.59 });
    expect(valuesOf(plausibleMeasurements(placeholder))).toEqual({ nose_length: 42.02, tip_projection: 24.9, goode_ratio: 0.59 });
  });

  it('Goode oranı, dayandığı ölçümlerden biri ayıklanınca o da çıkar', () => {
    const odd = setOf({ tip_projection: 60, nose_length: 70, goode_ratio: 0.86 });
    expect(valuesOf(plausibleMeasurements(odd))).toEqual({ nose_length: 70 });
  });

  it('sayı olmayan değer ayıklanır; sınırların kendisi kabul edilir', () => {
    const [low, high] = PLAUSIBLE_RANGES.nasofrontal_angle;
    expect(Object.keys(plausibleMeasurements(setOf({ nasofrontal_angle: Number.NaN })))).toEqual([]);
    expect(plausibleMeasurements(setOf({ nasofrontal_angle: low })).nasofrontal_angle?.value).toBe(low);
    expect(plausibleMeasurements(setOf({ nasofrontal_angle: high })).nasofrontal_angle?.value).toBe(high);
  });

  it('sonrası sınırlanmaz, yalnız öncesinde ölçülebilenlerle kısıtlanır; ayıklanan satır "ölçülemedi" (null)', () => {
    const before = plausibleMeasurements(setOf({ nasofrontal_angle: 168, nasolabial_angle: 177.9, nose_length: 40 }));
    const after = restrictMeasurements(setOf({ nasofrontal_angle: 171, nasolabial_angle: 170, nose_length: 44 }), before);
    expect(valuesOf(after)).toEqual({ nasofrontal_angle: 171, nose_length: 44 }); // 171° araçla gelen gerçek değişim
    const rows = compareMeasurements(before, after);
    expect(rows.find((r) => r.id === 'nasolabial_angle')).toMatchObject({ before: null, after: null, delta: null });
    expect(rows.find((r) => r.id === 'nasofrontal_angle')?.delta).toBeCloseTo(3, 9);
  });
});
