// shared/flame_regions.json sözleşmesi (FLAME 2023, 5023 vertex). Sahip: Anıl.
// Kaynak Ayhan'ın otomatik önerisi; burada yapı ve sol–sağ simetrisi sınanır (konumlar şablonda doğrulandı).
import { describe, expect, it } from 'vitest';
import text from '../../../../shared/flame_regions.json?raw';
import { FLAME_LANDMARKS, FLAME_VERTEX_COUNT } from './flameLandmarks';

interface FlameRegions {
  schema_version: string;
  topology: string;
  regions: Record<string, number[]>;
  landmarks: Record<string, number>;
  mirror_map: number[];
}

const VERTEX_COUNT = 5023;
const REGIONS = [
  'nose_all', 'radix', 'dorsum', 'supratip', 'tip_lobule', 'columella',
  'alar_left', 'alar_right', 'alar_base_left', 'alar_base_right', 'sidewall_left', 'sidewall_right',
];
const MIDLINE_REGIONS = ['nose_all', 'radix', 'dorsum', 'supratip', 'tip_lobule', 'columella'];
const MIDLINE_LANDMARKS = [
  'glabella', 'nasion', 'rhinion', 'supratip', 'pronasale', 'columella_point', 'subnasale', 'labrale_superius',
];
const PAIRED = ['alare', 'alar_crease', 'subalare'];
const data = JSON.parse(text) as FlameRegions;
const isVertex = (v: unknown) => Number.isInteger(v) && (v as number) >= 0 && (v as number) < VERTEX_COUNT;

describe('shared/flame_regions.json', () => {
  it('şema iskeletiyle aynı anahtarlar; bütün indeksler FLAME vertex\'i', () => {
    expect(data.schema_version).toBe('0.1');
    expect(data.topology).toContain(String(VERTEX_COUNT));
    expect(Object.keys(data.regions).sort()).toEqual([...REGIONS].sort());
    expect(Object.keys(data.landmarks).sort()).toEqual(
      [...MIDLINE_LANDMARKS, ...PAIRED.flatMap((p) => [`${p}_left`, `${p}_right`])].sort(),
    );
    for (const [name, list] of Object.entries(data.regions)) {
      expect(list.length, name).toBeGreaterThan(0);
      expect(list.every(isVertex), name).toBe(true);
      expect(list.every((v, i) => i === 0 || list[i - 1] < v), `${name} sıralı ve tekrarsız`).toBe(true);
    }
    expect(Object.values(data.landmarks).every(isVertex)).toBe(true);
    expect(data.mirror_map).toHaveLength(VERTEX_COUNT);
    expect(data.mirror_map.every(isVertex)).toBe(true);
  });

  it('alt bölgeler nose_all içinde', () => {
    const nose = new Set(data.regions.nose_all);
    for (const [name, list] of Object.entries(data.regions)) expect(list.filter((v) => !nose.has(v)), name).toEqual([]);
  });

  it('simetri: burunda ayna eşlemesi kendine döner; sol bölge ve noktaların aynası sağdakiler', () => {
    const m = data.mirror_map;
    expect(data.regions.nose_all.filter((v) => m[m[v]] !== v)).toEqual([]);
    for (const name of MIDLINE_REGIONS) {
      const set = new Set(data.regions[name]);
      expect(data.regions[name].filter((v) => !set.has(m[v])), `${name} aynaya göre kapalı`).toEqual([]);
    }
    for (const part of ['alar', 'alar_base', 'sidewall']) {
      const mirrored = data.regions[`${part}_left`].map((v) => m[v]).sort((a, b) => a - b);
      expect(mirrored, part).toEqual(data.regions[`${part}_right`]);
    }
    for (const name of MIDLINE_LANDMARKS) expect(m[data.landmarks[name]], name).toBe(data.landmarks[name]);
    for (const part of PAIRED) expect(m[data.landmarks[`${part}_left`]], part).toBe(data.landmarks[`${part}_right`]);
  });

  it('flameLandmarks.ts JSON ile aynı (uygulama indeksleri oradan okur)', () => {
    expect(FLAME_VERTEX_COUNT).toBe(VERTEX_COUNT);
    expect({ ...FLAME_LANDMARKS }).toEqual(data.landmarks);
  });

  it('pivot noktaları backend ile aynı (metadata.pivot: nasion 3560, pronasale 3564, subnasale 3507)', () => {
    expect([data.landmarks.nasion, data.landmarks.pronasale, data.landmarks.subnasale]).toEqual([3560, 3564, 3507]);
  });
});
