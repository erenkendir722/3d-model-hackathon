// Değişiklik JSON'u sözleşmesi: docs/change_json_schema.md ↔ changeJson.ts ↔ measurements.ts (MEASUREMENT_IDS).
// Doküman çalışma anında okunur (?raw, api/contract.test.ts'teki errors.py yöntemi): ölçüm anahtarı listesi, alan
// tablosu ya da örnek kodla ayrışırsa bu test kırılır. Dokümanı değiştiren PR, kodu da aynı PR'da günceller.
import { describe, expect, it } from 'vitest';
import schemaMd from '../../../../docs/change_json_schema.md?raw';
import { zeroValues } from '../../state/store';
import { MEASUREMENT_IDS, MEASUREMENTS, type MeasurementId, type MeasurementRow } from '../measure/measurements';
import { buildChangeJson, serializeChangeJson, toChangeJsonMeasurements, type Measurement } from './changeJson';

/** "## Örnek" altındaki ```json bloğu, olduğu gibi. */
function exampleText(md: string): string {
  const start = md.indexOf('```json\n');
  const end = md.indexOf('\n```', start + 1);
  return start < 0 || end < 0 ? '' : md.slice(start + '```json\n'.length, end);
}

/** Alan tablosundaki üst düzey alanlar, sırasıyla: `changes[]` → changes; `changes[].tool` gibi alt alanlar atlanır. */
function topLevelFields(md: string): string[] {
  return [...md.matchAll(/^\| `([a-z_]+)(?:\[\])?` \|/gm)].map(([, field]) => field);
}

/** "**Ölçüm anahtarları**" başlığının altındaki madde satırlarında geçen anahtarlar, sırasıyla. */
function measurementKeyList(md: string): string[] {
  const lines = md.slice(md.indexOf('**Ölçüm anahtarları**')).split('\n').slice(1);
  const bullets = lines.slice(0, lines.findIndex((line) => !line.startsWith('- ')));
  return bullets.flatMap((line) => [...line.matchAll(/`([a-z_]+)`/g)].map(([, key]) => key));
}

/** Başlıktaki "(12 ölçüm, …)" sayısı. */
function declaredCount(md: string): number | null {
  const match = /\*\*Ölçüm anahtarları\*\* \((\d+) ölçüm/.exec(md);
  return match ? Number(match[1]) : null;
}

const row = (id: MeasurementId, before: number | null, after: number | null): MeasurementRow => ({
  id,
  ...MEASUREMENTS[id],
  before,
  after,
  delta: before !== null && after !== null ? after - before : null,
});

/** Kodun her ölçüm için yazdığı anahtar (kimlik + birim eki), MEASUREMENT_IDS sırasıyla. */
const KEYS = MEASUREMENT_IDS.map((id) => Object.keys(toChangeJsonMeasurements([row(id, 1, 2)]))[0]);

const text = exampleText(schemaMd);
const example = JSON.parse(text || 'null') as {
  measurements: Record<string, Measurement>;
  [field: string]: unknown;
} | null;

describe('değişiklik JSON\'u sözleşmesi (change_json_schema.md ↔ changeJson.ts ↔ MEASUREMENT_IDS)', () => {
  it('doküman okunabiliyor: örnek, alan tablosu ve ölçüm anahtarı listesi', () => {
    expect(example).not.toBeNull();
    expect(topLevelFields(schemaMd).length).toBeGreaterThanOrEqual(9);
    expect(measurementKeyList(schemaMd).length).toBeGreaterThanOrEqual(12);
  });

  it('ölçüm anahtarı listesi, kodun 12 ölçüm için ürettiği anahtarlarla aynı ve aynı sırada', () => {
    expect(measurementKeyList(schemaMd)).toEqual(KEYS);
  });

  it('başlıktaki ölçüm sayısı MEASUREMENT_IDS ile aynı', () => {
    expect(declaredCount(schemaMd)).toBe(MEASUREMENT_IDS.length);
  });

  it('alan tablosu, buildChangeJson alanlarıyla aynı ve aynı sırada', () => {
    const doc = buildChangeJson({
      subject: 'kisi1',
      committed: zeroValues(),
      changeLog: [],
      generationSeconds: null,
      now: 0,
    });
    expect(topLevelFields(schemaMd)).toEqual(Object.keys(doc));
  });

  it('örnekteki her ölçüm bilinen bir anahtar; birimi measurements.ts ile aynı', () => {
    for (const [key, value] of Object.entries(example?.measurements ?? {})) {
      expect(KEYS, key).toContain(key);
      const id = MEASUREMENT_IDS[KEYS.indexOf(key)];
      if (id) expect(value.unit, key).toBe(MEASUREMENTS[id].unit);
    }
  });

  // Örneğin kendi girdileri: araçlar, geçmiş ve zaman örnekten; ölçümler satır olarak toChangeJsonMeasurements'tan
  // geçer (ölçülemeyen satırlar null kalır, yazılmamalı).
  const fromExample = () => {
    const at = (iso: string) => Date.parse(iso);
    const measured = example?.measurements ?? {};
    const rows = MEASUREMENT_IDS.map((id, i) => row(id, measured[KEYS[i]]?.before ?? null, measured[KEYS[i]]?.after ?? null));
    return buildChangeJson({
      subject: 'kisi1',
      committed: { ...zeroValues(), dorsal_hump: -2, tip_rotation: 5 },
      changeLog: [
        { t: at('2026-12-06T12:39:51+03:00'), tool: 'dorsal_hump', from: 0, to: -2 },
        { t: at('2026-12-06T12:40:22+03:00'), tool: 'tip_rotation', from: 0, to: 5 },
      ],
      generationSeconds: 23.4,
      now: at('2026-12-06T12:41:05+03:00'),
      measurements: toChangeJsonMeasurements(rows),
    });
  };

  it('örnek, aynı girdilerle buildChangeJson çıktısıyla aynı (ölçümler dahil)', () => {
    expect(fromExample()).toEqual(example);
  });

  it('dosya metni örnekle birebir aynı (JS sayıları "-2.0" yerine "-2" yazar; örnekteki ".0" eki yok sayılır)', () => {
    const normalized = text.replace(/(-?\d+)\.0(?=[,\]}\s])/g, '$1');
    expect(serializeChangeJson(fromExample())).toBe(`${normalized}\n`);
  });
});
