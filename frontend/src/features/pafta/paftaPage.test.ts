import { describe, expect, it } from 'vitest';
import { tr } from '../../i18n/tr';
import { zeroValues } from '../../state/store';
import { VIEW_IDS } from '../../three/cameraPresets';
import { MEASUREMENTS, type MeasurementId, type MeasurementRow } from '../measure/measurements';
import { PAGE, paftaContent, paftaLayout, type PaftaContentInput, type Rect } from './paftaPage';

const inside = (r: Rect) =>
  r.x >= 0 && r.y >= 0 && r.width > 0 && r.height > 0 && r.x + r.width <= PAGE.width && r.y + r.height <= PAGE.height;
const overlaps = (a: Rect, b: Rect) =>
  a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;

const row = (id: MeasurementId, before: number | null, after: number | null): MeasurementRow => ({
  id,
  ...MEASUREMENTS[id],
  before,
  after,
  delta: before !== null && after !== null ? after - before : null,
});

const input = (patch: Partial<PaftaContentInput> = {}): PaftaContentInput => ({
  subject: 'kisi1',
  now: Date.UTC(2026, 11, 5, 22, 12, 0), // Türkiye saatiyle 6 Aralık 01:12
  views: VIEW_IDS,
  committed: zeroValues(),
  measurementRows: null,
  generationSeconds: 23.4,
  ...patch,
});

describe('pafta yerleşimi', () => {
  const layout = paftaLayout(VIEW_IDS.length);
  const all = [layout.header, ...layout.columnLabels, ...layout.before, ...layout.after, layout.changes, layout.measurements, layout.footer];

  it('sayfa A4 yatay oranında', () => {
    expect(PAGE.width / PAGE.height).toBeCloseTo(297 / 210, 2);
  });

  it('her alan sayfanın içinde', () => {
    for (const rect of all) expect(inside(rect), JSON.stringify(rect)).toBe(true);
  });

  it('hiçbir alan ötekiyle üst üste binmez', () => {
    for (let i = 0; i < all.length; i++)
      for (let j = i + 1; j < all.length; j++) expect(overlaps(all[i], all[j]), `${i} × ${j}`).toBe(false);
  });

  it('kareler kare; ÖNCESİ ile SONRASI aynı sütunda, ÖNCESİ üstte', () => {
    layout.before.forEach((before, i) => {
      const after = layout.after[i];
      expect(before.width).toBe(before.height);
      expect(after).toMatchObject({ x: before.x, width: before.width, height: before.height });
      expect(after.y).toBeGreaterThan(before.y);
    });
  });

  it('tablolar 12 satır sığacak kadar yüksek (başlık + sütun adları + 12 × 40 px)', () => {
    expect(layout.measurements.height).toBeGreaterThanOrEqual(50 + 40 + 12 * 40);
    expect(layout.changes.height).toBe(layout.measurements.height);
  });
});

describe('pafta içeriği', () => {
  it('başlık, kişi kodu ve Türkiye saatiyle tarih', () => {
    const content = paftaContent(input());
    expect(content.title).toBe(`${tr.app.title}: ${tr.pafta.title}`);
    expect(content.subtitle).toBe('kisi1 · 6 Aralık 2026 01:12');
  });

  it('sütunlar görünüm adları, karelerin sırasıyla', () => {
    expect(paftaContent(input()).columns).toEqual(VIEW_IDS.map((view) => tr.viewer.views[view]));
  });

  it('değişiklikler: yalnız sıfır olmayan araçlar, etiket ve biçimli değer', () => {
    const content = paftaContent(input({ committed: { ...zeroValues(), dorsal_hump: -2, tip_rotation: 5 } }));
    expect(content.changes).toEqual([
      { label: 'Burun sırtı kemeri', value: '-2,0 mm' },
      { label: 'Burun ucu kalkıklığı', value: '+5,0°' },
    ]);
    expect(paftaContent(input()).changes).toEqual([]);
  });

  it('ölçümler: ad, öncesi, sonrası, işaretli fark; ölçülemeyen değer "—"', () => {
    const content = paftaContent(
      input({ measurementRows: [row('nose_length', 47.94, 47.61), row('hump_height', null, 1.2)] }),
    );
    expect(content.measurements).toEqual([
      { name: tr.measure.names.nose_length, before: '47,9 mm', after: '47,6 mm', delta: '-0,3 mm' },
      { name: tr.measure.names.hump_height, before: '—', after: '1,2 mm', delta: '—' },
    ]);
  });

  it('ölçüm satırı yoksa (FLAME değil) null', () => {
    expect(paftaContent(input({ measurementRows: null })).measurements).toBeNull();
    expect(paftaContent(input({ measurementRows: [] })).measurements).toBeNull();
  });

  it('alt satır: model dosyası ve üretim süresi; süre yoksa yalnız model', () => {
    expect(paftaContent(input()).footer).toBe('Model: kisi1_original.glb · Üretim süresi: 23,4 sn');
    expect(paftaContent(input({ generationSeconds: null })).footer).toBe('Model: kisi1_original.glb');
  });
});
