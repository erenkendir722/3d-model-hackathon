import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { TOOL_IDS, TOOLS } from '../../config/tools';
import { useEditorStore, zeroValues, type ToolValues } from '../../state/store';
import {
  buildChangeJson,
  exportFileName,
  isoTurkey,
  isValidSubject,
  serializeChangeJson,
  toChangeJsonMeasurements,
  type ChangeJsonInput,
} from './changeJson';
import { MEASUREMENT_IDS, MEASUREMENTS, type MeasurementId, type MeasurementRow } from '../measure/measurements';

/** Türkiye saatiyle an (ms): ay 1–12. */
const trTime = (month: number, day: number, h: number, m: number, s: number) =>
  Date.UTC(2026, month - 1, day, h - 3, m, s);

const values = (patch: Partial<ToolValues>): ToolValues => ({ ...zeroValues(), ...patch });

const input = (patch: Partial<ChangeJsonInput> = {}): ChangeJsonInput => ({
  subject: 'kisi1',
  committed: zeroValues(),
  changeLog: [],
  generationSeconds: 23.4,
  now: trTime(12, 6, 12, 41, 5),
  ...patch,
});

const editor = () => useEditorStore.getState();

beforeEach(() => {
  useEditorStore.setState(useEditorStore.getInitialState(), true);
});

afterEach(() => vi.useRealTimers());

describe('değişiklik JSON\'u', () => {
  it('docs/change_json_schema.md örneğiyle birebir aynı (ölçümler hariç)', () => {
    const doc = buildChangeJson(
      input({
        committed: values({ dorsal_hump: -2, tip_rotation: 5 }),
        changeLog: [
          { t: trTime(12, 6, 12, 39, 51), tool: 'dorsal_hump', from: 0, to: -2 },
          { t: trTime(12, 6, 12, 40, 22), tool: 'tip_rotation', from: 0, to: 5 },
        ],
      }),
    );
    expect(doc).toEqual({
      schema_version: '1.0',
      subject: 'kisi1',
      created_at: '2026-12-06T12:41:05+03:00',
      base_model: 'kisi1_original.glb',
      units: { length: 'mm', angle: 'deg', ratio: '%' },
      generation_time_s: 23.4,
      changes: [
        { tool: 'dorsal_hump', label: 'Burun sırtı kemeri', value: -2, unit: 'mm', range: [-4, 2], reference_view: 'right90' },
        { tool: 'tip_rotation', label: 'Burun ucu kalkıklığı', value: 5, unit: 'deg', range: [-15, 15], reference_view: 'right90' },
      ],
      measurements: {},
      history: [
        { t: '2026-12-06T12:39:51+03:00', tool: 'dorsal_hump', from: 0, to: -2 },
        { t: '2026-12-06T12:40:22+03:00', tool: 'tip_rotation', from: 0, to: 5 },
      ],
    });
  });

  it('yalnız sıfır olmayan araçlar, TOOL_IDS sırasıyla', () => {
    // Kullanıcının dokunduğu sıra TOOL_IDS'ten farklı; dosyadaki sıra yine TOOL_IDS.
    const committed = values({ supratip: 1, deviation: 40, dorsal_hump: -1, tip_width: 0, radix: 0 });
    const { changes } = buildChangeJson(input({ committed }));
    expect(changes.map((c) => c.tool)).toEqual(['dorsal_hump', 'deviation', 'supratip']);
    expect(buildChangeJson(input()).changes).toEqual([]);
  });

  it('her araçta etiket, birim, aralık ve birincil referans görünüm tools.ts\'den gelir', () => {
    const committed = Object.fromEntries(TOOL_IDS.map((id) => [id, TOOLS[id].max])) as ToolValues;
    const { changes } = buildChangeJson(input({ committed }));
    expect(changes.map((c) => c.tool)).toEqual([...TOOL_IDS]);
    for (const change of changes) {
      const tool = TOOLS[change.tool];
      expect(change).toEqual({
        tool: tool.id,
        label: tool.label,
        value: tool.max,
        unit: tool.unit,
        range: [tool.min, tool.max],
        reference_view: tool.referenceViews[0],
      });
    }
    expect(changes.find((c) => c.tool === 'deviation')).toMatchObject({ unit: 'percent', range: [0, 100] });
    expect(changes.find((c) => c.tool === 'tip_rotation')?.unit).toBe('deg');
  });

  it('değerler aracın adım hassasiyetine yuvarlanır, −0 yazılmaz', () => {
    const committed = values({ dorsal_hump: 0.1 + 0.2, tip_rotation: 4.999999999, radix: -0.0000001 });
    const { changes } = buildChangeJson(input({ committed }));
    expect(changes).toHaveLength(2); // radix yuvarlanınca 0: dosyaya girmez
    expect(changes[0].value).toBe(0.3);
    expect(changes[1].value).toBe(5);
  });

  it('created_at ve history[].t makinenin saat diliminden bağımsız +03:00', () => {
    expect(isoTurkey(Date.UTC(2026, 11, 5, 22, 30, 0))).toBe('2026-12-06T01:30:00+03:00');
    expect(isoTurkey(Date.UTC(2026, 11, 6, 9, 41, 5, 999))).toBe('2026-12-06T12:41:05+03:00');
    expect(buildChangeJson(input()).created_at).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+03:00$/);
  });

  it('üretim süresi 1 ondalık; model hazır değilse null', () => {
    expect(buildChangeJson(input({ generationSeconds: 23.4567 })).generation_time_s).toBe(23.5);
    expect(buildChangeJson(input({ generationSeconds: null })).generation_time_s).toBeNull();
  });

  it('kişi kodu dosya adlarına ve base_model\'e girer', () => {
    expect(buildChangeJson(input({ subject: 'kisi3' })).base_model).toBe('kisi3_original.glb');
    expect(exportFileName('kisi2', 'originalGlb')).toBe('kisi2_original.glb');
    expect(exportFileName('kisi2', 'changes')).toBe('kisi2_changes.json');
    expect(exportFileName('kisi2', 'zip')).toBe('kisi2_original.zip');
    expect(isValidSubject('kisi1')).toBe(true);
    expect(isValidSubject('Kisi_1-b')).toBe(true);
    for (const bad of ['', 'kişi1', 'kisi 1', 'a/b', '../x', '-kisi']) expect(isValidSubject(bad)).toBe(false);
  });

  it('dosya metni şema örneğinin düzeninde: 2 boşluk girinti, her kayıt tek satır, Türkçe kaçışsız', () => {
    const doc = buildChangeJson(
      input({
        committed: values({ dorsal_hump: -2, tip_rotation: 5 }),
        changeLog: [
          { t: trTime(12, 6, 12, 39, 51), tool: 'dorsal_hump', from: 0, to: -2 },
          { t: trTime(12, 6, 12, 40, 30), tool: 'reset', from: { dorsal_hump: -2 }, to: { dorsal_hump: 0 } },
        ],
        measurements: { nose_length_mm: { before: 47.9, after: 47.6, unit: 'mm' } },
      }),
    );
    const text = serializeChangeJson(doc);
    expect(text).toBe(
      [
        '{',
        '  "schema_version": "1.0",',
        '  "subject": "kisi1",',
        '  "created_at": "2026-12-06T12:41:05+03:00",',
        '  "base_model": "kisi1_original.glb",',
        '  "units": {"length": "mm", "angle": "deg", "ratio": "%"},',
        '  "generation_time_s": 23.4,',
        '  "changes": [',
        '    {"tool": "dorsal_hump", "label": "Burun sırtı kemeri", "value": -2, "unit": "mm", "range": [-4, 2], "reference_view": "right90"},',
        '    {"tool": "tip_rotation", "label": "Burun ucu kalkıklığı", "value": 5, "unit": "deg", "range": [-15, 15], "reference_view": "right90"}',
        '  ],',
        '  "measurements": {',
        '    "nose_length_mm": {"before": 47.9, "after": 47.6, "unit": "mm"}',
        '  },',
        '  "history": [',
        '    {"t": "2026-12-06T12:39:51+03:00", "tool": "dorsal_hump", "from": 0, "to": -2},',
        '    {"t": "2026-12-06T12:40:30+03:00", "tool": "reset", "from": {"dorsal_hump": -2}, "to": {"dorsal_hump": 0}}',
        '  ]',
        '}',
        '',
      ].join('\n'),
    );
    expect(JSON.parse(text)).toEqual(doc);
    expect(new TextEncoder().encode(text).length).toBeGreaterThan(text.length); // UTF-8 çok baytlı (ı)

    const empty = serializeChangeJson(buildChangeJson(input()));
    expect(empty).toContain('  "changes": [],\n  "measurements": {},\n  "history": []\n}\n');
    expect(JSON.parse(empty).changes).toEqual([]);
  });

  it('dosya metni özel karakterli kişi kodunda da geçerli JSON', () => {
    const doc = buildChangeJson(input({ subject: 'a"b\\c' }));
    expect(JSON.parse(serializeChangeJson(doc)).subject).toBe('a"b\\c');
  });

  it('düzenleyiciyle uçtan uca: commit, geri al, ileri al ve sıfırlama kaydı', () => {
    vi.useFakeTimers();
    const at = (h: number, m: number, s: number) => vi.setSystemTime(trTime(12, 6, h, m, s));

    at(12, 0, 1);
    editor().setValue('dorsal_hump', -1.5);
    editor().setValue('dorsal_hump', -2); // sürükleme: tek kayıt, son değerle
    editor().commit();
    at(12, 0, 2);
    editor().setValue('tip_rotation', 5);
    editor().commit();
    at(12, 0, 3);
    editor().undo();
    at(12, 0, 4);
    editor().redo();
    at(12, 0, 5);
    editor().reset();

    const doc = buildChangeJson(input({ committed: editor().committed, changeLog: editor().changeLog }));
    expect(doc.changes).toEqual([]);
    expect(doc.history).toEqual([
      { t: '2026-12-06T12:00:01+03:00', tool: 'dorsal_hump', from: 0, to: -2 },
      { t: '2026-12-06T12:00:02+03:00', tool: 'tip_rotation', from: 0, to: 5 },
      { t: '2026-12-06T12:00:03+03:00', tool: 'tip_rotation', from: 5, to: 0 },
      { t: '2026-12-06T12:00:04+03:00', tool: 'tip_rotation', from: 0, to: 5 },
      {
        t: '2026-12-06T12:00:05+03:00',
        tool: 'reset',
        from: { dorsal_hump: -2, tip_rotation: 5 },
        to: { dorsal_hump: 0, tip_rotation: 0 },
      },
    ]);

    // Sıfırlamayı geri al: iki araç geri gelir, her biri ayrı kayıt.
    at(12, 0, 6);
    editor().undo();
    const after = buildChangeJson(input({ committed: editor().committed, changeLog: editor().changeLog }));
    expect(after.changes.map((c) => [c.tool, c.value])).toEqual([
      ['dorsal_hump', -2],
      ['tip_rotation', 5],
    ]);
    expect(after.history.slice(-2)).toEqual([
      { t: '2026-12-06T12:00:06+03:00', tool: 'dorsal_hump', from: 0, to: -2 },
      { t: '2026-12-06T12:00:06+03:00', tool: 'tip_rotation', from: 0, to: 5 },
    ]);
  });

  it('sürüklenmekte olan (onaylanmamış) değer dosyaya girmez', () => {
    editor().setValue('tip_width', -1);
    const doc = buildChangeJson(input({ committed: editor().committed, changeLog: editor().changeLog }));
    expect(doc.changes).toEqual([]);
    expect(doc.history).toEqual([]);
  });
});

describe('ölçümler (F15 → measurements)', () => {
  const row = (id: MeasurementId, before: number | null, after: number | null): MeasurementRow => ({
    id,
    ...MEASUREMENTS[id],
    before,
    after,
    delta: before !== null && after !== null ? after - before : null,
  });

  it('anahtar = kimlik + birim eki; goode_ratio eksiz, birimi "ratio"', () => {
    const out = toChangeJsonMeasurements([
      row('nasofrontal_angle', 128.43, 131.04),
      row('tip_projection', 28.12, 28.29),
      row('goode_ratio', 0.5712, 0.5834),
    ]);
    expect(out).toEqual({
      nasofrontal_angle_deg: { before: 128.4, after: 131, unit: 'deg' },
      tip_projection_mm: { before: 28.1, after: 28.3, unit: 'mm' },
      goode_ratio: { before: 0.57, after: 0.58, unit: 'ratio' },
    });
  });

  it('12 ölçümün anahtarları change_json_schema.md listesiyle aynı (#26 ile kesinleşen liste)', () => {
    const keys = Object.keys(toChangeJsonMeasurements(MEASUREMENT_IDS.map((id) => row(id, 1, 2))));
    expect(keys).toEqual([
      'nasofrontal_angle_deg',
      'nasolabial_angle_deg',
      'tip_projection_mm',
      'goode_ratio',
      'nose_length_mm',
      'hump_height_mm',
      'midline_deviation_mm',
      'alar_width_mm',
      'dorsum_width_mm',
      'tip_width_mm',
      'alar_base_width_mm',
      'columella_length_mm',
    ]);
  });

  it('ölçülemeyen satır yazılmaz; satır yoksa boş nesne (null değer yok)', () => {
    const out = toChangeJsonMeasurements([row('hump_height', null, 1.2), row('nose_length', 47.9, null)]);
    expect(out).toEqual({});
    expect(toChangeJsonMeasurements(null)).toEqual({});
  });

  it('buildChangeJson ölçümleri dosyaya yazar', () => {
    const measurements = toChangeJsonMeasurements([row('nose_length', 47.94, 47.61)]);
    const json = buildChangeJson({
      subject: 'kisi1',
      committed: zeroValues(),
      changeLog: [],
      generationSeconds: null,
      now: 0,
      measurements,
    });
    expect(json.measurements).toEqual({ nose_length_mm: { before: 47.9, after: 47.6, unit: 'mm' } });
  });
});
