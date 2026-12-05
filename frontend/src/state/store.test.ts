import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { TOOL_IDS, TOOLS } from '../config/tools';
import { canRedo, canUndo, isPristine, useEditorStore, zeroValues } from './store';

const store = () => useEditorStore.getState();

beforeEach(() => {
  useEditorStore.setState(useEditorStore.getInitialState(), true);
});

afterEach(() => vi.useRealTimers());

describe('düzenleyici durumu', () => {
  it('commit → geri al → ileri al', () => {
    store().setValue('dorsal_hump', -2);
    store().commit();
    store().setValue('tip_rotation', 5);
    store().commit();
    store().undo();
    expect(store().values.tip_rotation).toBe(0);
    expect(store().values.dorsal_hump).toBe(-2);
    store().redo();
    expect(store().values.tip_rotation).toBe(5);
  });

  it('değişiklik yoksa geçmişe eklemez', () => {
    store().commit();
    expect(store().past).toHaveLength(0);
  });

  it('yeni değişiklik ileri al yığınını temizler', () => {
    store().setValue('radix', 1);
    store().commit();
    store().undo();
    store().setValue('radix', 2);
    store().commit();
    expect(store().future).toHaveLength(0);
  });

  it('sıfırla geri alınabilir', () => {
    store().setValue('tip_width', -1.5);
    store().commit();
    store().reset();
    expect(store().values).toEqual(zeroValues());
    store().undo();
    expect(store().values.tip_width).toBe(-1.5);
  });

  it('düğme durumları: geri al / ileri al / sıfırla', () => {
    expect(canUndo(store())).toBe(false);
    expect(canRedo(store())).toBe(false);
    expect(isPristine(store())).toBe(true);

    store().setValue('tip_width', -1); // sürükleniyor, henüz onaylanmadı
    expect(canUndo(store())).toBe(true);
    expect(isPristine(store())).toBe(false);

    store().commit();
    store().undo();
    expect(canRedo(store())).toBe(true);
    expect(isPristine(store())).toBe(true);

    store().redo();
    store().reset();
    expect(isPristine(store())).toBe(true);
    expect(canUndo(store())).toBe(true); // sıfırlama da geri alınabilir
  });
});

describe('değişiklik kaydı (history)', () => {
  it('commit, geri al ve ileri al zaman damgasıyla kaydedilir', () => {
    vi.useFakeTimers();
    vi.setSystemTime(1_000);
    store().setValue('dorsal_hump', -2);
    store().commit();
    vi.setSystemTime(2_000);
    store().undo();
    vi.setSystemTime(3_000);
    store().redo();
    expect(store().changeLog).toEqual([
      { t: 1_000, tool: 'dorsal_hump', from: 0, to: -2 },
      { t: 2_000, tool: 'dorsal_hump', from: -2, to: 0 },
      { t: 3_000, tool: 'dorsal_hump', from: 0, to: -2 },
    ]);
  });

  it('onaylanmamış sürükleme, boş commit ve boş ileri al kayda girmez', () => {
    store().setValue('radix', 1);
    store().undo(); // geçmiş yok: yalnız sürükleme geri alınır
    store().commit();
    store().redo();
    expect(store().values.radix).toBe(0);
    expect(store().changeLog).toEqual([]);
  });

  it('sıfırlama tek kayıttır; zaten sıfırsa kayıt yazılmaz', () => {
    store().setValue('tip_width', -1.5);
    store().setValue('deviation', 40);
    store().commit();
    store().reset();
    store().reset();
    const log = store().changeLog;
    expect(log.map((e) => e.tool)).toEqual(['tip_width', 'deviation', 'reset']);
    expect(log[2]).toMatchObject({ tool: 'reset', from: { tip_width: -1.5, deviation: 40 }, to: { tip_width: 0, deviation: 0 } });
  });

  it('sıfırlamayı geri almak değişen her araç için ayrı kayıt yazar', () => {
    store().setValue('tip_width', -1.5);
    store().setValue('deviation', 40);
    store().commit();
    store().reset();
    store().undo();
    expect(store().changeLog.slice(-2)).toMatchObject([
      { tool: 'tip_width', from: 0, to: -1.5 },
      { tool: 'deviation', from: 0, to: 40 },
    ]);
  });
});

describe('motor kısıtları (setConstraints)', () => {
  const ALL_BUT_DEVIATION = TOOL_IDS.filter((id) => id !== 'deviation');

  it('kemeri az olan burun: kaydırıcı −4 istese de değer sınırda kalır, kayda sınır yazılır', () => {
    store().setConstraints({ limits: { dorsal_hump: { min: -1, max: 2 } }, tools: TOOL_IDS });
    expect(store().ranges.dorsal_hump).toEqual({ min: -1, max: 2 });
    store().setValue('dorsal_hump', -4);
    store().commit();
    expect(store().committed.dorsal_hump).toBe(-1);
    expect(store().changeLog.at(-1)).toMatchObject({ tool: 'dorsal_hump', from: 0, to: -1 });
  });

  it('listede olmayan araç pasif: değer almaz', () => {
    store().setConstraints({ limits: {}, tools: ALL_BUT_DEVIATION });
    expect(store().available.deviation).toBe(false);
    expect(store().available.dorsal_hump).toBe(true);
    store().setValue('deviation', 3);
    expect(store().values.deviation).toBe(0);
  });

  it('sınır sonradan gelirse değerler, geçmiş ve kayıt yeni aralığa uyar', () => {
    store().setValue('dorsal_hump', -3);
    store().commit();
    store().setValue('deviation', 2);
    store().commit();
    store().setConstraints({ limits: { dorsal_hump: { min: -1 } }, tools: ALL_BUT_DEVIATION });
    expect(store().values).toMatchObject({ dorsal_hump: -1, deviation: 0 });
    expect(store().committed).toMatchObject({ dorsal_hump: -1, deviation: 0 });
    expect(store().past.every((v) => v.dorsal_hump >= -1 && v.deviation === 0)).toBe(true);
    expect(store().changeLog.slice(-2)).toMatchObject([
      { tool: 'dorsal_hump', from: -3, to: -1 },
      { tool: 'deviation', from: 2, to: 0 },
    ]);
  });

  it('motor yoksa (null) varsayılan aralıklar; aralığı tek noktaya inen araç pasif', () => {
    store().setConstraints({ limits: {}, tools: [] });
    expect(TOOL_IDS.every((id) => !store().available[id])).toBe(true);
    store().setConstraints(null);
    expect(TOOL_IDS.every((id) => store().available[id])).toBe(true);
    expect(store().ranges.dorsal_hump).toEqual({ min: TOOLS.dorsal_hump.min, max: TOOLS.dorsal_hump.max });
    store().setConstraints({ limits: { tip_width: { min: 0, max: 0 } }, tools: TOOL_IDS });
    expect(store().available.tip_width).toBe(false);
  });

  it('yeni iş (store sıfırlanınca) kısıtlar da sıfırlanır', () => {
    store().setConstraints({ limits: { dorsal_hump: { min: -1 } }, tools: [] });
    useEditorStore.setState(useEditorStore.getInitialState(), true);
    expect(store().available.dorsal_hump).toBe(true);
    expect(store().ranges.dorsal_hump.min).toBe(TOOLS.dorsal_hump.min);
  });
});

describe('ölçüm satırları (değişiklik JSON\'u için)', () => {
  const rows = [
    { id: 'nose_length', unit: 'mm', view: 'profile', before: 47.9, after: 47.6, delta: -0.3 },
  ] as const;

  it('görüntüleyici ekrandan kalkarken gelen null son satırları silmez', () => {
    store().setMeasurementRows(rows);
    store().setMeasurementRows(null);
    expect(store().measurementRows).toBe(rows);
  });

  it('yeni iş (store sıfırlanınca) satırlar temizlenir', () => {
    store().setMeasurementRows(rows);
    useEditorStore.setState(useEditorStore.getInitialState(), true);
    expect(store().measurementRows).toBeNull();
  });
});
