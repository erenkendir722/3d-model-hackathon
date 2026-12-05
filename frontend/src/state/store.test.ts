import { beforeEach, describe, expect, it } from 'vitest';
import { canRedo, canUndo, isPristine, useEditorStore, zeroValues } from './store';

const store = () => useEditorStore.getState();

beforeEach(() => {
  useEditorStore.setState(useEditorStore.getInitialState(), true);
});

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
