import { beforeEach, describe, expect, it } from 'vitest';
import { useEditorStore, zeroValues } from './store';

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
});
