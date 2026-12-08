import { describe, expect, it } from 'vitest';
import { COMPONENT_KEYS, missingComponents } from './health';
import type { ComponentKey, ComponentStatus } from './types';

const status = (ok: boolean): ComponentStatus => ({ ok, detail: ok ? 'dosya' : 'yok' });

describe('sağlık yanıtında eksik bileşenler', () => {
  it('hepsi hazırsa boş', () => {
    const components = Object.fromEntries(COMPONENT_KEYS.map((key) => [key, status(true)]));
    expect(missingComponents({ components })).toEqual([]);
  });

  it('eksikler sözleşme sırasıyla döner', () => {
    const components: Partial<Record<ComponentKey, ComponentStatus>> = {
      yolo_pose: status(false),
      pipeline: status(true),
      flame: status(false),
    };
    expect(missingComponents({ components })).toEqual(['flame', 'yolo_pose']);
  });

  it('yanıtta olmayan bileşen ya da yanıtın kendisi yoksa eksik sayılmaz (eski sunucu)', () => {
    expect(missingComponents({ components: {} })).toEqual([]);
    expect(missingComponents(null)).toEqual([]);
    expect(missingComponents(undefined)).toEqual([]);
  });
});
