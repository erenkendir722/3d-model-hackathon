import { describe, expect, it } from 'vitest';
import { TOOL_IDS, TOOLS, formatToolValue } from './tools';

describe('araç tablosu (PDF §6)', () => {
  it('12 araç, ilk 6 temel', () => {
    expect(TOOL_IDS).toHaveLength(12);
    expect(TOOL_IDS.slice(0, 6).every((id) => TOOLS[id].level === 'basic')).toBe(true);
    expect(TOOL_IDS.filter((id) => TOOLS[id].level === 'basic')).toHaveLength(6);
  });

  it('her aracın aralığı 0 içerir ve referans görünümü var', () => {
    for (const id of TOOL_IDS) {
      const tool = TOOLS[id];
      expect(tool.id).toBe(id);
      expect(tool.min).toBeLessThanOrEqual(0);
      expect(tool.max).toBeGreaterThanOrEqual(0);
      expect(tool.min).toBeLessThan(tool.max);
      expect(tool.step).toBeGreaterThan(0);
      expect(tool.referenceViews.length).toBeGreaterThan(0);
    }
  });

  it('yalnız eğrilik düzeltme asimetrik', () => {
    expect(TOOL_IDS.filter((id) => !TOOLS[id].symmetric)).toEqual(['deviation']);
  });

  it('değer etiketi birim içerir', () => {
    expect(formatToolValue(TOOLS.dorsal_hump, -2)).toMatch(/2,0 mm$/);
    expect(formatToolValue(TOOLS.tip_rotation, 5)).toBe('+5,0°');
    expect(formatToolValue(TOOLS.deviation, 40)).toBe('%40');
  });
});
