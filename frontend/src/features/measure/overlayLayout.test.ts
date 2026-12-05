import { describe, expect, it } from 'vitest';
import { VIEW_PRESETS, cameraPosition } from '../../three/cameraPresets';
import { classifyView, placeLabels, type LabelBox } from './overlayLayout';

describe('ölçüm katmanı: görünüm', () => {
  it('6 standart görünüm doğru sınıflanır; ±45° ara açıdır', () => {
    const viewOf = (id: keyof typeof VIEW_PRESETS) => classifyView(...cameraPosition(VIEW_PRESETS[id], 0.6));
    expect(viewOf('front')).toBe('front');
    expect(viewOf('right90')).toBe('profile');
    expect(viewOf('left90')).toBe('profile');
    expect(viewOf('bottom')).toBe('bottom');
    expect(viewOf('right45')).toBeNull();
    expect(viewOf('left45')).toBeNull();
  });

  it('görünüme 30°ye kadar yakın açılar o görünüm sayılır', () => {
    expect(classifyView(...cameraPosition({ azimuthDeg: 25, elevationDeg: 10 }, 0.6))).toBe('front');
    expect(classifyView(...cameraPosition({ azimuthDeg: 70, elevationDeg: 0 }, 0.6))).toBe('profile');
    expect(classifyView(...cameraPosition({ azimuthDeg: 0, elevationDeg: -55 }, 0.6))).toBeNull();
    expect(classifyView(0, 0, 0)).toBeNull();
  });
});

describe('ölçüm katmanı: etiket yerleşimi', () => {
  const box = (x: number, y: number): LabelBox => ({ x, y, width: 60, height: 20 });
  const overlap = (a: LabelBox, b: LabelBox) =>
    Math.abs(a.x - b.x) * 2 < a.width + b.width && Math.abs(a.y - b.y) * 2 < a.height + b.height;

  it('çakışmayan etiketler yerinde kalır', () => {
    const boxes = [box(0, 0), box(100, 0), box(0, 40)];
    expect(placeLabels(boxes)).toEqual(boxes);
  });

  it('çakışan etiketler aşağı kayar, dikey sıraları korunur, hiçbiri üst üste binmez', () => {
    // Girdi sırası ekrandaki sıradan farklı: alttaki önce gelse de üstteki yerinde kalır.
    const input = [box(10, 13), box(0, 0), box(-5, 2), box(5, -3)];
    const placed = placeLabels(input);
    expect(placed[3].y).toBe(-3); // en üstteki kıpırdamaz
    const order = (boxes: LabelBox[]) => boxes.map((_, k) => k).sort((a, b) => boxes[a].y - boxes[b].y);
    expect(order(placed)).toEqual(order(input));
    for (let a = 0; a < placed.length; a++) {
      for (let b = a + 1; b < placed.length; b++) expect(overlap(placed[a], placed[b]), `${a}-${b}`).toBe(false);
    }
    expect(placed.map((p) => p.x)).toEqual([10, 0, -5, 5]); // yalnız dikeyde kayar
  });
});
