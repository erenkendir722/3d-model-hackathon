import { describe, expect, it } from 'vitest';
import type { PhotoSlot } from '../../api/types';
import { FALLBACK_ORDER, isVideoFile, moveEntry, planBulkAssignment, type BulkItem, type BulkSlot } from './bulkAssign';

const photo = (item: string, detectedView: PhotoSlot | null = null): BulkItem<string> => ({ item, kind: 'photo', detectedView });
const video = (item: string): BulkItem<string> => ({ item, kind: 'video', detectedView: null });
const placed = (plan: ReturnType<typeof planBulkAssignment<string>>) =>
  Object.fromEntries(plan.assignments.map((a) => [a.slot, a.item]));

describe('toplu bırakma ataması', () => {
  it('açısı tanınan fotoğraf kendi alanına, video video alanına gider', () => {
    const plan = planBulkAssignment([
      photo('sol.jpg', 'left45'),
      video('v.mov'),
      photo('on.jpg', 'front'),
      photo('sagprofil.jpg', 'right90'),
      photo('sag.jpg', 'right45'),
    ]);
    expect(placed(plan)).toEqual({ left45: 'sol.jpg', video: 'v.mov', front: 'on.jpg', right90: 'sagprofil.jpg', right45: 'sag.jpg' });
    expect(plan.assignments.find((a) => a.item === 'on.jpg')?.via).toBe('detected');
    expect(plan.leftovers).toEqual([]);
  });

  it('açısı tanınmayanlar boş alanlara front, right45, left45, right90, left90 sırasıyla yerleşir', () => {
    expect(FALLBACK_ORDER).toEqual(['front', 'right45', 'left45', 'right90', 'left90']);
    const plan = planBulkAssignment([photo('a'), photo('b'), photo('c'), photo('d'), photo('e')]);
    expect(placed(plan)).toEqual({ front: 'a', right45: 'b', left45: 'c', right90: 'd', left90: 'e' });
    expect(plan.assignments.every((a) => a.via === 'fallback')).toBe(true);
  });

  it('tanınanlar önce yerini alır; tanınmayan, alınmış alanı atlar (bırakma sırasından bağımsız)', () => {
    const plan = planBulkAssignment([photo('x'), photo('on', 'front'), photo('y'), photo('sag', 'right45')]);
    expect(placed(plan)).toEqual({ front: 'on', right45: 'sag', left45: 'x', right90: 'y' });
  });

  it('aynı açıdan ikinci fotoğraf sıradaki boş alana düşer', () => {
    const plan = planBulkAssignment([photo('on1', 'front'), photo('on2', 'front')]);
    expect(placed(plan)).toEqual({ front: 'on1', right45: 'on2' });
    expect(plan.assignments[1].via).toBe('fallback');
  });

  it('zaten dolu alanlar sırada atlanır; tanınan açı ise dolu alanın yerine geçer', () => {
    const occupied = new Set<BulkSlot>(['front', 'left45']);
    const plan = planBulkAssignment([photo('a'), photo('sol-yeni', 'left45'), photo('b')], occupied);
    expect(placed(plan)).toEqual({ left45: 'sol-yeni', right45: 'a', right90: 'b' });
  });

  it('yer kalmazsa ve ikinci video gelirse artakalanlar bildirilir', () => {
    const plan = planBulkAssignment([photo('1'), photo('2'), photo('3'), photo('4'), photo('5'), photo('6'), video('v1'), video('v2')]);
    expect(plan.assignments).toHaveLength(6);
    expect(plan.leftovers).toEqual(['v2', '6']);
  });

  it('video tanıma: MIME türü ya da uzantı', () => {
    expect(isVideoFile({ type: 'video/quicktime', name: 'a.bin' })).toBe(true);
    expect(isVideoFile({ type: '', name: 'IMG_0001.MOV' })).toBe(true);
    expect(isVideoFile({ type: 'image/jpeg', name: 'a.jpg' })).toBe(false);
  });
});

describe('kartın "Taşı" menüsü', () => {
  type Slots = Partial<Record<PhotoSlot, string>>;

  it('boş alana taşır', () => {
    const slots: Slots = { front: 'a', right45: 'b' };
    expect(moveEntry(slots, 'right45', 'left90')).toEqual({ front: 'a', left90: 'b' });
  });

  it('dolu alana taşınınca iki fotoğraf yer değiştirir', () => {
    const slots: Slots = { front: 'a', right45: 'b' };
    expect(moveEntry(slots, 'front', 'right45')).toEqual({ front: 'b', right45: 'a' });
  });

  it('aynı alan ya da boş kaynakta değişiklik yok', () => {
    const slots: Slots = { front: 'a' };
    expect(moveEntry(slots, 'front', 'front')).toBe(slots);
    expect(moveEntry(slots, 'left45', 'front')).toBe(slots);
  });
});
