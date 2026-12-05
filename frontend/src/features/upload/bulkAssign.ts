// Toplu bırakma (PLAN 01:00–02:30): bırakılan dosyaların alanlara atanması. Saf fonksiyonlar, vitest ile test edilir.
// Sahip: Arda. Açıyı backend tahmin eder (validatePhoto slot'suz → detected_view).
import type { PhotoSlot } from '../../api/types';

export type BulkSlot = PhotoSlot | 'video';

/** Açısı tanınamayan (ya da tanınan alanı bu bırakmada dolmuş) fotoğraflar boş alanlara bu sırayla yerleşir. */
export const FALLBACK_ORDER: readonly PhotoSlot[] = ['front', 'right45', 'left45', 'right90', 'left90'];

export interface BulkItem<T> {
  item: T;
  kind: 'photo' | 'video';
  /** Slot'suz kontrolün tahmin ettiği açı; tanınamadıysa ya da videoysa null. */
  detectedView: PhotoSlot | null;
}

export interface BulkAssignment<T> {
  slot: BulkSlot;
  item: T;
  /** detected: tanınan açının alanı (kontrol sonucu yeniden kullanılır); fallback: sıradaki boş alan. */
  via: 'detected' | 'fallback' | 'video';
}

export interface BulkPlan<T> {
  assignments: BulkAssignment<T>[];
  /** Yer kalmayanlar (6. fotoğraf, 2. video…): kullanıcıya adlarıyla bildirilir. */
  leftovers: T[];
}

/**
 * Bırakma sırası korunur. 1) İlk video video alanına. 2) Açısı tanınan fotoğraf o alana (doluysa yenisi
 * yerine geçer; aynı açıdan ikincisi sıraya düşer). 3) Kalanlar FALLBACK_ORDER'daki ilk boş alana:
 * zaten dolu (`occupied`) ya da bu bırakmada alınmış alanlar atlanır.
 */
export function planBulkAssignment<T>(
  items: readonly BulkItem<T>[],
  occupied: ReadonlySet<BulkSlot> = new Set(),
): BulkPlan<T> {
  const taken = new Set<BulkSlot>();
  const assignments: BulkAssignment<T>[] = [];
  const leftovers: T[] = [];
  const unplaced: T[] = [];

  for (const { item, kind, detectedView } of items) {
    if (kind === 'video') {
      if (taken.has('video')) {
        leftovers.push(item);
      } else {
        taken.add('video');
        assignments.push({ slot: 'video', item, via: 'video' });
      }
    } else if (detectedView && !taken.has(detectedView)) {
      taken.add(detectedView);
      assignments.push({ slot: detectedView, item, via: 'detected' });
    } else {
      unplaced.push(item);
    }
  }

  for (const item of unplaced) {
    const free = FALLBACK_ORDER.find((slot) => !taken.has(slot) && !occupied.has(slot));
    if (free === undefined) {
      leftovers.push(item);
    } else {
      taken.add(free);
      assignments.push({ slot: free, item, via: 'fallback' });
    }
  }
  return { assignments, leftovers };
}

/** Kartın "Taşı" menüsü: hedef doluysa iki fotoğraf yer değiştirir. Aynı alan ya da boş kaynak: değişiklik yok. */
export function moveEntry<K extends string, T>(
  slots: Partial<Record<K, T>>,
  from: K,
  to: K,
): Partial<Record<K, T>> {
  const moving = slots[from];
  if (from === to || moving === undefined) return slots;
  const next: Partial<Record<K, T>> = { ...slots, [to]: moving };
  const displaced = slots[to];
  if (displaced === undefined) delete next[from];
  else next[from] = displaced;
  return next;
}

const VIDEO_NAME = /\.(mp4|mov|m4v)$/i;

export const isVideoFile = (file: Pick<File, 'type' | 'name'>): boolean =>
  file.type.startsWith('video/') || VIDEO_NAME.test(file.name);
