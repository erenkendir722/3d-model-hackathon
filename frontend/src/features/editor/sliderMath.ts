import type { ToolDef } from '../../config/tools';

/** Adımın ondalık basamağı (0.1 → 1, 0.5 → 1, 1 → 0): kayan nokta gürültüsü (0.30000000000000004) değerlere girmesin. */
export function stepPrecision(step: number): number {
  return Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
}

export interface ValueRange {
  min: number;
  max: number;
}

/** Bölme gürültüsü (−1 / 0.1 = −10.000000000000002) bir adım kaybettirmesin. */
const EPS = 1e-6;

/**
 * Kaydırıcı aralığı: aracın aralığı, motorun bu burun için bildirdiği sınırla (deformer.limits) daraltılır.
 * Sınır adıma içe doğru yuvarlanır: kaydırıcı değerleri adımın katı kalır ve burun gösterilen değere gerçekten
 * ulaşır. 0 her zaman aralıktadır (sıfırla).
 */
export function sliderRange(tool: Pick<ToolDef, 'min' | 'max' | 'step'>, limit?: Partial<ValueRange> | null): ValueRange {
  const { min, max, step } = tool;
  const round = (value: number) => Number(value.toFixed(stepPrecision(step)));
  const low = Number.isFinite(limit?.min) ? round(Math.ceil(limit!.min! / step - EPS) * step) : min;
  const high = Number.isFinite(limit?.max) ? round(Math.floor(limit!.max! / step + EPS) * step) : max;
  return { min: Math.min(0, Math.max(min, low)), max: Math.max(0, Math.min(max, high)) };
}
