/** Adımın ondalık basamağı (0.1 → 1, 0.5 → 1, 1 → 0): kayan nokta gürültüsü (0.30000000000000004) değerlere girmesin. */
export function stepPrecision(step: number): number {
  return Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
}
