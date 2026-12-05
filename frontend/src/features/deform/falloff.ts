// Ağırlık alanlarının yapı taşları (F6). Sahip: Anıl.
// Hepsi kompakt destekli: belirlenen sınırın dışında tam 0 (PDF §6.3: bölge dışında hareket yok).

/** 0→1 yumuşak geçiş; iki ucunda 1. ve 2. türev 0 (C2). Yüzeyde basamak ya da kırışık bırakmaz. */
export function smootherstep(t: number): number {
  if (t <= 0) return 0;
  if (t >= 1) return 1;
  return t * t * t * (t * (t * 6 - 15) + 10);
}

/**
 * Düz tepeli yumuşak bant: [lo, hi] aralığında 1. Aralığın altında `fallLo`, üstünde `fallHi` mesafe
 * boyunca yumuşakça 0'a iner, ötesinde 0'dır. Tek yönlü bant için lo = −∞ ya da hi = +∞ verilir.
 */
export function band(t: number, lo: number, hi: number, fallLo: number, fallHi: number = fallLo): number {
  if (t < lo) return fallLo > 0 ? smootherstep(1 - (lo - t) / fallLo) : 0;
  if (t > hi) return fallHi > 0 ? smootherstep(1 - (t - hi) / fallHi) : 0;
  return 1;
}

/** −1..1 arası yumuşak doymalı tek fonksiyon: |t| ≤ 1 içinde sin(π/2·t), dışında ±1. Genişlik araçlarının yönü. */
export function softSign(t: number): number {
  if (t >= 1) return 1;
  if (t <= -1) return -1;
  return Math.sin((Math.PI / 2) * t);
}
