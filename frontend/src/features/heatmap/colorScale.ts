// Fark haritası renk ölçeği (F16). Sahip: Anıl.
// Iraksak ölçek: içe (−) mavi, dışa (+) kırmızı, 0 nötr gri; ±5 mm'de doygun (PLAN: 0–5 mm lejant).
// Duraklar eşit aralıklı, kol başına 3 adım. Mavi adımlar dataviz referans rampasından (250, 400, 600);
// kırmızılar aynı OKLCH açıklığı ve doygunluğuyla kategorik kırmızının (#ec4647) tonunda üretildi.
// Doğrulama (dataviz validate_palette.js): iki kol da açıklıkta tekdüze ve simetrik
// (L 0,952 → 0,771 → 0,636 → 0,468); aynalı adımlar renk körlüğünde ΔE ≥ 13,5, normal görüşte ≥ 18,5.
// Ara renkler OKLab'da ara değerlenir: geçiş algısal olarak düzgündür, ortada gri kalır.

export const HEATMAP_LIMIT_MM = 5;

/** −5 mm'den +5 mm'ye eşit aralıklı duraklar (sRGB). Ortadaki (0 mm) nötr gri. */
export const HEATMAP_STOPS = ['#1757ac', '#338ced', '#84b9f3', '#efefef', '#ee9b94', '#de5955', '#9d2b2c'] as const;

type Triple = [number, number, number];

const srgbToLinear = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const linearToSrgb = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
const clamp01 = (c: number) => Math.min(1, Math.max(0, c));

function hexToLinear(hex: string): Triple {
  const channel = (i: number) => srgbToLinear(parseInt(hex.slice(i, i + 2), 16) / 255);
  return [channel(1), channel(3), channel(5)];
}

function linearToHex(rgb: Triple): string {
  return `#${rgb.map((c) => Math.round(clamp01(linearToSrgb(clamp01(c))) * 255).toString(16).padStart(2, '0')).join('')}`;
}

// OKLab (Björn Ottosson, 2020).
function linearToOklab([r, g, b]: Triple): Triple {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

function oklabToLinear([L, a, b]: Triple): Triple {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    clamp01(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
    clamp01(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
    clamp01(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s),
  ];
}

const STOP_LAB = HEATMAP_STOPS.map((hex) => linearToOklab(hexToLinear(hex)));

/** Değeri ölçeğin konumuna çevirir: 0 = −5 mm, 1 = +5 mm. Sayı değilse ortası (0 mm). */
function scalePosition(valueMm: number): number {
  const value = Number.isFinite(valueMm) ? Math.min(HEATMAP_LIMIT_MM, Math.max(-HEATMAP_LIMIT_MM, valueMm)) : 0;
  return (value + HEATMAP_LIMIT_MM) / (2 * HEATMAP_LIMIT_MM);
}

function labAt(position: number): Triple {
  const t = position * (STOP_LAB.length - 1);
  const i = Math.min(STOP_LAB.length - 2, Math.floor(t));
  const f = t - i;
  const from = STOP_LAB[i];
  const to = STOP_LAB[i + 1];
  return [from[0] + (to[0] - from[0]) * f, from[1] + (to[1] - from[1]) * f, from[2] + (to[2] - from[2]) * f];
}

// 0,01 mm çözünürlüklü tablo: vertex başına renk tek bir dizi okumasıdır.
const LUT_STEPS = 1000;
const LUT = new Float32Array((LUT_STEPS + 1) * 3);
for (let k = 0; k <= LUT_STEPS; k++) LUT.set(oklabToLinear(labAt(k / LUT_STEPS)), 3 * k);

/** Değerin rengini (doğrusal sRGB: three.js vertex rengi) out[offset..offset+2]'ye yazar. Sayı değilse nötr. */
export function writeHeatmapColor(valueMm: number, out: Float32Array, offset: number): void {
  const k = 3 * Math.round(scalePosition(valueMm) * LUT_STEPS);
  out[offset] = LUT[k];
  out[offset + 1] = LUT[k + 1];
  out[offset + 2] = LUT[k + 2];
}

/** Değerin rengi, CSS için sRGB hex. */
export function heatmapCss(valueMm: number): string {
  return linearToHex(oklabToLinear(labAt(scalePosition(valueMm))));
}

/** Lejant çubuğu: haritayla aynı renkler, soldan sağa −5 → +5 mm. */
export function legendGradient(samples = 21): string {
  const stops: string[] = [];
  for (let k = 0; k < samples; k++) {
    const f = k / (samples - 1);
    stops.push(`${heatmapCss(-HEATMAP_LIMIT_MM + 2 * HEATMAP_LIMIT_MM * f)} ${Math.round(f * 1000) / 10}%`);
  }
  return `linear-gradient(to right, ${stops.join(', ')})`;
}
