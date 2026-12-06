// 12 burun aracı (PDF §6). Paylaşılan sözleşme: değişiklik önce gruba duyurulur. Sahip: Anıl.
// İşaret kuralları ve birimler: docs/conventions.md. Değer = en büyük yer değiştirme (mm) ya da açı (°);
// genişlik araçlarında toplam genişlik değişimi (her tarafa değer/2).

import type { ViewId } from '../three/cameraPresets';

export const TOOL_IDS = [
  'dorsal_hump',
  'tip_projection',
  'tip_rotation',
  'tip_width',
  'alar_base_width',
  'dorsum_width',
  'radix',
  'nose_length',
  'columella',
  'alar_flare',
  'deviation',
  'supratip',
] as const;

export type ToolId = (typeof TOOL_IDS)[number];
export type ToolUnit = 'mm' | 'deg' | 'percent';
export type ToolLevel = 'basic' | 'extra';

export interface ToolDef {
  id: ToolId;
  label: string;
  description: string;
  unit: ToolUnit;
  min: number;
  max: number;
  step: number;
  level: ToolLevel;
  /** İlki birincil referans görünüm (F7: araç seçilince kamera buraya geçer). */
  referenceViews: readonly ViewId[];
  /** Simetrik araçlar iki tarafı eşit etkiler (PDF §6.3); yalnız eğrilik düzeltme asimetrik. */
  symmetric: boolean;
}

export const TOOLS: Record<ToolId, ToolDef> = {
  dorsal_hump: {
    id: 'dorsal_hump',
    label: 'Burun sırtı kemeri',
    description: 'Sırttaki kemeri azaltır (−) ya da artırır (+).',
    unit: 'mm', min: -4, max: 2, step: 0.1, level: 'basic',
    referenceViews: ['right90'], symmetric: true,
  },
  tip_projection: {
    id: 'tip_projection',
    label: 'Burun ucu çıkıklığı',
    description: 'Burun ucunu yüzden uzaklaştırır (+) ya da yaklaştırır (−).',
    unit: 'mm', min: -4, max: 4, step: 0.1, level: 'basic',
    referenceViews: ['right90', 'bottom'], symmetric: true,
  },
  tip_rotation: {
    id: 'tip_rotation',
    label: 'Burun ucu kalkıklığı',
    description: 'Burun ucunu yukarı (+) ya da aşağı (−) döndürür.',
    unit: 'deg', min: -15, max: 15, step: 0.5, level: 'basic',
    referenceViews: ['right90'], symmetric: true,
  },
  tip_width: {
    id: 'tip_width',
    label: 'Burun ucu genişliği',
    description: 'Burun ucunu daraltır (−) ya da genişletir (+).',
    unit: 'mm', min: -3, max: 1, step: 0.1, level: 'basic',
    referenceViews: ['front', 'bottom'], symmetric: true,
  },
  alar_base_width: {
    id: 'alar_base_width',
    label: 'Kanat tabanı genişliği',
    description:
      'Burun kanatlarının tabanını daraltır (−) ya da genişletir (+). Kanatların en geniş yeri (al–al) değişmez; onu ' +
      '"Kanat açıklığı" ayarlar.',
    unit: 'mm', min: -4, max: 2, step: 0.1, level: 'basic',
    referenceViews: ['front', 'bottom'], symmetric: true,
  },
  dorsum_width: {
    id: 'dorsum_width',
    label: 'Burun sırtı genişliği',
    description: 'Burun sırtını daraltır (−) ya da genişletir (+).',
    unit: 'mm', min: -2, max: 2, step: 0.1, level: 'basic',
    referenceViews: ['front'], symmetric: true,
  },
  radix: {
    id: 'radix',
    label: 'Burun kökü',
    description: 'Gözler arasındaki burun kökünü yükseltir (+) ya da alçaltır (−).',
    unit: 'mm', min: -3, max: 3, step: 0.1, level: 'extra',
    referenceViews: ['right90'], symmetric: true,
  },
  nose_length: {
    id: 'nose_length',
    label: 'Burun uzunluğu',
    description: 'Burnu uzatır (+) ya da kısaltır (−).',
    unit: 'mm', min: -5, max: 5, step: 0.1, level: 'extra',
    referenceViews: ['right90'], symmetric: true,
  },
  columella: {
    id: 'columella',
    label: 'Delikler arası köprü',
    description: 'Kolumellayı aşağı indirir (+, daha görünür) ya da yukarı kaldırır (−).',
    unit: 'mm', min: -3, max: 3, step: 0.1, level: 'extra',
    referenceViews: ['right90', 'bottom'], symmetric: true,
  },
  alar_flare: {
    id: 'alar_flare',
    label: 'Kanat açıklığı',
    description: 'Kanatların dışa açıklığını artırır (+) ya da azaltır (−).',
    unit: 'mm', min: -2, max: 2, step: 0.1, level: 'extra',
    referenceViews: ['bottom', 'front'], symmetric: true,
  },
  deviation: {
    id: 'deviation',
    label: 'Eğrilik düzeltme',
    description: 'Burnun orta hattan sapmasını yüzde olarak düzeltir (100 = tam düz).',
    unit: 'percent', min: 0, max: 100, step: 1, level: 'extra',
    referenceViews: ['front'], symmetric: false,
  },
  supratip: {
    id: 'supratip',
    label: 'Uç üstü çukurluğu',
    description: 'Uç üstündeki çukurluğu derinleştirir (−) ya da doldurur (+).',
    unit: 'mm', min: -2, max: 2, step: 0.1, level: 'extra',
    referenceViews: ['right90', 'right45'], symmetric: true,
  },
};

const formatter = (digits: number) =>
  new Intl.NumberFormat('tr-TR', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
    signDisplay: 'exceptZero',
  });
const mmFormat = formatter(1);
const intFormat = formatter(0);

/** Kaydırıcı etiketi: "−2,0 mm", "+5,0°", "%40". */
export function formatToolValue(tool: ToolDef, value: number): string {
  switch (tool.unit) {
    case 'mm':
      return `${mmFormat.format(value)} mm`;
    case 'deg':
      return `${mmFormat.format(value)}°`;
    case 'percent':
      return `%${intFormat.format(value).replace('+', '')}`;
  }
}
