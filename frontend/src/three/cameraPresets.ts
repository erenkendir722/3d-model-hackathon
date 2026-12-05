// 6 standart görünüm (F10). Paylaşılan sözleşme: docs/conventions.md. Sahip: Anıl.
// Çerçeve: +Y yukarı, +Z ileri (yüzün baktığı yön), +X kişinin solu. Birim metre.
// Azimut + = kamera kişinin SAĞINDA (PDF çizimleriyle aynı). Kişinin sağı −X yönünde olduğundan x negatif.

export const VIEW_IDS = ['front', 'right45', 'right90', 'left45', 'left90', 'bottom'] as const;
export type ViewId = (typeof VIEW_IDS)[number];

export interface ViewPreset {
  id: ViewId;
  label: string;
  azimuthDeg: number;
  elevationDeg: number;
}

export const VIEW_PRESETS: Record<ViewId, ViewPreset> = {
  front: { id: 'front', label: 'Ön', azimuthDeg: 0, elevationDeg: 0 },
  right45: { id: 'right45', label: 'Sağ çapraz', azimuthDeg: 45, elevationDeg: 0 },
  right90: { id: 'right90', label: 'Sağ profil', azimuthDeg: 90, elevationDeg: 0 },
  left45: { id: 'left45', label: 'Sol çapraz', azimuthDeg: -45, elevationDeg: 0 },
  left90: { id: 'left90', label: 'Sol profil', azimuthDeg: -90, elevationDeg: 0 },
  bottom: { id: 'bottom', label: 'Alt', azimuthDeg: 0, elevationDeg: -65 },
};

/** Metre cinsinden nokta, kanonik çerçevede. */
export type Vec3 = readonly [number, number, number];

// Görüş açısı ve mesafe sabit: öncesi/sonrası ve pafta aynı kamerayla çizilir (docs/conventions.md).
export const VIEW_FOV_DEG = 30;
/** Hedeften (burnun ortası) uzaklık. Bu mesafede dikeyde ≈32 cm görünür: alından çeneye tüm yüz. */
export const VIEW_DISTANCE_M = 0.6;

const DEG = Math.PI / 180;

/** Görünüm (ya da ara açı) için kamera konumu; kamera `target`'a bakar, up = +Y. */
export function cameraPosition(
  preset: Pick<ViewPreset, 'azimuthDeg' | 'elevationDeg'>,
  distance: number,
  target: Vec3 = [0, 0, 0],
): [number, number, number] {
  const az = preset.azimuthDeg * DEG;
  const el = preset.elevationDeg * DEG;
  return [
    target[0] - Math.sin(az) * Math.cos(el) * distance,
    target[1] + Math.sin(el) * distance,
    target[2] + Math.cos(az) * Math.cos(el) * distance,
  ];
}
