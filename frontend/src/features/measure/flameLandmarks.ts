// FLAME 2023 şablonundaki ölçüm noktaları (F15). Sahip: Anıl.
// shared/flame_regions.json → landmarks'ın kopyası: Vite geliştirme sunucusu frontend dışındaki ../shared'i
// tarayıcıya sunmayabilir. Eşitliği flameRegions.test.ts sınar; JSON değişirse test düşer, burası güncellenir.
// Kaynak FLAME topolojisindeyse (5023 vertex) noktalar bu indekslerden başlar (landmarks.ts).

/** FLAME 2023 kaynak vertex sayısı. */
export const FLAME_VERTEX_COUNT = 5023;

export const FLAME_LANDMARKS = {
  glabella: 3704,
  nasion: 3560,
  rhinion: 3521,
  supratip: 3526,
  pronasale: 3564,
  columella_point: 3563,
  subnasale: 3507,
  labrale_superius: 3543,
  alare_left: 1608,
  alare_right: 2744,
  alar_crease_left: 1618,
  alar_crease_right: 2750,
  subalare_left: 1672,
  subalare_right: 2789,
} as const;

export type FlameLandmarkId = keyof typeof FLAME_LANDMARKS;
