import type { ComponentKey, HealthResponse } from './types';

/** Sözleşme sırası: backend/app/core/components.py COMPONENT_KEYS. */
export const COMPONENT_KEYS: readonly ComponentKey[] = [
  'pipeline',
  'flame',
  'mediapipe',
  'ultralytics',
  'yolo_pose',
  'yolo_seg',
];

/**
 * Sağlık yanıtında `ok: false` dönen bileşenler. Yanıtta hiç olmayan bileşen eksik sayılmaz (eski sunucu).
 * Eksik bileşen akışı yedek yola düşürür: başlıkta uyarı gösterilir (benzerlik planı Faz 0.4).
 */
export function missingComponents(health: Pick<HealthResponse, 'components'> | null | undefined): ComponentKey[] {
  const components = health?.components ?? {};
  return COMPONENT_KEYS.filter((key) => components[key]?.ok === false);
}
