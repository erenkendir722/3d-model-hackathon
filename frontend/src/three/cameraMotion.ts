// Görünüm geçişleri (F10) ve araca göre referans görünüm (F7): saf matematik. Sahip: Anıl.
// Kamera, hedef (burnun ortası) etrafındaki bir küre üzerinde döner. Açı kuralı cameraPresets.ts ile aynı.

import { TOOLS, type ToolId } from '../config/tools';
import { VIEW_DISTANCE_M, VIEW_PRESETS, cameraPosition, type Vec3, type ViewId } from './cameraPresets';

/** Bir görünümden ötekine geçiş süresi (saniye). */
export const VIEW_TWEEN_S = 0.6;

/** Kameranın hedefe göre yeri. Azimut + = kişinin sağı, yükseklik + = yukarıdan; mesafe metre. */
export interface OrbitPose {
  target: Vec3;
  azimuthDeg: number;
  elevationDeg: number;
  distance: number;
}

/**
 * Görünüm isteği. Aynı görünüm yeniden istenince `seq` artar: kullanıcı kamerayı çevirmiş olsa da
 * kamera görünüme geri döner. useViewRequest() bunu yönetir.
 */
export interface ViewRequest {
  id: ViewId;
  seq: number;
}

const DEG = Math.PI / 180;

/** F7: araç seçilince kameranın geçeceği görünüm (tools.ts'deki ilk referans görünüm). */
export function referenceView(tool: ToolId): ViewId {
  return TOOLS[tool].referenceViews[0] ?? 'front';
}

/** Standart görünümün pozu: sabit mesafe, verilen hedef. */
export function viewPose(id: ViewId, target: Vec3, distance = VIEW_DISTANCE_M): OrbitPose {
  const { azimuthDeg, elevationDeg } = VIEW_PRESETS[id];
  return { target, azimuthDeg, elevationDeg, distance };
}

export function posePosition(pose: OrbitPose): [number, number, number] {
  return cameraPosition(pose, pose.distance, pose.target);
}

/** Kamera konumunu hedefe göre poza çevirir (cameraPosition'ın tersi). */
export function poseFromPosition(position: Vec3, target: Vec3): OrbitPose {
  const dx = position[0] - target[0];
  const dy = position[1] - target[1];
  const dz = position[2] - target[2];
  const distance = Math.hypot(dx, dy, dz);
  if (distance === 0) return { target, azimuthDeg: 0, elevationDeg: 0, distance: 0 };
  return {
    target,
    azimuthDeg: Math.atan2(-dx, dz) / DEG,
    elevationDeg: Math.asin(Math.min(1, Math.max(-1, dy / distance))) / DEG,
    distance,
  };
}

/** Yumuşak başlayıp yumuşak biten geçiş eğrisi; t, [0, 1] aralığına kırpılır. */
export function easeInOutCubic(t: number): number {
  const x = Math.min(1, Math.max(0, t));
  return x < 0.5 ? 4 * x * x * x : 1 - (-2 * x + 2) ** 3 / 2;
}

/**
 * İki poz arasındaki ara poz (t ∈ [0, 1]). Azimut en kısa yoldan döner; sağ profil ↔ sol profil
 * geçişi yüzün önünden olur. Düz çizgide gitseydi kamera bu geçişte kafanın içinden geçerdi.
 */
export function interpolatePose(from: OrbitPose, to: OrbitPose, t: number): OrbitPose {
  let turn = to.azimuthDeg - from.azimuthDeg;
  if (turn > 180) turn -= 360;
  else if (turn < -180) turn += 360;
  const lerp = (a: number, b: number) => a + (b - a) * t;
  return {
    target: [lerp(from.target[0], to.target[0]), lerp(from.target[1], to.target[1]), lerp(from.target[2], to.target[2])],
    azimuthDeg: from.azimuthDeg + turn * t,
    elevationDeg: lerp(from.elevationDeg, to.elevationDeg),
    distance: lerp(from.distance, to.distance),
  };
}
