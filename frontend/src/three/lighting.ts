// Görüntüleyici ve pafta (F17) için ortak ışık. Sahip: Anıl.
// Işık: three.js fiziksel birimlerinde önden bakan beyaz yüzeyin parlaklığı ≈ (yarımküre + anahtar) / π.
// Toplam ≈ π tutulur: doku renkleri fotoğraftaki gibi kalır, gölgelenme burnun biçimini gösterir.
// Anahtar ışık kamerayı izler: her görünümde aynı aydınlatma; öncesi/sonrası ve pafta tutarlı olur.

import { Vector3, type Camera } from 'three';

export const HEMI_SKY = '#ffffff';
export const HEMI_GROUND = '#a89b90';
export const HEMI_INTENSITY = 1.6;
export const KEY_INTENSITY = 2.2;
/** Anahtar ışık kameranın sağ-üstünde; kamera uzayında ve mesafeyle ölçekli, her yakınlıkta ≈33° yandan. */
const KEY_OFFSET = new Vector3(0.4, 0.5, 0);
const scratch = new Vector3();

/** Anahtar ışığın konumu (`out`'a yazılır): kameranın sağ-üstü, hedefe uzaklıkla ölçekli. Işık hedefe bakar. */
export function keyLightPosition(camera: Camera, target: Vector3, out: Vector3): Vector3 {
  const distance = camera.position.distanceTo(target);
  scratch.copy(KEY_OFFSET).multiplyScalar(distance).applyQuaternion(camera.quaternion);
  return out.copy(camera.position).add(scratch);
}
