// İki görüntüleyicinin ortak kamerası (F8 yan yana, F9 perde). Sahip: Anıl.
// Kullanıcının en son dokunduğu görüntüleyici sürücüdür: her karede kamera pozunu bağa yazar, ötekiler o poza geçer.
// - React durumu kullanılmaz: poz her karede değişir, bileşenler yeniden çizilmez.
// - İzleyici bağa hiç yazmaz; bu yüzden yankı (A → B → A) olamaz.
// - R3F kökleri sırayla çizer: sürücü sonraki kökse izleyici bir kare (≈16 ms) geriden gelir.
// - Görünüm geçişinde (F10) iki taraf aynı isteği aynı pozdan alır ve aynı karelerle yürütür: izleyici kendi
//   geçişini sürdürür, böylece geçişte o bir karelik gecikme de olmaz. Geçiş sırasında kullanıcı bir
//   görüntüleyiciye dokunursa izleyici geçişini bırakıp sürücüyü izler.

import { useState } from 'react';
import { Quaternion, Vector3, type Camera } from 'three';

/** Ortak kamera. İçeriği yalnız HeadViewer okur ve yazar; ekran yalnız aynı bağı iki görüntüleyiciye verir. */
export interface CameraLink {
  /** Pozu yazan görüntüleyici (kullanıcının en son dokunduğu); yoksa null. */
  leader: object | null;
  /** Sürücünün son pozu: kamera konumu, yönelimi ve dönme merkezi (metre). */
  readonly position: Vector3;
  readonly quaternion: Quaternion;
  readonly target: Vector3;
  /** Poz her değiştiğinde artar; 0 = henüz yazılmadı. */
  version: number;
  /** Kullanıcının görüntüleyicilere her dokunuşunda artar (görünüm geçişinin kesilip kesilmediği buradan anlaşılır). */
  touches: number;
}

/** Karedeki rol: 'lead' pozu yazdı, 'follow' sürücünün pozuna geçti (kendi geçişini bırakmalı), 'idle' bağ boşta. */
export type CameraLinkRole = 'lead' | 'follow' | 'idle';

export function createCameraLink(): CameraLink {
  return {
    leader: null,
    position: new Vector3(),
    quaternion: new Quaternion(),
    target: new Vector3(),
    version: 0,
    touches: 0,
  };
}

/**
 * Ekranın iki görüntüleyiciye vereceği ortak kamera; bileşen ömrü boyunca aynı nesne.
 * Kullanım: `const cameraLink = useCameraLink();` ve iki HeadViewer'a `cameraLink={cameraLink}`.
 */
export function useCameraLink(): CameraLink {
  const [link] = useState(createCameraLink);
  return link;
}

/** Kullanıcı bu görüntüleyiciye dokundu (OrbitControls 'start'): bundan sonra o sürer. */
export function leadCameraLink(link: CameraLink, member: object): void {
  link.leader = member;
  link.touches += 1;
}

/**
 * İzleyici kendi görünüm geçişini sürdürsün mü? `stamp`, geçiş başlarken okunan `link.touches`.
 * Geçiş başladığından beri kimse dokunmadıysa evet: iki tarafın geçişi aynıdır ve aynı karede ilerler.
 * Sürücüde ya da bağ boştayken hayır (sürücü pozunu yazmaya devam eder).
 */
export function followsOwnTween(link: CameraLink, member: object, stamp: number): boolean {
  return link.leader !== null && link.leader !== member && link.touches === stamp;
}

/**
 * Görüntüleyici kalkınca: sürücüyse bağ boşta kalır, öteki kendi başına döner. Son poz da unutulur: yeniden
 * kurulan görüntüleyicilerde (ör. "Tekrar dene") yeni sürücü yazana kadar izleyici eski pozu bir kare göstermesin.
 */
export function leaveCameraLink(link: CameraLink, member: object): void {
  if (link.leader !== member) return;
  link.leader = null;
  link.version = 0;
}

/**
 * Her karede, OrbitControls ve görünüm geçişi kamerayı güncelledikten SONRA çağrılır.
 * Sürücü pozunu yazar. İzleyici sürücünün son pozuna geçer: kendi kalan sürüklenmesi (sönümleme) de ezilir.
 * `target` görüntüleyicinin dönme merkezidir (OrbitControls.target); izleyicide o da güncellenir.
 */
export function syncCameraLink(link: CameraLink, member: object, camera: Camera, target: Vector3): CameraLinkRole {
  if (link.leader === null) return 'idle';
  if (link.leader === member) {
    const same =
      link.version > 0 &&
      link.position.equals(camera.position) &&
      link.quaternion.equals(camera.quaternion) &&
      link.target.equals(target);
    if (!same) {
      link.position.copy(camera.position);
      link.quaternion.copy(camera.quaternion);
      link.target.copy(target);
      link.version += 1;
    }
    return 'lead';
  }
  if (link.version === 0) return 'idle'; // sürücü henüz bir kare çizmedi
  camera.position.copy(link.position);
  camera.quaternion.copy(link.quaternion);
  target.copy(link.target);
  return 'follow';
}
