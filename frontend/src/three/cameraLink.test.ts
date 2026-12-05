import { describe, expect, it } from 'vitest';
import { PerspectiveCamera, Vector3 } from 'three';
import { createCameraLink, followsOwnTween, leadCameraLink, leaveCameraLink, syncCameraLink } from './cameraLink';

/** Bir görüntüleyicinin kamerası ve dönme merkezi (OrbitControls.target), görüntüleyicideki gibi hedefe bakar. */
function viewer(position: [number, number, number], target: [number, number, number] = [0, 0, 0]) {
  const camera = new PerspectiveCamera(30, 1, 0.01, 10);
  const orbit = new Vector3(...target);
  camera.position.set(...position);
  camera.lookAt(orbit);
  return { camera, orbit, id: {} };
}

type Viewer = ReturnType<typeof viewer>;

const sync = (link: ReturnType<typeof createCameraLink>, v: Viewer) => syncCameraLink(link, v.id, v.camera, v.orbit);

function expectSamePose(a: Viewer, b: Viewer) {
  expect(a.camera.position.toArray()).toEqual(b.camera.position.toArray());
  expect(a.camera.quaternion.toArray()).toEqual(b.camera.quaternion.toArray());
  expect(a.orbit.toArray()).toEqual(b.orbit.toArray());
}

describe('ortak kamera', () => {
  it('kimse dokunmadıysa bağ boşta: iki görüntüleyici kendi başına (görünüm istekleri ikisine de gider)', () => {
    const link = createCameraLink();
    const a = viewer([0, 0, 0.5]);
    const b = viewer([0.5, 0, 0]);
    expect(sync(link, a)).toBe('idle');
    expect(sync(link, b)).toBe('idle');
    expect(b.camera.position.toArray()).toEqual([0.5, 0, 0]);
    expect(link.version).toBe(0);
  });

  it('dokunulan sürer; öteki aynı konum, yönelim ve dönme merkezine geçer', () => {
    const link = createCameraLink();
    const a = viewer([0.2, 0.1, 0.4], [0.01, 0.02, 0.03]);
    const b = viewer([0, 0, 0.5]);
    leadCameraLink(link, a.id);
    expect(sync(link, a)).toBe('lead');
    expect(sync(link, b)).toBe('follow');
    expectSamePose(a, b);
  });

  it('izleyici bağa yazmaz (yankı yok); kendi kalan sürüklenmesi her karede ezilir', () => {
    const link = createCameraLink();
    const a = viewer([0.2, 0.1, 0.4]);
    const b = viewer([0, 0, 0.5]);
    leadCameraLink(link, a.id);
    sync(link, a);
    const version = link.version;
    // B'nin OrbitControls'ü sönümlemeyle biraz kaydırdı (önceden sürücüydü): sürücünün pozuna geri döner.
    b.camera.position.set(0.3, 0.3, 0.3);
    b.orbit.set(0.05, 0, 0);
    expect(sync(link, b)).toBe('follow');
    expectSamePose(a, b);
    expect(link.version).toBe(version);
  });

  it('poz yalnız değişince yazılır', () => {
    const link = createCameraLink();
    const a = viewer([0.2, 0.1, 0.4]);
    leadCameraLink(link, a.id);
    sync(link, a);
    sync(link, a);
    expect(link.version).toBe(1);
    a.camera.position.set(0.25, 0.1, 0.4);
    sync(link, a);
    expect(link.version).toBe(2);
  });

  it('öteki görüntüleyiciye dokununca sürücü değişir; ilk görüntüleyici onu izler', () => {
    const link = createCameraLink();
    const a = viewer([0.2, 0.1, 0.4]);
    const b = viewer([0, 0, 0.5]);
    leadCameraLink(link, a.id);
    sync(link, a);
    sync(link, b);
    leadCameraLink(link, b.id);
    b.camera.position.set(-0.3, 0.2, 0.35); // kullanıcı B'yi çeviriyor
    b.camera.lookAt(b.orbit);
    expect(sync(link, b)).toBe('lead');
    expect(sync(link, a)).toBe('follow');
    expectSamePose(a, b);
  });

  it('sürücü henüz bir kare çizmediyse izleyici yerinde kalır', () => {
    const link = createCameraLink();
    const a = viewer([0.2, 0.1, 0.4]);
    const b = viewer([0, 0, 0.5]);
    leadCameraLink(link, a.id);
    expect(sync(link, b)).toBe('idle');
    expect(b.camera.position.toArray()).toEqual([0, 0, 0.5]);
  });

  it('ortak görünüm geçişi: izleyici kendi geçişini sürdürür; geçişte biri dokunursa sürücüyü izler', () => {
    const link = createCameraLink();
    const a = viewer([0.2, 0.1, 0.4]);
    const b = viewer([0, 0, 0.5]);
    leadCameraLink(link, a.id);
    const stamp = link.touches; // iki taraf görünüm isteğini aynı anda alır
    expect(followsOwnTween(link, b.id, stamp)).toBe(true);
    expect(followsOwnTween(link, a.id, stamp)).toBe(false); // sürücü pozunu yazmaya devam eder
    leadCameraLink(link, a.id); // kullanıcı geçişin ortasında sürücüyü sürükledi
    expect(followsOwnTween(link, b.id, stamp)).toBe(false);
    leaveCameraLink(link, a.id);
    expect(followsOwnTween(link, b.id, link.touches)).toBe(false); // bağ boşta: kendi başına zaten
  });

  it('sürücü kalkınca bağ boşta kalır; izleyicinin kalkması sürücüyü bırakmaz', () => {
    const link = createCameraLink();
    const a = viewer([0.2, 0.1, 0.4]);
    const b = viewer([0, 0, 0.5]);
    leadCameraLink(link, a.id);
    sync(link, a);
    leaveCameraLink(link, b.id);
    expect(link.leader).toBe(a.id);
    leaveCameraLink(link, a.id);
    expect(link.leader).toBeNull();
    b.camera.position.set(0.1, 0, 0.5);
    expect(sync(link, b)).toBe('idle');
    expect(b.camera.position.toArray()).toEqual([0.1, 0, 0.5]);
  });

  it('görüntüleyiciler yeniden kurulunca eski poz izlenmez (yeni sürücü yazana kadar)', () => {
    const link = createCameraLink();
    const oldA = viewer([0.3, 0.2, 0.3]);
    leadCameraLink(link, oldA.id);
    sync(link, oldA);
    leaveCameraLink(link, oldA.id); // "Tekrar dene": sahne yeniden kuruldu
    const a = viewer([0, 0, 0.6]);
    const b = viewer([0, 0, 0.6]);
    leadCameraLink(link, b.id); // kullanıcı yeni SONRASI'na dokundu; B henüz bir kare çizmedi
    expect(sync(link, a)).toBe('idle');
    expect(a.camera.position.toArray()).toEqual([0, 0, 0.6]);
    expect(sync(link, b)).toBe('lead');
    expect(sync(link, a)).toBe('follow');
  });
});
