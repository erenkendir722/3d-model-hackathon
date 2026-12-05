import { Component, Suspense, useEffect, useMemo, useRef, type ReactNode } from 'react';
import { Canvas, useFrame, useLoader, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { type DirectionalLight, Vector3 } from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { VIEW_DISTANCE_M, VIEW_FOV_DEG, VIEW_PRESETS, cameraPosition, type Vec3 } from './cameraPresets';
import { createClayMaterial, createHeadMaterial, extractHeadModel, type ShadingMode } from './headModel';

// Işık: three.js fiziksel birimlerinde önden bakan beyaz yüzeyin parlaklığı ≈ (yarımküre + anahtar) / π.
// Toplam ≈ π tutulur: doku renkleri fotoğraftaki gibi kalır, gölgelenme burnun biçimini gösterir.
const HEMI_SKY = '#ffffff';
const HEMI_GROUND = '#a89b90';
const HEMI_INTENSITY = 1.6;
const KEY_INTENSITY = 2.2;
/** Anahtar ışık kameranın sağ-üstünde; kamera uzayında ve mesafeyle ölçekli, her yakınlıkta ≈33° yandan. */
const KEY_OFFSET = new Vector3(0.4, 0.5, 0);
const MIN_DISTANCE_M = 0.2;
const MAX_DISTANCE_M = 1.5;
const ORIGIN: Vec3 = [0, 0, 0];
const ORIGIN_VECTOR = new Vector3();
const scratch = new Vector3();

/** drei OrbitControls'ün bize gereken kısmı (makeDefault ile R3F store'una yazılır). */
interface OrbitLike {
  target: Vector3;
  update: () => void;
}

/** Kamerayı izleyen anahtar ışık: her görünümde aynı aydınlatma; öncesi/sonrası ve pafta tutarlı olur. */
function CameraKeyLight() {
  const light = useRef<DirectionalLight>(null);
  useFrame(({ camera, controls }) => {
    const key = light.current;
    if (!key) return;
    const target = (controls as unknown as OrbitLike | null)?.target ?? ORIGIN_VECTOR;
    const distance = camera.position.distanceTo(target);
    scratch.copy(KEY_OFFSET).multiplyScalar(distance).applyQuaternion(camera.quaternion);
    key.position.copy(camera.position).add(scratch);
    key.target.position.copy(target);
    key.target.updateMatrixWorld();
  });
  return <directionalLight ref={light} intensity={KEY_INTENSITY} />;
}

/** Hedef değişince (yeni model) kamerayı sabit mesafeden ön görünüme alır. Görünüm geçişleri (F10) buraya eklenecek. */
function CameraRig({ target }: { target: Vec3 }) {
  const camera = useThree((state) => state.camera);
  const controls = useThree((state) => state.controls) as unknown as OrbitLike | null;
  const [tx, ty, tz] = target;
  useEffect(() => {
    const [x, y, z] = cameraPosition(VIEW_PRESETS.front, VIEW_DISTANCE_M, [tx, ty, tz]);
    camera.up.set(0, 1, 0);
    camera.position.set(x, y, z);
    if (controls) {
      controls.target.set(tx, ty, tz);
      controls.update();
    } else {
      camera.lookAt(tx, ty, tz);
    }
  }, [camera, controls, tx, ty, tz]);
  return null;
}

function HeadMesh({ url, shading }: { url: string; shading: ShadingMode }) {
  const gltf = useLoader(GLTFLoader, url);
  const model = useMemo(() => extractHeadModel(gltf.scene), [gltf]);
  const material = useMemo(() => (model ? createHeadMaterial(model, shading) : null), [model, shading]);
  useEffect(() => () => model?.geometry.dispose(), [model]);
  useEffect(() => () => material?.dispose(), [material]);
  if (!model || !material) throw new Error('GLB dosyasında mesh bulunamadı');
  return <mesh geometry={model.geometry} material={material} />;
}

/** Model yokken yer tutucu kafa. Burun +Z'ye bakar; görünüm yönleri bununla denetlenebilir. */
function PlaceholderHead() {
  const material = useMemo(createClayMaterial, []);
  useEffect(() => () => material.dispose(), [material]);
  return (
    <group>
      <mesh material={material} scale={[0.075, 0.1, 0.09]}>
        <sphereGeometry args={[1, 48, 32]} />
      </mesh>
      <mesh material={material} position={[0, -0.01, 0.088]} rotation={[Math.PI / 2, 0, 0]}>
        <coneGeometry args={[0.014, 0.03, 24]} />
      </mesh>
    </group>
  );
}

interface BoundaryProps {
  children: ReactNode;
  onError: (error: unknown) => void;
}

/** GLB yüklenemezse uygulama çökmez (CLAUDE.md: akış asla çökmemeli): sahne boş kalır, hata üste bildirilir. */
class ModelErrorBoundary extends Component<BoundaryProps, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error: unknown) {
    this.props.onError(error);
  }

  render() {
    return this.state.failed ? null : this.props.children;
  }
}

export interface HeadViewerProps {
  /** GLB adresi: `/api/jobs/{id}/model.glb` ya da yerel dosya için blob: URL. Boşsa yer tutucu kafa görünür. */
  url?: string | null;
  /** Varsayılan 'texture'. Doku yoksa model otomatik olarak kil görünür. */
  shading?: ShadingMode;
  /** Dönme merkezi, metre: `pivotCenter(metadata.pivot)`. Varsayılan orijin. */
  target?: Vec3;
  /** Yükleme hatası. Kullanıcıya gösterilecek Türkçe metin tr.ts'den gelir; error.message gösterilmez. */
  onError?: (error: unknown) => void;
}

/**
 * 3D kafa görüntüleyici (F5). Sahip: Anıl. Birim metre; görünümler ve sabit kamera cameraPresets.ts'de.
 * Fare: sol tuş döndür, tekerlek yakınlaştır, sağ tuş kaydır. Dokunma: tek parmak döndür, iki parmak yakınlaştır/kaydır.
 */
export function HeadViewer({ url, shading = 'texture', target = ORIGIN, onError }: HeadViewerProps) {
  const handleError = (error: unknown) => {
    // Önbellekteki başarısız sonuç silinir; aynı adres yeniden denenince baştan yüklenir.
    if (url) useLoader.clear(GLTFLoader, url);
    onError?.(error);
  };

  return (
    <Canvas
      flat // Ton eşleme kapalı: doku renkleri fotoğraftaki gibi kalır.
      dpr={[1, 2]}
      camera={{
        fov: VIEW_FOV_DEG,
        near: 0.01,
        far: 10,
        position: cameraPosition(VIEW_PRESETS.front, VIEW_DISTANCE_M, target),
      }}
    >
      <hemisphereLight args={[HEMI_SKY, HEMI_GROUND, HEMI_INTENSITY]} />
      <CameraKeyLight />
      {url ? (
        <ModelErrorBoundary key={url} onError={handleError}>
          <Suspense fallback={null}>
            <HeadMesh url={url} shading={shading} />
          </Suspense>
        </ModelErrorBoundary>
      ) : (
        <PlaceholderHead />
      )}
      <OrbitControls
        makeDefault
        enableDamping
        dampingFactor={0.12}
        minDistance={MIN_DISTANCE_M}
        maxDistance={MAX_DISTANCE_M}
      />
      <CameraRig target={target} />
    </Canvas>
  );
}
