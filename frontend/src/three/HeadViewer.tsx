import { Component, Suspense, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Canvas, useFrame, useLoader, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { type Camera, type DirectionalLight, PerspectiveCamera, Vector3 } from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { followsOwnTween, leadCameraLink, leaveCameraLink, syncCameraLink, type CameraLink } from './cameraLink';
import { VIEW_DISTANCE_M, VIEW_FOV_DEG, VIEW_PRESETS, cameraPosition, type Vec3 } from './cameraPresets';
import { HEMI_GROUND, HEMI_INTENSITY, HEMI_SKY, KEY_INTENSITY, keyLightPosition } from './lighting';
import {
  VIEW_TWEEN_S,
  easeInOutCubic,
  interpolatePose,
  poseFromPosition,
  posePosition,
  viewPose,
  type OrbitPose,
  type ViewRequest,
} from './cameraMotion';
import {
  createClayMaterial,
  createHeadMaterial,
  createHeatmapMaterial,
  extractExtraMeshes,
  extractHeadModel,
  type HeadModel,
  type ShadingMode,
} from './headModel';
import { createDeformer, type Deformer, type DeformerOptions, type ToolValueInput } from '../features/deform/deformer';
import { changeReporter, createHeatmap, type Heatmap } from '../features/heatmap/heatmap';
import { MeasureLayer, MeasureProjector } from '../features/measure/MeasureOverlay';
import { findLandmarks, type Landmarks } from '../features/measure/landmarks';
import {
  compareMeasurements,
  measure,
  plausibleMeasurements,
  pointsOf,
  restrictMeasurements,
  type MeasurementRow,
  type MeasurementSet,
} from '../features/measure/measurements';
import {
  applyPhotoCamera,
  photoMatchesCamera,
  type PhotoCamera,
  type PhotoOverlay,
  type PhotoOverlayError,
} from '../features/overlay/photoCamera';

const MIN_DISTANCE_M = 0.2;
const MAX_DISTANCE_M = 1.5;
const ORIGIN: Vec3 = [0, 0, 0];
const ORIGIN_VECTOR = new Vector3();
const DEFAULT_VIEW: ViewRequest = { id: 'front', seq: 0 };

/** drei OrbitControls'ün bize gereken kısmı (makeDefault ile R3F store'una yazılır). */
interface OrbitLike {
  target: Vector3;
  addEventListener: (type: 'start', listener: () => void) => void;
  removeEventListener: (type: 'start', listener: () => void) => void;
}

function asOrbit(controls: unknown): OrbitLike | null {
  return (controls as OrbitLike | null) ?? null;
}

/** Kamerayı izleyen anahtar ışık (lighting.ts): her görünümde aynı aydınlatma; öncesi/sonrası ve pafta tutarlı olur. */
function CameraKeyLight() {
  const light = useRef<DirectionalLight>(null);
  useFrame(({ camera, controls }) => {
    const key = light.current;
    if (!key) return;
    const target = asOrbit(controls)?.target ?? ORIGIN_VECTOR;
    keyLightPosition(camera, target, key.position);
    key.target.position.copy(target);
    key.target.updateMatrixWorld();
  });
  return <directionalLight ref={light} intensity={KEY_INTENSITY} />;
}

interface Tween {
  from: OrbitPose;
  to: OrbitPose;
  elapsed: number;
  /** Başladığı andaki ortak kamera dokunuş sayacı (cameraLink.ts, followsOwnTween). */
  stamp: number;
}

function applyPose(camera: Camera, controls: OrbitLike | null, pose: OrbitPose): void {
  const [x, y, z] = posePosition(pose);
  const [tx, ty, tz] = pose.target;
  camera.up.set(0, 1, 0);
  camera.position.set(x, y, z);
  camera.lookAt(tx, ty, tz);
  controls?.target.set(tx, ty, tz);
}

interface CameraRigProps {
  target: Vec3;
  view: ViewRequest;
  link: CameraLink | null;
}

/**
 * Kamera yönetimi. İlk açılışta ve yeni model gelince (hedef değişir) istenen görünüme animasyonsuz yerleşir.
 * Görünüm isteği gelince (F10, F7) bulunduğu yerden küre üzerinde yumuşakça geçer; kaydırılmış hedef ve
 * yakınlaştırma da görünümün sabit değerlerine döner. Kullanıcı geçiş sırasında sürüklerse geçiş bırakılır.
 * Ortak kamerada (cameraLink.ts) kullanıcı dokununca bu görüntüleyici sürücü olur; değilse sürücüyü izler.
 */
function CameraRig({ target, view, link }: CameraRigProps) {
  const camera = useThree((state) => state.camera);
  const controls = asOrbit(useThree((state) => state.controls));
  const tween = useRef<Tween | null>(null);
  const placed = useRef<{ key: string; controls: OrbitLike | null } | null>(null);
  // Bağdaki kimliği: görüntüleyici ömrü boyunca aynı nesne.
  const [member] = useState(() => ({}));
  // Geçiş başlarken bağın dokunuş sayacı okunur; bağ değişti diye görünüm yeniden başlamasın diye ref.
  const linkRef = useRef(link);
  useEffect(() => {
    linkRef.current = link;
  }, [link]);
  const [tx, ty, tz] = target;
  const { id, seq } = view;

  useEffect(() => {
    const goal = viewPose(id, [tx, ty, tz]);
    const key = `${tx},${ty},${tz}`;
    // Kontroller yeni hazırlanmışken ya da hedef değişmişken geçiş yapılmaz: eski hedeften kayma görünmesin.
    const previous = placed.current;
    if (!previous || previous.key !== key || previous.controls !== controls) {
      placed.current = { key, controls };
      tween.current = null;
      applyPose(camera, controls, goal);
      return;
    }
    const from = poseFromPosition(camera.position.toArray(), controls?.target.toArray() ?? goal.target);
    tween.current = { from, to: goal, elapsed: 0, stamp: linkRef.current?.touches ?? 0 };
  }, [camera, controls, tx, ty, tz, id, seq]);

  // Kullanıcı sürükler, yakınlaştırır ya da kaydırırsa: geçiş bırakılır, ortak kamerada bu görüntüleyici sürer.
  useEffect(() => {
    if (!controls) return;
    const start = () => {
      tween.current = null;
      if (link) leadCameraLink(link, member);
    };
    controls.addEventListener('start', start);
    return () => controls.removeEventListener('start', start);
  }, [controls, link, member]);

  useEffect(() => (link ? () => leaveCameraLink(link, member) : undefined), [link, member]);

  // OrbitControls kendi güncellemesini önce yapar (öncelik −1); geçiş pozu onun üzerine yazılır.
  // Ortak kamera en son: sürücü son pozunu yazar, izleyici o poza geçer. Ortak görünüm geçişinde izleyici
  // kendi (aynı) geçişini sürdürür; geçiş sırasında kullanıcı dokunduysa geçişi bırakıp sürücüyü izler.
  useFrame((state, delta) => {
    const active = tween.current;
    if (active) {
      active.elapsed += delta;
      const t = Math.min(1, active.elapsed / VIEW_TWEEN_S);
      applyPose(state.camera, asOrbit(state.controls), interpolatePose(active.from, active.to, easeInOutCubic(t)));
      if (t >= 1) tween.current = null;
    }
    const orbit = asOrbit(state.controls);
    if (!link || !orbit || (active && followsOwnTween(link, member, active.stamp))) return;
    if (syncCameraLink(link, member, state.camera, orbit.target) === 'follow') tween.current = null;
  });

  return null;
}

/**
 * Fotoğraf bindirmede kamera (features/overlay/photoCamera.ts): fotoğrafın çekildiği yerde, fotoğrafın odağı ve
 * görüntü merkeziyle; döndürme kapalıdır. OrbitControls (öncelik −1) ve R3F yeniden boyutlandırması bunun
 * altında kalır: her karede yeniden kurulur. Bindirme kapanınca izdüşüm görüntüleyicinin fov/aspect'ine döner,
 * konumu CameraRig yeniden kurar (istenen görünüme animasyonsuz yerleşir).
 */
function PhotoCameraRig({ photo }: { photo: PhotoCamera }) {
  const camera = useThree((state) => state.camera);
  useEffect(
    () => () => {
      if (camera instanceof PerspectiveCamera) camera.updateProjectionMatrix();
    },
    [camera],
  );
  useFrame(({ camera: current, size }) => {
    if (current instanceof PerspectiveCamera) applyPhotoCamera(current, photo, size.width, size.height);
  });
  return null;
}

/**
 * Bindirilen fotoğraf: görüntüleyiciyi kaplar, `object-fit: contain` ile (kamera da fotoğrafı böyle sığdırılmış
 * sayar). Yüklenince en-boy oranı kameraya uymazsa gösterilmez (yanlış oturan bindirme yanıltır).
 */
function OverlayPhoto({ overlay, onError }: { overlay: PhotoOverlay; onError?: (reason: PhotoOverlayError) => void }) {
  const [fits, setFits] = useState(false);
  const opacity = overlay.opacity === undefined || !Number.isFinite(overlay.opacity) ? 0.5 : overlay.opacity;
  return (
    <img
      src={overlay.url}
      alt=""
      aria-hidden
      draggable={false}
      data-photo-overlay={overlay.camera.view}
      onLoad={(event) => {
        const { naturalWidth, naturalHeight } = event.currentTarget;
        const ok = photoMatchesCamera(overlay.camera, naturalWidth, naturalHeight);
        setFits(ok);
        if (!ok) onError?.('size');
      }}
      onError={() => {
        setFits(false);
        onError?.('load');
      }}
      style={{
        position: 'absolute',
        inset: 0,
        width: '100%',
        height: '100%',
        objectFit: 'contain',
        opacity: fits ? Math.min(1, Math.max(0, opacity)) : 0,
        pointerEvents: 'none',
      }}
    />
  );
}

const NO_VALUES: ToolValueInput = {};

/** Motor kurulamazsa model düzenlenmemiş görünür; görüntüleyici çökmez (CLAUDE.md: akış asla çökmemeli). */
function safeDeformer(model: HeadModel | null, options: DeformerOptions): Deformer | null {
  if (!model) return null;
  try {
    return createDeformer(model.geometry, options);
  } catch (error) {
    console.error('Deformasyon motoru kurulamadı', error);
    return null;
  }
}

/** Fark haritası kurulamazsa model doku/kil hâliyle görünür; görüntüleyici çökmez. */
function safeHeatmap(model: HeadModel | null, deformer: Deformer | null): Heatmap | null {
  if (!model) return null;
  try {
    return createHeatmap(model.geometry, deformer);
  } catch (error) {
    console.error('Fark haritası kurulamadı', error);
    return null;
  }
}

/** Ölçüm noktaları bulunamazsa ölçümler "ölçülemedi" olur; görüntüleyici çökmez. */
function safeLandmarks(model: HeadModel | null, deformer: Deformer | null): Landmarks | null {
  if (!model || !deformer) return null;
  try {
    return findLandmarks(model.geometry, deformer);
  } catch (error) {
    console.error('Ölçüm noktaları bulunamadı', error);
    return null;
  }
}

/** Son uygulanan değerlerle ölçümler: çizim için sonrası, panel için öncesi/sonrası satırları. */
interface MeasureSnapshot {
  after: MeasurementSet;
  rows: MeasurementRow[];
}

interface HeadMeshProps
  extends Pick<HeadViewerProps, 'values' | 'vertexMap' | 'pivot' | 'onDeformer' | 'heatmap' | 'onHeatmapMax'> {
  url: string;
  shading: ShadingMode;
  /** Verilirse ölçümler her değer değişiminde hesaplanır ve buraya bildirilir (noktalar bulunamazsa null). */
  onMeasured?: (snapshot: MeasureSnapshot | null) => void;
}

function HeadMesh({
  url,
  shading,
  values,
  vertexMap,
  pivot,
  onDeformer,
  heatmap = false,
  onHeatmapMax,
  onMeasured,
}: HeadMeshProps) {
  const gltf = useLoader(GLTFLoader, url);
  const model = useMemo(() => extractHeadModel(gltf.scene), [gltf]);
  const material = useMemo(() => (model ? createHeadMaterial(model, shading) : null), [model, shading]);
  // Kafa dışındaki mesh'ler (taramanın saçı, Faz 2.8) deforme edilmeden çizilir; fark haritasında kil rengindedir.
  const extras = useMemo(() => extractExtraMeshes(gltf.scene), [gltf]);
  const extraMaterials = useMemo(
    () => extras.map((extra) => createHeadMaterial(extra, heatmap ? 'clay' : shading)),
    [extras, heatmap, shading],
  );
  // Motor model ya da metadata değişince bir kez kurulur (~10 ms); kaydırıcı yalnız apply'ı çağırır (<1 ms).
  const deformer = useMemo(() => safeDeformer(model, { vertexMap, pivot }), [model, vertexMap, pivot]);
  // Fark haritası yalnız açıkken kurulur ve kendi geometrisini çizer; asıl geometri ve GLB renkleri değişmez.
  const heat = useMemo(() => (heatmap ? safeHeatmap(model, deformer) : null), [heatmap, model, deformer]);
  const heatMaterial = useMemo(() => (heat ? createHeatmapMaterial() : null), [heat]);
  // Ölçüm noktaları yalnız ölçüm istenince, motor kurulunca bir kez bulunur (~10 ms); öncesi değerleri de bir kez.
  // Öncesinde akla yatkın olmayan ölçüm (noktalar yanlış bulunmuş) panelde, çizimde ve satırlarda yer almaz.
  const measuring = onMeasured !== undefined;
  const landmarks = useMemo(() => (measuring ? safeLandmarks(model, deformer) : null), [measuring, model, deformer]);
  const before = useMemo(
    () => (landmarks && deformer ? plausibleMeasurements(measure(landmarks, pointsOf(deformer.source))) : null),
    [landmarks, deformer],
  );
  useEffect(() => () => model?.geometry.dispose(), [model]);
  useEffect(() => () => material?.dispose(), [material]);
  useEffect(() => () => extras.forEach((extra) => extra.geometry.dispose()), [extras]);
  useEffect(() => () => extraMaterials.forEach((m) => m.dispose()), [extraMaterials]);
  useEffect(() => () => heat?.dispose(), [heat]);
  useEffect(() => () => heatMaterial?.dispose(), [heatMaterial]);
  // En büyük sapma yalnız değişince bildirilir; geri çağrı değişirse yenisine ilk değer yeniden gider.
  const reportHeatMax = useMemo(() => changeReporter(onHeatmapMax), [onHeatmapMax]);
  useEffect(() => {
    let heatMax: number | null = null;
    try {
      deformer?.apply(values ?? NO_VALUES);
      heat?.update();
      heatMax = heat ? heat.maxAbsMm : null;
    } catch (error) {
      console.error('Deformasyon uygulanamadı', error);
    }
    reportHeatMax(heatMax);
    if (!onMeasured) return;
    try {
      if (landmarks && before && deformer) {
        const after = restrictMeasurements(measure(landmarks, pointsOf(deformer.source, deformer.displacement)), before);
        onMeasured({ after, rows: compareMeasurements(before, after) });
      } else {
        onMeasured(null);
      }
    } catch (error) {
      console.error('Ölçüm yapılamadı', error);
      onMeasured(null);
    }
  }, [deformer, values, heat, reportHeatMax, landmarks, before, onMeasured]);
  useEffect(() => () => onMeasured?.(null), [onMeasured]);
  useEffect(() => () => reportHeatMax(null), [reportHeatMax]);
  useEffect(() => {
    onDeformer?.(deformer);
    return () => onDeformer?.(null);
  }, [deformer, onDeformer]);
  if (!model || !material) throw new Error('GLB dosyasında mesh bulunamadı');
  const head =
    heat && heatMaterial ? (
      <mesh geometry={heat.geometry} material={heatMaterial} />
    ) : (
      <mesh geometry={model.geometry} material={material} />
    );
  if (extras.length === 0) return head;
  return (
    <group>
      {head}
      {extras.map((extra, i) => (
        <mesh key={i} geometry={extra.geometry} material={extraMaterials[i]} />
      ))}
    </group>
  );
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
  /** Görünüm isteği (F10, F7): `useViewRequest()` ile yönetilir. Varsayılan ön görünüm. */
  view?: ViewRequest;
  /** Yükleme hatası. Kullanıcıya gösterilecek Türkçe metin tr.ts'den gelir; error.message gösterilmez. */
  onError?: (error: unknown) => void;
  /**
   * Araç değerleri (F6), arayüz birimleriyle: düzenleme ekranında `useEditorStore((s) => s.values)`.
   * Verilmezse model düzenlenmemiş görünür (karşılaştırmada "öncesi").
   */
  values?: ToolValueInput | null;
  /** metadata.vertex_map. Deformasyon FLAME vertex'lerinde hesaplanır, GLB'ye bununla dağıtılır (dikiş yırtılmaz). */
  vertexMap?: ArrayLike<number> | null;
  /** metadata.pivot ({nasion, pronasale, subnasale}). Araç alanları bu noktalara göre kurulur; yoksa mesh'ten tahmin edilir. */
  pivot?: Readonly<Record<string, unknown>> | null;
  /**
   * Motor kurulunca çağrılır (model ya da metadata değişince yeniden). `deformer.limits` bu burunda geçerli
   * aralığı verir (ör. kemer en çok kendi yüksekliği kadar azalır). vertexMap, pivot ve bu fonksiyon sabit
   * referans olmalı (store'dan ya da useCallback); her çizimde yeni dizi verilirse motor her seferinde yeniden kurulur.
   */
  onDeformer?: (deformer: Deformer | null) => void;
  /**
   * Fark haritası (F16): düzenlenmemiş modele göre her noktanın yer değiştirmesi, mm. Dışa kırmızı, içe mavi,
   * ±5 mm'de doygun. Açıkken doku/kil yerine bu renkler görünür. Lejant: features/heatmap/HeatmapLegend.
   * Karşılaştırmada "sonrası" görüntüleyicide anlamlıdır; "öncesi"nde her yer nötr görünür.
   */
  heatmap?: boolean;
  /**
   * Fark haritasındaki en büyük sapma, mm, işaretsiz: içe ya da dışa, mutlak değeri en büyük olan. Yalnız bu değer
   * değişince çağrılır (her karede ya da sapmayı değiştirmeyen her kaydırıcı hareketinde değil).
   * - Harita açık, düzenleme yok: 0 (null değil; lejant 'En büyük: 0,0 mm').
   * - Harita kapalı, kurulamadı ya da deformasyon hata verdi: null.
   * - Model yeniden yüklenirken ya da kalkınca null; yeni model yüklenince değeri.
   * Lejant: `<HeatmapLegend maxMm={...} />`. Sabit referans olmalı (useState'in set fonksiyonu ya da useCallback).
   */
  onHeatmapMax?: (maxAbsMm: number | null) => void;
  /**
   * Ölçüm çizgileri (F15): profil görünümünde açılar ve uzunluklar, önde genişlikler ve orta hat, altta kanat
   * tabanı ve kolumella. Kamera bu görünümlerden birine yakınken çizilir; değerler o anki (düzenlenmiş) modelden.
   */
  measurements?: boolean;
  /**
   * Ölçüm satırları (F15): her değer değişiminde "öncesi → sonrası (Δ)". Panel: features/measure/MeasurePanel.
   * Noktalar bulunamazsa (burun yok) null. Sabit referans olmalı (useState'in set fonksiyonu ya da useCallback).
   */
  onMeasure?: (rows: MeasurementRow[] | null) => void;
  /**
   * Ortak kamera (F8, F9): ekranda `useCameraLink()` ile bir kez oluşturulur, iki görüntüleyiciye aynısı verilir.
   * Kullanıcı hangisini döndürür, yakınlaştırır ya da kaydırırsa öteki aynı açıdan izler. Görünüm isteği (view)
   * yine iki tarafa birlikte verilir. Yeniden çizime yol açmaz. Verilmezse görüntüleyici kendi başına döner.
   */
  cameraLink?: CameraLink | null;
  /**
   * Fotoğraf bindirme: verilince kamera fotoğrafın kamerasına kilitlenir (döndürme kapalı, ortak kameradan çıkar,
   * `view` yok sayılır) ve fotoğraf modelin üstünde `opacity` saydamlıkla gösterilir. null ya da verilmezse normal
   * görüntüleyici; kapatınca istenen görünüme döner. Kamera: `photoCameraFor(photoCamerasOf(metadata), view)`,
   * fotoğraf: `useOverlayPhotoUrl(view)` (features/overlay). Yedek yolda (FLAME değil) kamera kişiye oturtulmamıştır;
   * bindirme önerilmez.
   */
  photoOverlay?: PhotoOverlay | null;
  /** Bindirme gösterilemedi: fotoğraf açılamadı ('load') ya da en-boy oranı kameraya uymuyor ('size'). */
  onPhotoOverlayError?: (reason: PhotoOverlayError) => void;
}

/**
 * 3D kafa görüntüleyici (F5), görünüm geçişleri (F10, F7), burun deformasyonu (F6, features/deform),
 * ölçüm çizgileri (F15, features/measure) ve fark haritası (F16, features/heatmap). Sahip: Anıl.
 * Birim metre; görünümler cameraPresets.ts'de.
 * Fare: sol tuş döndür, tekerlek yakınlaştır, sağ tuş kaydır. Dokunma: tek parmak döndür, iki parmak yakınlaştır/kaydır.
 */
export function HeadViewer({
  url,
  shading = 'texture',
  target = ORIGIN,
  view = DEFAULT_VIEW,
  onError,
  values,
  vertexMap,
  pivot,
  onDeformer,
  heatmap = false,
  onHeatmapMax,
  measurements = false,
  onMeasure,
  cameraLink = null,
  photoOverlay = null,
  onPhotoOverlayError,
}: HeadViewerProps) {
  const handleError = (error: unknown) => {
    // Önbellekteki başarısız sonuç silinir; aynı adres yeniden denenince baştan yüklenir.
    if (url) useLoader.clear(GLTFLoader, url);
    onError?.(error);
  };
  const [snapshot, setSnapshot] = useState<MeasureSnapshot | null>(null);
  const onMeasureRef = useRef(onMeasure);
  useEffect(() => {
    onMeasureRef.current = onMeasure;
  }, [onMeasure]);
  const handleMeasured = useCallback((next: MeasureSnapshot | null) => {
    setSnapshot(next);
    onMeasureRef.current?.(next ? next.rows : null);
  }, []);
  const measuring = measurements || onMeasure !== undefined;
  const layer = useRef<HTMLDivElement>(null);
  const figures = measurements ? snapshot?.after : undefined;

  return (
    // Ölçüm katmanı (SVG) Canvas'ın üstünde durur; kapsayıcı, Canvas'ın kendisi gibi ebeveynini doldurur.
    <div style={{ position: 'relative', width: '100%', height: '100%' }}>
      <Canvas
        flat // Ton eşleme kapalı: doku renkleri fotoğraftaki gibi kalır.
        dpr={[1, 2]}
        camera={{
          fov: VIEW_FOV_DEG,
          near: 0.01,
          far: 10,
          position: cameraPosition(VIEW_PRESETS[view.id], VIEW_DISTANCE_M, target),
        }}
      >
        <hemisphereLight args={[HEMI_SKY, HEMI_GROUND, HEMI_INTENSITY]} />
        {url ? (
          <ModelErrorBoundary key={url} onError={handleError}>
            <Suspense fallback={null}>
              <HeadMesh
                url={url}
                shading={shading}
                values={values}
                vertexMap={vertexMap}
                pivot={pivot}
                onDeformer={onDeformer}
                heatmap={heatmap}
                onHeatmapMax={onHeatmapMax}
                onMeasured={measuring ? handleMeasured : undefined}
              />
            </Suspense>
          </ModelErrorBoundary>
        ) : (
          <PlaceholderHead />
        )}
        <OrbitControls
          makeDefault
          enabled={!photoOverlay}
          enableDamping
          dampingFactor={0.12}
          minDistance={MIN_DISTANCE_M}
          maxDistance={MAX_DISTANCE_M}
        />
        {photoOverlay ? (
          <PhotoCameraRig photo={photoOverlay.camera} />
        ) : (
          <CameraRig target={target} view={view} link={cameraLink} />
        )}
        {/* CameraRig'den sonra: ışık, kameranın bu karedeki son pozuna (geçiş, ortak kamera) göre yerleşir. */}
        <CameraKeyLight />
        {figures && <MeasureProjector set={figures} layer={layer} />}
      </Canvas>
      {photoOverlay && (
        <OverlayPhoto
          key={`${photoOverlay.camera.view} ${photoOverlay.url}`}
          overlay={photoOverlay}
          onError={onPhotoOverlayError}
        />
      )}
      {figures && <MeasureLayer ref={layer} set={figures} />}
    </div>
  );
}
