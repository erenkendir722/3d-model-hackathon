// Pafta için ekran dışı çizim (F17): 6 görünüm × öncesi/sonrası. Sahip: Anıl. Sayfa düzeni Arda'nın (features/pafta).
// Görüntüleyiciyle aynı model, malzeme, ışık (lighting.ts), görüş açısı ve dönme merkezi kullanılır: kareler
// ekrandaki standart görünümlerin aynısıdır. Tek bir WebGL bağlamında çizilir, her kare ayrı bir 2D canvas'a
// kopyalanır; iş bitince bağlam serbest bırakılır (tarayıcıların WebGL bağlamı sınırı var, ekranda zaten iki tane).

import {
  DirectionalLight,
  HemisphereLight,
  Mesh,
  NoToneMapping,
  PerspectiveCamera,
  Scene,
  SRGBColorSpace,
  Vector3,
  WebGLRenderer,
  type BufferGeometry,
  type Material,
  type Texture,
} from 'three';
import { createDeformer, type Deformer, type ToolValueInput } from '../features/deform/deformer';
import { createHeatmap, type Heatmap } from '../features/heatmap/heatmap';
import { VIEW_DISTANCE_M, VIEW_FOV_DEG, VIEW_IDS, VIEW_PRESETS, cameraPosition, type ViewId } from './cameraPresets';
import {
  createHeadMaterial,
  createHeatmapMaterial,
  extractExtraMeshes,
  extractHeadModel,
  pivotCenter,
  type HeadModel,
  type ShadingMode,
} from './headModel';
import { HEMI_GROUND, HEMI_INTENSITY, HEMI_SKY, KEY_INTENSITY, keyLightPosition } from './lighting';

export interface PaftaRenderInput {
  /** GLB: görüntüleyiciye verilen adres (`/api/jobs/{id}/model.glb`, blob:) ya da dosyanın baytları. */
  model: string | ArrayBuffer;
  /** SONRASI'nın araç değerleri, arayüz birimleriyle (karşılaştırmada onaylı değerler). */
  values: ToolValueInput;
  /** metadata.vertex_map ve metadata.pivot: görüntüleyicilere verilenlerin aynısı. */
  vertexMap: ArrayLike<number> | null;
  pivot: Readonly<Record<string, unknown>> | null;
  /** Varsayılan 'texture' (doku yoksa kil). */
  shading?: ShadingMode;
  /** SONRASI fark haritasıyla (F16) çizilsin mi. Varsayılan hayır. */
  heatmap?: boolean;
  /** Çizilecek görünümler, bu sırayla. Varsayılan 6 standart görünüm (VIEW_IDS). */
  views?: readonly ViewId[];
  /** Kare boyutu, piksel. Varsayılan 800 × 800. */
  width?: number;
  height?: number;
  /**
   * Kameranın burnun ortasına uzaklığı, metre. Varsayılan VIEW_DISTANCE_M (0,6): ekrandaki görünümlerle aynı kadraj
   * (alından çeneye tüm yüz). Burna yakın kadraj için ör. 0,35. Görüntüleyicinin yakınlaştırma sınırlarına
   * (0,2–1,5 m) kırpılır.
   */
  distance?: number;
  /** Zemin rengi. Varsayılan beyaz. */
  background?: string;
}

/** Bir görünümün öncesi ve sonrası: `width × height` boyutunda 2D canvas'lar. */
export interface PaftaTile {
  view: ViewId;
  before: HTMLCanvasElement;
  after: HTMLCanvasElement;
}

const DEFAULT_SIZE_PX = 800;
const MAX_SIZE_PX = 4096;
/** Görüntüleyicideki yakınlaştırma sınırları (HeadViewer MIN/MAX_DISTANCE_M); dışında kafa kadraja sığmaz ya da kırpılır. */
const MIN_DISTANCE_M = 0.2;
const MAX_DISTANCE_M = 1.5;

/** Görünümün kamerası: görüntüleyicideki standart görünümle aynı (konum, hedefe bakış, up = +Y). */
export function placeViewCamera(camera: PerspectiveCamera, view: ViewId, target: Vector3, distance: number): void {
  const [x, y, z] = cameraPosition(VIEW_PRESETS[view], distance, [target.x, target.y, target.z]);
  camera.up.set(0, 1, 0);
  camera.position.set(x, y, z);
  camera.lookAt(target);
  camera.updateMatrixWorld();
}

function pixels(value: number | undefined): number {
  const size = Math.round(value ?? DEFAULT_SIZE_PX);
  if (!Number.isFinite(size) || size < 1) return DEFAULT_SIZE_PX;
  return Math.min(size, MAX_SIZE_PX);
}

async function loadScene(model: string | ArrayBuffer) {
  const { GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js');
  const loader = new GLTFLoader();
  return typeof model === 'string' ? loader.loadAsync(model) : loader.parseAsync(model.slice(0), '');
}

/** Motor kurulamazsa SONRASI düzenlenmemiş çizilir (görüntüleyicideki gibi); akış çökmez. */
function deform(model: HeadModel, input: PaftaRenderInput): Deformer | null {
  try {
    const deformer = createDeformer(model.geometry, { vertexMap: input.vertexMap, pivot: input.pivot });
    deformer.apply(input.values);
    return deformer;
  } catch (error) {
    console.error('Pafta: deformasyon uygulanamadı', error);
    return null;
  }
}

/**
 * Pafta kareleri: her görünüm için öncesi ve sonrası (F17). Kareler görünüm sırasıyla döner.
 * Kullanım: `ctx.drawImage(tile.before, x, y, w, h)` ya da jsPDF `pdf.addImage(tile.after, 'PNG', x, y, w, h)`.
 * Hata olursa reject eder (GLB yüklenemedi, mesh yok, WebGL yok); Türkçe uyarıyı çağıran gösterir.
 */
export async function renderPaftaViews(input: PaftaRenderInput): Promise<PaftaTile[]> {
  const width = pixels(input.width);
  const height = pixels(input.height);
  const requested = input.distance !== undefined && Number.isFinite(input.distance) ? input.distance : VIEW_DISTANCE_M;
  const distance = Math.min(MAX_DISTANCE_M, Math.max(MIN_DISTANCE_M, requested));
  const views = input.views ?? VIEW_IDS;

  const gltf = await loadScene(input.model);
  const before = extractHeadModel(gltf.scene);
  const after = extractHeadModel(gltf.scene);
  if (!before || !after) throw new Error('GLB dosyasında mesh bulunamadı');

  const disposables: { dispose(): void }[] = [before.geometry, after.geometry];
  const textures = new Set<Texture>();
  if (before.map) textures.add(before.map);
  const deformer = deform(after, input);
  let heat: Heatmap | null = null;
  if (input.heatmap) {
    try {
      heat = createHeatmap(after.geometry, deformer);
      heat.update();
      disposables.push(heat);
    } catch (error) {
      console.error('Pafta: fark haritası kurulamadı', error);
    }
  }
  const shading = input.shading ?? 'texture';
  const sides: { geometry: BufferGeometry; material: Material }[] = [
    { geometry: before.geometry, material: createHeadMaterial(before, shading) },
    heat
      ? { geometry: heat.geometry, material: createHeatmapMaterial() }
      : { geometry: after.geometry, material: createHeadMaterial(after, shading) },
  ];
  for (const side of sides) disposables.push(side.material);
  // Kafa dışındaki mesh'ler (saç, Faz 2.8) iki karede de aynı ve deforme edilmeden çizilir.
  const extras = extractExtraMeshes(gltf.scene).map((extra) => {
    if (extra.map) textures.add(extra.map);
    const material = createHeadMaterial(extra, heat ? 'clay' : shading);
    disposables.push(extra.geometry, material);
    return new Mesh(extra.geometry, material);
  });

  const canvas = document.createElement('canvas');
  let renderer: WebGLRenderer | null = null;
  try {
    // Görüntüleyicideki Canvas ayarları: ton eşleme yok (flat), sRGB çıktı, kenar yumuşatma.
    renderer = new WebGLRenderer({ canvas, antialias: true, alpha: false, preserveDrawingBuffer: true });
    renderer.setPixelRatio(1);
    renderer.setSize(width, height, false);
    renderer.toneMapping = NoToneMapping;
    renderer.outputColorSpace = SRGBColorSpace;
    renderer.setClearColor(input.background ?? '#ffffff', 1);

    const scene = new Scene();
    const key = new DirectionalLight('#ffffff', KEY_INTENSITY);
    scene.add(new HemisphereLight(HEMI_SKY, HEMI_GROUND, HEMI_INTENSITY), key, key.target);
    const mesh = new Mesh(sides[0].geometry, sides[0].material);
    scene.add(mesh, ...extras);
    const camera = new PerspectiveCamera(VIEW_FOV_DEG, width / height, 0.01, 10);
    const [tx, ty, tz] = pivotCenter(input.pivot);
    const target = new Vector3(tx, ty, tz);
    key.target.position.copy(target);
    key.target.updateMatrixWorld();

    const draw = (side: (typeof sides)[number]): HTMLCanvasElement => {
      mesh.geometry = side.geometry;
      mesh.material = side.material;
      renderer!.render(scene, camera);
      // Bağlam kaybolursa three.js çizmeden geçer: boş kare yerine reject edilir.
      if (renderer!.getContext().isContextLost()) throw new Error('WebGL bağlamı kayboldu');
      const tile = document.createElement('canvas');
      tile.width = width;
      tile.height = height;
      const context = tile.getContext('2d');
      if (!context) throw new Error('2D canvas oluşturulamadı');
      context.drawImage(canvas, 0, 0);
      return tile;
    };

    return views.map((view) => {
      placeViewCamera(camera, view, target, distance);
      keyLightPosition(camera, target, key.position);
      return { view, before: draw(sides[0]), after: draw(sides[1]) };
    });
  } finally {
    for (const item of disposables) item.dispose();
    for (const texture of textures) texture.dispose();
    if (renderer) {
      renderer.dispose();
      renderer.forceContextLoss();
    }
  }
}
