import { useCallback, useEffect, useMemo, useState, type ChangeEvent } from 'react';
import {
  Badge,
  Button,
  Group,
  Modal,
  Paper,
  SegmentedControl,
  Select,
  SimpleGrid,
  Slider,
  Stack,
  Switch,
  Text,
  Title,
} from '@mantine/core';
import { Mesh, MeshStandardMaterial } from 'three';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import { TOOL_IDS, TOOLS, formatToolValue, type ToolId } from '../config/tools';
import { clampToolValue, type Deformer } from '../features/deform/deformer';
import { HeatmapLegend } from '../features/heatmap/HeatmapLegend';
import { MeasurePanel } from '../features/measure/MeasurePanel';
import type { MeasurementRow } from '../features/measure/measurements';
import { tr } from '../i18n/tr';
import { HeadViewer } from '../three/HeadViewer';
import { useCameraLink } from '../three/cameraLink';
import { referenceView } from '../three/cameraMotion';
import { VIEW_IDS, type ViewId } from '../three/cameraPresets';
import { pivotCenter, type ShadingMode } from '../three/headModel';
import { renderPaftaViews, type PaftaTile } from '../three/offscreenRender';
import { useViewRequest } from '../three/useViewRequest';
import type { PhotoOverlay, PhotoCamera } from '../features/overlay/photoCamera';
import type { PhotoSlot } from '../api/types';
import { createSyntheticFace } from './syntheticFace';
import { syntheticPhoto, syntheticPhotoCamera } from './syntheticPhoto';

type ToolValues = Record<ToolId, number>;

interface Metadata {
  vertexMap: number[] | null;
  pivot: Readonly<Record<string, unknown>> | null;
}

const LEVELS = [
  { title: tr.editor.basicTools, level: 'basic' },
  { title: tr.editor.extraTools, level: 'extra' },
] as const;

const TOOL_GROUPS = LEVELS.map(({ title, level }) => ({
  group: title,
  items: TOOL_IDS.filter((id) => TOOLS[id].level === level).map((id) => ({ value: id, label: TOOLS[id].label })),
}));

const zero = (): ToolValues => Object.fromEntries(TOOL_IDS.map((id) => [id, 0])) as ToolValues;

/** Sentetik yüzün seçenekleri: GLB de bindirme fotoğrafı da aynı yüzden. */
const SYNTHETIC_FACE = { spacingMm: 1.5, humpMm: 3 } as const;

/** Sentetik yüzün görünüm başına kamerası ve 'fotoğrafı' (bindirme denemesi); bir kez üretilir. */
const syntheticPhotos = new Map<PhotoSlot, { camera: PhotoCamera; url: string }>();
function syntheticPhotoFor(view: PhotoSlot) {
  let photo = syntheticPhotos.get(view);
  if (!photo) {
    const face = createSyntheticFace(SYNTHETIC_FACE);
    const camera = syntheticPhotoCamera(view);
    photo = { camera, url: syntheticPhoto(face.geometry, camera) };
    face.geometry.dispose();
    syntheticPhotos.set(view, photo);
  }
  return photo;
}

/**
 * Ekran görüntüsü ve paylaşım için:
 * ?view=right90&tip_projection=4&dorsal_hump=-2&heatmap=1&measure=1&pair=1&overlay=1&opacity=0.5
 */
function fromQuery(): {
  values: ToolValues;
  view: ViewId;
  heatmap: boolean;
  measurements: boolean;
  paired: boolean;
  overlay: boolean;
  opacity: number;
} {
  const params = new URLSearchParams(window.location.search);
  const values = Object.fromEntries(
    TOOL_IDS.map((id) => [id, clampToolValue(id, Number(params.get(id) ?? 0))]),
  ) as ToolValues;
  return {
    values,
    view: VIEW_IDS.find((id) => id === params.get('view')) ?? 'front',
    heatmap: params.get('heatmap') === '1',
    measurements: params.get('measure') === '1',
    paired: params.get('pair') === '1',
    overlay: params.get('overlay') === '1',
    opacity: Math.min(1, Math.max(0, Number(params.get('opacity') ?? 0.5) || 0)),
  };
}

/** Ekran dışı çizilmiş bir pafta karesini (2D canvas) yerleştirir. */
function TileCanvas({ canvas, view, side }: { canvas: HTMLCanvasElement; view: ViewId; side: 'before' | 'after' }) {
  return (
    <div
      data-pafta-view={view}
      data-pafta-side={side}
      ref={(element) => {
        if (!element || element.firstChild === canvas) return;
        canvas.style.width = '100%';
        canvas.style.display = 'block';
        element.replaceChildren(canvas);
      }}
    />
  );
}

/** Sentetik yüzü (kişisel veri yok) tarayıcıda GLB'ye çevirir; model gerçek yükleme yolundan geçer. */
async function syntheticFaceGlb(): Promise<{ url: string; metadata: Metadata }> {
  const face = createSyntheticFace(SYNTHETIC_FACE);
  const glb = await new GLTFExporter().parseAsync(new Mesh(face.geometry, new MeshStandardMaterial()), { binary: true });
  face.geometry.dispose();
  return {
    url: URL.createObjectURL(new Blob([glb as ArrayBuffer], { type: 'model/gltf-binary' })),
    metadata: { vertexMap: Array.from(face.vertexMap), pivot: { ...face.anchors } },
  };
}

function parseMetadata(text: string): Metadata {
  const json: unknown = JSON.parse(text);
  const data = typeof json === 'object' && json !== null ? (json as Record<string, unknown>) : {};
  const pivot = data.pivot;
  return {
    vertexMap: Array.isArray(data.vertex_map) ? (data.vertex_map as number[]) : null,
    pivot: typeof pivot === 'object' && pivot !== null ? (pivot as Record<string, unknown>) : null,
  };
}

/**
 * Görüntüleyici ve deformasyon motoru için geliştirici sahnesi. Sahip: Anıl.
 * Açılışta sentetik yüz yüklenir. Yerel model için model.glb ile metadata.json birlikte seçilebilir;
 * dosyalar tarayıcıda blob: URL olarak açılır, hiçbir yere yüklenmez. metadata yoksa burun mesh'ten bulunur.
 * Görünüm düğmeleri F10'u, araç seçimi F7'yi, kaydırıcılar F6'yı, fark haritası anahtarı F16'yı, ölçümler anahtarı F15'i dener.
 * Yan yana anahtarı karşılaştırmadaki ortak kamerayı (cameraLink.ts) dener: solda öncesi, sağda sonrası.
 * Pafta düğmesi F17'nin ekran dışı çizimini (offscreenRender.ts) dener: 6 görünüm × öncesi/sonrası.
 * Fotoğrafla bindir anahtarı bindirmeyi (features/overlay) dener: sentetik yüzün OpenCV ile çizilmiş "fotoğrafı"
 * üstüne oturmalı (alt görünümde fotoğraf yok; yerel modelde kapalı).
 */
export function ViewerPlayground() {
  const initial = useMemo(fromQuery, []);
  const [url, setUrl] = useState<string | null>(null);
  const [metadata, setMetadata] = useState<Metadata | null>(null);
  const [shading, setShading] = useState<ShadingMode>('texture');
  const [heatmap, setHeatmap] = useState(initial.heatmap);
  const [measurements, setMeasurements] = useState(initial.measurements);
  const [rows, setRows] = useState<MeasurementRow[] | null>(null);
  const [heatMax, setHeatMax] = useState<number | null>(null);
  const [values, setValues] = useState<ToolValues>(initial.values);
  const [deformer, setDeformer] = useState<Deformer | null>(null);
  const [view, goToView] = useViewRequest(initial.view);
  const [paired, setPaired] = useState(initial.paired);
  const cameraLink = useCameraLink();
  const [tiles, setTiles] = useState<PaftaTile[] | null>(null);
  const [paftaSeconds, setPaftaSeconds] = useState(0);
  const [synthetic, setSynthetic] = useState(false);
  const [overlay, setOverlay] = useState(initial.overlay);
  const [opacity, setOpacity] = useState(initial.opacity);

  useEffect(() => {
    let cancelled = false;
    void syntheticFaceGlb().then((face) => {
      if (cancelled) {
        URL.revokeObjectURL(face.url);
        return;
      }
      setUrl(face.url);
      setMetadata(face.metadata);
      setSynthetic(true);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(
    () => () => {
      if (url) URL.revokeObjectURL(url);
    },
    [url],
  );

  const pickFiles = async (event: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(event.currentTarget.files ?? []);
    const glb = files.find((file) => file.name.toLowerCase().endsWith('.glb'));
    const json = files.find((file) => file.name.toLowerCase().endsWith('.json'));
    if (!glb) return;
    let next: Metadata | null = null;
    if (json) {
      try {
        next = parseMetadata(await json.text());
      } catch (error) {
        console.error('metadata.json okunamadı', error);
      }
    }
    setMetadata(next);
    setSynthetic(false);
    setUrl(URL.createObjectURL(glb));
  };

  const pickTool = (value: string | null) => {
    const tool = TOOL_IDS.find((id) => id === value);
    if (tool) goToView(referenceView(tool));
  };

  const makePafta = async () => {
    if (!url) return;
    const started = performance.now();
    try {
      const next = await renderPaftaViews({
        model: url,
        values,
        vertexMap: metadata?.vertexMap ?? null,
        pivot: metadata?.pivot ?? null,
        shading,
        heatmap,
        width: 400,
        height: 400,
      });
      setPaftaSeconds((performance.now() - started) / 1000);
      setTiles(next);
    } catch (error) {
      console.error('Pafta çizilemedi', error);
    }
  };

  const onDeformer = useCallback((next: Deformer | null) => setDeformer(next), []);
  const target = useMemo(() => pivotCenter(metadata?.pivot), [metadata]);
  // Bindirme yalnız sentetik yüzde (fotoğrafı onun üçgenlerinden çizilir); alt görünümün fotoğrafı yok.
  const photoOverlay = useMemo<PhotoOverlay | null>(() => {
    if (!overlay || !synthetic || view.id === 'bottom') return null;
    return { ...syntheticPhotoFor(view.id), opacity };
  }, [overlay, synthetic, view.id, opacity]);

  return (
    <div style={{ position: 'fixed', inset: 0, display: 'flex' }}>
      {/* Anahtarlarla sonrası görüntüleyicisi yerinde kalır (yeniden yüklenmez); öncesi solda eklenir. */}
      {paired && (
        <div key="before" style={{ position: 'relative', flex: 1, minWidth: 0, borderRight: '1px solid #ccc' }}>
          <HeadViewer
            url={url}
            shading={shading}
            view={view}
            target={target}
            vertexMap={metadata?.vertexMap}
            pivot={metadata?.pivot}
            measurements={measurements}
            cameraLink={cameraLink}
            photoOverlay={photoOverlay}
            onError={(error) => console.error('GLB yüklenemedi', error)}
          />
          <Badge color="dark" style={{ position: 'absolute', bottom: 12, right: 12 }}>
            {tr.common.before}
          </Badge>
        </div>
      )}
      <div key="after" style={{ position: 'relative', flex: 1, minWidth: 0 }}>
        <HeadViewer
          url={url}
          shading={shading}
          view={view}
          target={target}
          values={values}
          vertexMap={metadata?.vertexMap}
          pivot={metadata?.pivot}
          onDeformer={onDeformer}
          heatmap={heatmap}
          onHeatmapMax={setHeatMax}
          measurements={measurements}
          onMeasure={setRows}
          cameraLink={cameraLink}
          photoOverlay={photoOverlay}
          onPhotoOverlayError={(reason) => console.warn("Bindirme gösterilemedi", reason)}
          onError={(error) => console.error('GLB yüklenemedi', error)}
        />
        {paired && (
          <Badge color="dark" style={{ position: 'absolute', bottom: 12, left: 12 }}>
            {tr.common.after}
          </Badge>
        )}
      </div>
      <Stack gap="xs" align="flex-start" style={{ position: 'absolute', left: 12, bottom: 12 }}>
        {measurements && <MeasurePanel rows={rows} />}
        {heatmap && <HeatmapLegend maxMm={heatMax} />}
      </Stack>
      <Paper withBorder shadow="sm" p="xs" style={{ position: 'absolute', top: 12, left: 12 }}>
        <Stack gap="xs">
          <Group gap="sm">
            <input type="file" multiple accept=".glb,.json,model/gltf-binary,application/json" onChange={pickFiles} />
            <SegmentedControl
              value={shading}
              onChange={(value) => setShading(value === 'clay' ? 'clay' : 'texture')}
              data={[
                { value: 'texture', label: tr.editor.textureMode },
                { value: 'clay', label: tr.editor.clayMode },
              ]}
            />
            <Switch
              size="xs"
              label={tr.compare.heatmap}
              checked={heatmap}
              onChange={(event) => setHeatmap(event.currentTarget.checked)}
            />
            <Switch
              size="xs"
              label={tr.compare.measurements}
              checked={measurements}
              onChange={(event) => setMeasurements(event.currentTarget.checked)}
            />
            <Switch
              size="xs"
              label={tr.compare.sideBySide}
              checked={paired}
              onChange={(event) => setPaired(event.currentTarget.checked)}
            />
            <Switch
              size="xs"
              label={tr.compare.overlay}
              checked={overlay}
              disabled={!synthetic}
              onChange={(event) => setOverlay(event.currentTarget.checked)}
            />
          </Group>
          {overlay && (
            <Group gap="xs" wrap="nowrap">
              <Text size="xs">{tr.compare.overlayOpacity}</Text>
              <Slider
                w={160}
                size="xs"
                min={0}
                max={1}
                step={0.05}
                value={opacity}
                onChange={setOpacity}
                label={(value) => `%${Math.round(value * 100)}`}
              />
            </Group>
          )}
          <Group gap={4}>
            {VIEW_IDS.map((id) => (
              <Button key={id} size="xs" variant={view.id === id ? 'filled' : 'default'} onClick={() => goToView(id)}>
                {tr.viewer.views[id]}
              </Button>
            ))}
          </Group>
          <Select data={TOOL_GROUPS} onChange={pickTool} />
          <Button size="xs" variant="default" disabled={!url} onClick={() => void makePafta()}>
            {tr.export.paftaPng}
          </Button>
        </Stack>
      </Paper>
      <Modal opened={tiles !== null} onClose={() => setTiles(null)} size="xl" title={tr.export.paftaPng}>
        <Stack gap="xs" data-pafta-seconds={paftaSeconds}>
          <Text size="xs" c="dimmed">
            {tr.common.seconds(paftaSeconds)}
          </Text>
          {tiles?.map((tile) => (
            <div key={tile.view}>
              <Text size="sm" fw={600}>
                {tr.viewer.views[tile.view]}
              </Text>
              <SimpleGrid cols={2} spacing="xs">
                <TileCanvas canvas={tile.before} view={tile.view} side="before" />
                <TileCanvas canvas={tile.after} view={tile.view} side="after" />
              </SimpleGrid>
            </div>
          ))}
        </Stack>
      </Modal>
      <Paper
        withBorder
        shadow="sm"
        p="sm"
        w={300}
        style={{ position: 'absolute', top: 12, right: 12, maxHeight: 'calc(100% - 24px)', overflowY: 'auto' }}
      >
        <Stack gap="xs">
          {LEVELS.map(({ title, level }) => (
            <Stack key={level} gap={6}>
              <Title order={6}>{title}</Title>
              {TOOL_IDS.filter((id) => TOOLS[id].level === level).map((id) => {
                const tool = TOOLS[id];
                const range = deformer?.limits[id];
                const usable = deformer?.tools.includes(id) ?? false;
                return (
                  <div key={id}>
                    <Group justify="space-between" gap={4}>
                      <Text size="xs" c={usable ? undefined : 'dimmed'}>
                        {tool.label}
                      </Text>
                      <Text size="xs" ff="monospace">
                        {formatToolValue(tool, values[id])}
                      </Text>
                    </Group>
                    <Slider
                      size="sm"
                      min={tool.min}
                      max={tool.max}
                      step={tool.step}
                      value={values[id]}
                      label={null}
                      disabled={!usable}
                      onChange={(value) =>
                        setValues((previous) => ({
                          ...previous,
                          [id]: Math.min(range?.max ?? tool.max, Math.max(range?.min ?? tool.min, value)),
                        }))
                      }
                    />
                  </div>
                );
              })}
            </Stack>
          ))}
          <Button size="xs" variant="default" onClick={() => setValues(zero())}>
            {tr.editor.reset}
          </Button>
        </Stack>
      </Paper>
    </div>
  );
}
