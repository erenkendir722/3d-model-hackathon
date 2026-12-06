// Karşılaştırma ekranı (F8 yan yana, F9 perde, F10 ortak görünüm, F15 ölçümler, F16 fark haritası, fotoğraf
// bindirme). Sahip: Arda.
// Görüntüleyici (HeadViewer), ortak kamera (cameraLink), fark haritası ve bindirme (features/overlay) Anıl'ın.
// Görünüm isteği ve ortak kamera ekranda bir kez tutulur, iki tarafa aynısı gider: hangi taraf fareyle çevrilirse
// öteki onu izler. İki görüntüleyici iki kipte de aynı sırada kalır: kip değişince yalnız yerleşim değişir, WebGL
// bağlamları yeniden kurulmaz ve model yeniden yüklenmez.
// Bindirme açıkken iki taraf da o görünümün fotoğrafının kamerasına kilitlenir (döndürme kapalı); görünüm
// düğmeleri fotoğrafı değiştirir.
import { useCallback, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent, type RefObject } from 'react';
import {
  Alert,
  Badge,
  Box,
  Button,
  Flex,
  Group,
  Paper,
  SegmentedControl,
  Slider,
  Stack,
  Switch,
  Text,
  Tooltip,
} from '@mantine/core';
import { api } from '../../api/client';
import { ViewButtons } from '../../components/ViewButtons';
import { tr } from '../../i18n/tr';
import { useSessionStore } from '../../state/session';
import { useEditorStore, type ToolValues } from '../../state/store';
import { HeadViewer } from '../../three/HeadViewer';
import { useCameraLink, type CameraLink } from '../../three/cameraLink';
import type { Vec3 } from '../../three/cameraPresets';
import type { ViewRequest } from '../../three/cameraMotion';
import { pivotCenter, type ShadingMode } from '../../three/headModel';
import { useViewRequest } from '../../three/useViewRequest';
import { isFlameModel, useJobMetadata, vertexMapOf } from '../editor/useJobMetadata';
import { HeatmapLegend } from '../heatmap/HeatmapLegend';
import { photoCameraFor, photoCamerasOf, type PhotoOverlay, type PhotoOverlayError } from '../overlay/photoCamera';
import { useOverlayPhotoUrl } from '../overlay/useOverlayPhotoUrl';
import { MeasurePanel } from '../measure/MeasurePanel';
import type { MeasurementRow } from '../measure/measurements';
import { CURTAIN_START, curtainClipPath, positionFromKey, positionFromPointer, type CompareMode } from './curtain';

const LABEL_OFFSET = 12;

function SideLabel({ children, side }: { children: string; side: 'left' | 'right' }) {
  return (
    <Badge
      size="lg"
      color="dark"
      variant="filled"
      pos="absolute"
      top={LABEL_OFFSET}
      style={{ [side]: LABEL_OFFSET, zIndex: 3, pointerEvents: 'none' }}
    >
      {children}
    </Badge>
  );
}

interface ViewerPaneProps {
  url: string | null;
  target: Vec3;
  shading: ShadingMode;
  /** Yan yana kipte panelin kendi etiketi; perde kipinde etiketler sahnenin üstünde durur. */
  label: string | null;
  style: CSSProperties;
  onError: () => void;
  /** Ortak görünüm isteği: iki taraf aynı açıya geçer (F10). */
  view: ViewRequest;
  /** Ortak kamera: iki taraf birlikte döner ve yakınlaşır (F8, F9). */
  cameraLink: CameraLink;
  /** Fark haritası (F16): yalnız SONRASI'nda anlamlı. */
  heatmap?: boolean;
  /** SONRASI: haritadaki en büyük sapma (mm, mutlak) lejanta gider; harita kapanınca null. */
  onHeatmapMax?: (maxAbsMm: number | null) => void;
  /** Fotoğraf bindirme: iki tarafa da aynısı verilir; null ise normal görüntüleyici. */
  photoOverlay: PhotoOverlay | null;
  onPhotoOverlayError: (reason: PhotoOverlayError) => void;
  /**
   * metadata.vertex_map ve metadata.pivot: İKİ tarafa da verilir. Burun noktaları ikisinde de aynı yerden
   * kurulur; yoksa ÖNCESİ noktaları mesh'ten tahmin eder ve ölçümler panelle uyuşmayabilir.
   */
  vertexMap: number[] | null;
  pivot: Readonly<Record<string, unknown>> | null;
  /** SONRASI: onaylı araç değerleri. Verilmezse model düzenlenmemiş görünür (ÖNCESİ). */
  values?: ToolValues;
  /** Ölçüm çizgileri (F15): iki tarafta da; değerler o tarafın modelinden. */
  measurements?: boolean;
  /** SONRASI: ölçüm satırları (öncesi → sonrası). */
  onMeasure?: (rows: MeasurementRow[] | null) => void;
}

function ViewerPane(props: ViewerPaneProps) {
  const { url, target, shading, label, style, onError, view, cameraLink } = props;
  const { heatmap, onHeatmapMax, photoOverlay, onPhotoOverlayError } = props;
  const { vertexMap, pivot, values, measurements, onMeasure } = props;
  return (
    // Paper'ın zemini opak: perdede üstteki (SONRASI) katmanın boş yerlerinden alttaki model görünmez.
    // Konum yalnız style'dan gelir (yan yana: relative + flex, perde: absolute): Mantine'in pos prop'u style'ı ezer.
    <Paper withBorder style={{ overflow: 'hidden', minWidth: 0, minHeight: 0, ...style }}>
      {/* Perdede SONRASI'nın clip-path'i fare olaylarını da kırpar: görünen taraf sürülür, öteki onu izler. */}
      <Box pos="absolute" inset={0}>
        <HeadViewer
          url={url}
          shading={shading}
          target={target}
          view={view}
          cameraLink={cameraLink}
          heatmap={heatmap}
          onHeatmapMax={onHeatmapMax}
          photoOverlay={photoOverlay}
          onPhotoOverlayError={onPhotoOverlayError}
          onError={onError}
          values={values}
          vertexMap={vertexMap}
          pivot={pivot}
          measurements={measurements}
          onMeasure={onMeasure}
        />
      </Box>
      {label && <SideLabel side="left">{label}</SideLabel>}
    </Paper>
  );
}

interface CurtainHandleProps {
  position: number;
  onChange: (position: number) => void;
  stageRef: RefObject<HTMLDivElement | null>;
}

/** Sürüklenebilir dikey çizgi: fare, dokunma ve kalem (pointer events), ok tuşları. */
function CurtainHandle({ position, onChange, stageRef }: CurtainHandleProps) {
  const dragging = useRef(false);

  const moveTo = (clientX: number) => {
    const rect = stageRef.current?.getBoundingClientRect();
    if (rect) onChange(positionFromPointer(clientX, rect.left, rect.width));
  };

  const onPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    event.currentTarget.focus();
    dragging.current = true;
    moveTo(event.clientX);
  };

  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    if (dragging.current) moveTo(event.clientX);
  };

  const stopDragging = (event: PointerEvent<HTMLDivElement>) => {
    dragging.current = false;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const next = positionFromKey(position, event.key, event.shiftKey);
    if (next === null) return;
    event.preventDefault();
    onChange(next);
  };

  return (
    <Box
      role="slider"
      tabIndex={0}
      className="mantine-focus-auto"
      aria-label={tr.compare.curtainHandle}
      aria-orientation="horizontal"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(position)}
      aria-valuetext={tr.compare.curtainValue(position)}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={stopDragging}
      onPointerCancel={stopDragging}
      onKeyDown={onKeyDown}
      pos="absolute"
      top={0}
      bottom={0}
      style={{
        left: `${position}%`,
        width: 40,
        transform: 'translateX(-50%)',
        cursor: 'ew-resize',
        touchAction: 'none',
        zIndex: 2,
        display: 'flex',
        justifyContent: 'center',
        alignItems: 'center',
        borderRadius: 'var(--mantine-radius-sm)',
      }}
    >
      <Box h="100%" w={3} bg="white" style={{ boxShadow: '0 0 0 1px rgba(0, 0, 0, 0.35)' }} />
      <Box
        pos="absolute"
        w={32}
        h={32}
        bg="white"
        style={{
          borderRadius: '50%',
          boxShadow: '0 1px 4px rgba(0, 0, 0, 0.4)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
        }}
      >
        <Text size="sm" fw={700} c="dark" style={{ lineHeight: 1, userSelect: 'none' }} aria-hidden>
          ‹ ›
        </Text>
      </Box>
    </Box>
  );
}

export function CompareScreen() {
  useJobMetadata();
  const jobId = useSessionStore((s) => s.jobId);
  const metadata = useSessionStore((s) => s.metadata);
  const committed = useEditorStore((s) => s.committed);
  const setMeasurementRows = useEditorStore((s) => s.setMeasurementRows);

  const [mode, setMode] = useState<CompareMode>('sideBySide');
  const [shading, setShading] = useState<ShadingMode>('texture');
  const [position, setPosition] = useState(CURTAIN_START);
  const [loadFailed, setLoadFailed] = useState(false);
  const [reloadKey, setReloadKey] = useState(0);
  const [heatmap, setHeatmap] = useState(false);
  const [heatMax, setHeatMax] = useState<number | null>(null);
  const [overlay, setOverlay] = useState(false);
  const [opacity, setOpacity] = useState(0.5);
  const [failedPhoto, setFailedPhoto] = useState<{ url: string; reason: PhotoOverlayError } | null>(null);
  const [showMeasurements, setShowMeasurements] = useState(false);
  const [rows, setRows] = useState<MeasurementRow[] | null>(null);
  const [view, goToView] = useViewRequest();
  const cameraLink = useCameraLink();
  const stageRef = useRef<HTMLDivElement>(null);

  const url = jobId ? api.jobFileUrl(jobId, 'model.glb') : null;
  // pivotCenter her çağrıda yeni dizi döndürür: metadata değişmedikçe aynı hedef kalsın (kamera sıfırlanmasın).
  const target = useMemo(() => pivotCenter(metadata?.pivot), [metadata]);
  // vertexMap ve pivot iki tarafa da (sabit referans: değişirse motor yeniden kurulur). SONRASI aynı modeli onaylı
  // değerlerle düzenler; her görüntüleyici geometrinin kendi kopyasını kullanır.
  const vertexMap = useMemo(() => vertexMapOf(metadata), [metadata]);
  const pivot = metadata?.pivot ?? null;
  // F15: ölçümler yalnız FLAME modelde. SONRASI'nın satırları hem panele hem store'a (değişiklik JSON'u) gider.
  const measurable = isFlameModel(metadata);
  const measuring = measurable && showMeasurements;
  const onAfterMeasure = useCallback(
    (next: MeasurementRow[] | null) => {
      setRows(next);
      setMeasurementRows(next);
    },
    [setMeasurementRows],
  );
  // Bindirme: yalnız FLAME modelde (yedek yolda kamera kişiye oturtulmamıştır) ve görünümün hem kamerası hem
  // fotoğrafı varsa (alt görünümde, yüklenmemiş profilde ya da sayfa yenilenince önizleme yoksa olmaz); yoksa
  // anahtar gizlenir. Anahtar kullanıcının isteğini tutar: bindirilemeyen görünümden dönünce bindirme geri gelir.
  const photoCameras = useMemo(() => photoCamerasOf(metadata), [metadata]);
  const photoCamera = photoCameraFor(photoCameras, view.id);
  const photoUrl = useOverlayPhotoUrl(view.id);
  const canOverlay = measurable && photoCamera !== null && photoUrl !== null;
  const photoOverlay = useMemo<PhotoOverlay | null>(
    () => (overlay && measurable && photoCamera && photoUrl ? { camera: photoCamera, url: photoUrl, opacity } : null),
    [overlay, measurable, photoCamera, photoUrl, opacity],
  );
  // Uyarı o fotoğrafa aittir: başka görünüme geçince kalkar, aynı fotoğrafa dönünce yine görünür.
  const overlayFailure = photoOverlay !== null && failedPhoto?.url === photoOverlay.url ? failedPhoto.reason : null;
  const onPhotoOverlayError = useCallback(
    (reason: PhotoOverlayError) => setFailedPhoto(photoUrl === null ? null : { url: photoUrl, reason }),
    [photoUrl],
  );

  const curtain = mode === 'curtain';
  const layer: CSSProperties = { position: 'absolute', inset: 0 };
  const sideBySide: CSSProperties = { position: 'relative', flex: 1 };

  const retry = () => {
    setLoadFailed(false);
    setReloadKey((key) => key + 1);
  };

  return (
    <Stack h="100%" gap="sm">
      <Group justify="space-between" wrap="wrap" gap="sm">
        <SegmentedControl
          aria-label={tr.compare.mode}
          value={mode}
          onChange={(value) => setMode(value === 'curtain' ? 'curtain' : 'sideBySide')}
          data={[
            { value: 'sideBySide', label: tr.compare.sideBySide },
            { value: 'curtain', label: tr.compare.curtain },
          ]}
        />
        <ViewButtons active={view.id} onSelect={goToView} />
        {/* wrap: telefonda anahtarlar ve doku/kil seçimi alt satıra iner (nowrap'te "Kil" ekran dışında kalıyordu). */}
        <Group gap="md" wrap="wrap">
          <Tooltip label={tr.measure.unavailable} disabled={measurable}>
            <div>
              <Switch
                size="sm"
                label={tr.compare.measurements}
                checked={measuring}
                disabled={!measurable}
                onChange={(event) => setShowMeasurements(event.currentTarget.checked)}
              />
            </div>
          </Tooltip>
          <Switch
            size="sm"
            label={tr.compare.heatmap}
            checked={heatmap}
            onChange={(event) => setHeatmap(event.currentTarget.checked)}
          />
          {/* Fark haritası açıkken renkler doku/kil yerine geçer: mod seçimi o sırada anlamsız. */}
          <SegmentedControl
            size="xs"
            aria-label={tr.editor.shading}
            value={shading}
            disabled={heatmap}
            onChange={(value) => setShading(value === 'clay' ? 'clay' : 'texture')}
            data={[
              { value: 'texture', label: tr.editor.textureMode },
              { value: 'clay', label: tr.editor.clayMode },
            ]}
          />
        </Group>
        <Group gap="sm" wrap="wrap">
          {canOverlay && (
            <Switch
              size="sm"
              label={tr.compare.overlay}
              checked={overlay}
              onChange={(event) => setOverlay(event.currentTarget.checked)}
            />
          )}
          {photoOverlay && (
            <Group gap={6} wrap="nowrap">
              <Text size="xs">{tr.compare.overlayOpacity}</Text>
              <Slider
                thumbLabel={tr.compare.overlayOpacity}
                w={120}
                size="sm"
                min={0}
                max={1}
                step={0.05}
                label={null}
                value={opacity}
                onChange={setOpacity}
              />
            </Group>
          )}
          {overlayFailure && (
            <Text size="xs" c="red" maw={320}>
              {tr.compare.overlayFailed[overlayFailure]}
            </Text>
          )}
        </Group>
      </Group>

      <Flex gap="md" direction={{ base: 'column', md: 'row' }} style={{ flex: 1, minHeight: 0 }}>
        <Flex
          ref={stageRef}
          key={reloadKey}
          pos="relative"
          gap={curtain ? 0 : 'md'}
          direction={{ base: 'column', sm: 'row' }}
          // Telefonda paneller alt alta: araç çubuğu satırlara bölünür, 360 px'te her panel ~170 px kalıyordu.
          // 520 px ile her panel ~250 px; sığmazsa ekran kayar.
          mih={{ base: 520, sm: 360 }}
          style={{ flex: 1 }}
        >
          <ViewerPane
            url={url}
            target={target}
            shading={shading}
            label={curtain ? null : tr.common.before}
            style={curtain ? layer : sideBySide}
            view={view}
            cameraLink={cameraLink}
            vertexMap={vertexMap}
            pivot={pivot}
            measurements={measuring}
            photoOverlay={photoOverlay}
            onPhotoOverlayError={onPhotoOverlayError}
            onError={() => setLoadFailed(true)}
          />
          <ViewerPane
            url={url}
            values={committed}
            vertexMap={vertexMap}
            pivot={pivot}
            measurements={measuring}
            onMeasure={measurable ? onAfterMeasure : undefined}
            target={target}
            shading={shading}
            label={curtain ? null : tr.common.after}
            style={curtain ? { ...layer, clipPath: curtainClipPath(position) } : sideBySide}
            view={view}
            cameraLink={cameraLink}
            heatmap={heatmap}
            onHeatmapMax={setHeatMax}
            photoOverlay={photoOverlay}
            onPhotoOverlayError={onPhotoOverlayError}
            onError={() => setLoadFailed(true)}
          />
          {curtain && <SideLabel side="left">{tr.common.before}</SideLabel>}
          {curtain && <SideLabel side="right">{tr.common.after}</SideLabel>}
          {curtain && <CurtainHandle position={position} onChange={setPosition} stageRef={stageRef} />}
          {/* SONRASI iki kipte de sağda: lejant onun köşesinde. */}
          {heatmap && (
            <Box pos="absolute" bottom={LABEL_OFFSET} right={LABEL_OFFSET} style={{ zIndex: 3, pointerEvents: 'none' }}>
              <HeatmapLegend maxMm={heatMax} />
            </Box>
          )}

          {loadFailed && (
            <Alert color="red" pos="absolute" top="40%" left="50%" style={{ transform: 'translate(-50%, -50%)', zIndex: 4 }}>
              <Stack gap="xs" align="center">
                <Text size="sm">{tr.viewer.loadFailed}</Text>
                <Button size="xs" variant="light" color="red" onClick={retry}>
                  {tr.common.retry}
                </Button>
              </Stack>
            </Alert>
          )}
        </Flex>
        {measuring && (
          <Box w={{ base: '100%', md: 340 }} style={{ overflowY: 'auto', flexShrink: 0 }}>
            <MeasurePanel rows={rows} />
          </Box>
        )}
      </Flex>

      <Text size="xs" c="dimmed">
        {curtain ? `${tr.compare.curtainHint} ${tr.compare.linkedHint}` : tr.compare.linkedHint}
      </Text>
    </Stack>
  );
}
