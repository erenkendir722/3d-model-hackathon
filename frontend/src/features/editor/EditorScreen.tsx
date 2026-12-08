// Düzenleme ekranı (F5–F7, F10, F11, F18): model ortada, araç paneli sağda. Sahip: Arda.
// Görüntüleyici (HeadViewer), kamera ve deformasyon motoru Anıl'ın; bu ekran onlara model adresini, doku/kil modunu,
// dönme merkezini, araç değerlerini, metadata'yı (vertex_map, pivot) ve görünüm isteğini verir.
// Motorun bildirdiği sınırlar ve çalışan araçlar store'a geçer (setConstraints): kaydırıcılar ve değişiklik JSON'u ona uyar.
import { useEffect, useMemo, useState } from 'react';
import { Alert, Badge, Button, Flex, Paper, SegmentedControl, Stack, Text } from '@mantine/core';
import { useHotkeys } from '@mantine/hooks';
import { api } from '../../api/client';
import type { ToolId } from '../../config/tools';
import { tr } from '../../i18n/tr';
import { generationSeconds, useSessionStore } from '../../state/session';
import { ViewButtons } from '../../components/ViewButtons';
import { useEditorStore } from '../../state/store';
import { HeadViewer } from '../../three/HeadViewer';
import { referenceView } from '../../three/cameraMotion';
import { pivotCenter, type ShadingMode } from '../../three/headModel';
import { useViewRequest } from '../../three/useViewRequest';
import type { Deformer } from '../deform/deformer';
import { jobWarningText, splitJobWarnings } from '../upload/issueText';
import { ToolPanel } from './ToolPanel';
import { isFlameModel, useJobMetadata, vertexMapOf } from './useJobMetadata';

/** Dar görüntüleyicide rozet metni kesilmek yerine alt satıra geçer (süre F18 için okunur kalmalı). */
const WRAPPING_BADGE = {
  root: { height: 'auto', paddingBlock: 4 },
  label: { whiteSpace: 'normal', lineHeight: 1.3 },
} as const;

export function EditorScreen() {
  useJobMetadata();
  const jobId = useSessionStore((s) => s.jobId);
  const job = useSessionStore((s) => s.job);
  const metadata = useSessionStore((s) => s.metadata);
  const seconds = useSessionStore(generationSeconds);
  const values = useEditorStore((s) => s.values);
  const undo = useEditorStore((s) => s.undo);
  const redo = useEditorStore((s) => s.redo);
  const setConstraints = useEditorStore((s) => s.setConstraints);
  const setMeasurementRows = useEditorStore((s) => s.setMeasurementRows);

  const [shading, setShading] = useState<ShadingMode>('texture');
  const [activeTool, setActiveTool] = useState<ToolId | null>(null);
  const [loadFailed, setLoadFailed] = useState(false);
  const [reloadKey, setReloadKey] = useState(0);
  const [view, goToView] = useViewRequest();
  const [deformer, setDeformer] = useState<Deformer | null>(null);

  // Kemeri az olan burunda azaltma sınırı daralır; burunda çalışmayan araç pasif olur.
  useEffect(() => {
    setConstraints(deformer ? { limits: deformer.limits, tools: deformer.tools } : null);
  }, [deformer, setConstraints]);

  useHotkeys([
    ['mod+Z', undo],
    ['mod+shift+Z', redo],
    ['mod+Y', redo],
  ]);

  const url = jobId ? api.jobFileUrl(jobId, 'model.glb') : null;
  // pivotCenter her çağrıda yeni dizi döndürür: metadata değişmedikçe aynı hedef kalsın (kamera sıfırlanmasın).
  const target = useMemo(() => pivotCenter(metadata?.pivot), [metadata]);
  // Motor vertexMap/pivot değişince yeniden kurulur: metadata değişmedikçe aynı referans kalsın.
  const vertexMap = useMemo(() => vertexMapOf(metadata), [metadata]);
  const pivot = metadata?.pivot ?? null;
  // F15: ölçümler yalnız FLAME modelde; satırlar store'a, oradan değişiklik JSON'una (dışa aktarma her ekrandan açılır).
  const measurable = isFlameModel(metadata);
  const videoFrames = metadata?.inputs_used?.video_frames ?? 0;
  // Yer tutucu kafa ya da ortalama yüz: modelin üstünde kırmızı; diğer yedek yollar altta sarı (Faz 0.4).
  const { notPersonal, other: warnings } = splitJobWarnings(job?.warnings ?? []);

  const selectTool = (id: ToolId) => {
    if (id === activeTool) return;
    setActiveTool(id);
    goToView(referenceView(id)); // F7
  };

  const retry = () => {
    setLoadFailed(false);
    setReloadKey((key) => key + 1);
  };

  return (
    // Dar ekranda (md altı) model üstte yapışık kalır, araç paneli altında kayar: kaydırıcıyı oynatırken model görünür.
    // Yapışmanın sayfa boyunca sürmesi için kap içerik kadar uzar (h: auto).
    <Flex gap="md" h={{ base: 'auto', md: '100%' }} direction={{ base: 'column', md: 'row' }}>
      <Paper
        withBorder
        pos={{ base: 'sticky', md: 'relative' }}
        top={0}
        h={{ base: 'min(360px, 45dvh)', md: 'auto' }}
        mih={{ base: 240, md: 360 }}
        flex={{ base: 'none', md: 1 }}
        style={{ overflow: 'hidden', zIndex: 2 }}
      >
        <HeadViewer
          key={reloadKey}
          url={url}
          shading={shading}
          target={target}
          view={view}
          values={values}
          vertexMap={vertexMap}
          pivot={pivot}
          onDeformer={setDeformer}
          onMeasure={measurable ? setMeasurementRows : undefined}
          onError={() => setLoadFailed(true)}
        />

        {/* Sağ üstteki doku/kil ve görünüm düğmelerine (~100 px) yer bırakılır; telefonda rozet metni alt satıra geçer. */}
        <Stack gap={6} pos="absolute" top={12} left={12} align="flex-start" maw="calc(100% - 140px)">
          {seconds !== null && (
            <Badge size="lg" color="green" variant="filled" styles={WRAPPING_BADGE}>
              {tr.status.generatedIn(seconds)}
            </Badge>
          )}
          {videoFrames > 0 && (
            <Badge size="md" color="grape" variant="light" styles={WRAPPING_BADGE}>
              {tr.status.videoFrames(videoFrames)}
            </Badge>
          )}
          {notPersonal.length > 0 && (
            <Alert color="red" variant="filled" p="xs" title={tr.editor.notPersonalTitle} maw={420}>
              {notPersonal.map((issue) => (
                <Text key={issue.code} size="sm">
                  {jobWarningText(issue)}
                </Text>
              ))}
            </Alert>
          )}
        </Stack>

        <Stack gap={8} pos="absolute" top={12} right={12} align="flex-end">
          <SegmentedControl
            size="xs"
            aria-label={tr.editor.shading}
            value={shading}
            onChange={(value) => setShading(value === 'clay' ? 'clay' : 'texture')}
            data={[
              { value: 'texture', label: tr.editor.textureMode },
              { value: 'clay', label: tr.editor.clayMode },
            ]}
          />
          <ViewButtons active={view.id} onSelect={goToView} orientation="vertical" />
        </Stack>

        {loadFailed && (
          <Alert color="red" pos="absolute" top="40%" left="50%" style={{ transform: 'translate(-50%, -50%)' }}>
            <Stack gap="xs" align="center">
              <Text size="sm">{tr.viewer.loadFailed}</Text>
              <Button size="xs" variant="light" color="red" onClick={retry}>
                {tr.common.retry}
              </Button>
            </Stack>
          </Alert>
        )}

        <Stack gap={6} pos="absolute" bottom={12} left={12} right={12}>
          {warnings.length > 0 && (
            <Alert color="yellow" p="xs" title={tr.editor.pipelineNotes} maw={420}>
              {warnings.map((issue) => (
                <Text key={issue.code} size="xs">
                  {jobWarningText(issue)}
                </Text>
              ))}
            </Alert>
          )}
          <Text size="xs" c="dimmed" visibleFrom="sm">
            {tr.viewer.controlsHint}
          </Text>
        </Stack>
      </Paper>

      {/* isolation: kaydırıcı tutamaklarının z-index'i panelin içinde kalır, telefonda yapışık modelin üstüne çıkmaz. */}
      <Paper
        withBorder
        p="md"
        w={{ base: '100%', md: 360 }}
        h={{ base: 'auto', md: '100%' }}
        style={{ isolation: 'isolate' }}
      >
        <ToolPanel activeTool={activeTool} onSelect={selectTool} />
      </Paper>
    </Flex>
  );
}
