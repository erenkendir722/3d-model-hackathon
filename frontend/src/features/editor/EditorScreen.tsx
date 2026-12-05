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
import { useEditorStore } from '../../state/store';
import { HeadViewer } from '../../three/HeadViewer';
import { VIEW_IDS } from '../../three/cameraPresets';
import { referenceView } from '../../three/cameraMotion';
import { pivotCenter, type ShadingMode } from '../../three/headModel';
import { useViewRequest } from '../../three/useViewRequest';
import type { Deformer } from '../deform/deformer';
import { jobWarningText } from '../upload/issueText';
import { ToolPanel } from './ToolPanel';
import { useJobMetadata, vertexMapOf } from './useJobMetadata';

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
  const videoFrames = metadata?.inputs_used?.video_frames ?? 0;
  const warnings = job?.warnings ?? [];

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
    <Flex gap="md" h="100%" direction={{ base: 'column', md: 'row' }}>
      <Paper withBorder pos="relative" style={{ flex: 1, minHeight: 360, overflow: 'hidden' }}>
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
          onError={() => setLoadFailed(true)}
        />

        <Stack gap={6} pos="absolute" top={12} left={12} align="flex-start">
          {seconds !== null && (
            <Badge size="lg" color="green" variant="filled">
              {tr.status.generatedIn(seconds)}
            </Badge>
          )}
          {videoFrames > 0 && (
            <Badge size="md" color="grape" variant="light">
              {tr.status.videoFrames(videoFrames)}
            </Badge>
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
          {/* F10: 6 standart görünüm tek tıkla; kullanıcı döndürdükten sonra aynı düğme yeniden o görünüme döndürür. */}
          <Button.Group orientation="vertical" aria-label={tr.editor.views}>
            {VIEW_IDS.map((id) => (
              <Button key={id} size="compact-xs" variant={view.id === id ? 'filled' : 'default'} onClick={() => goToView(id)}>
                {tr.viewer.views[id]}
              </Button>
            ))}
          </Button.Group>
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

      <Paper withBorder p="md" w={{ base: '100%', md: 360 }} h={{ base: 'auto', md: '100%' }}>
        <ToolPanel activeTool={activeTool} onSelect={selectTool} />
      </Paper>
    </Flex>
  );
}
