// Düzenleme ekranı (F5–F7, F10, F11, F18): model ortada, araç paneli sağda. Sahip: Arda.
// Görüntüleyici (HeadViewer) ve kamera Anıl'ın; bu ekran ona model adresini, doku/kil modunu ve dönme merkezini verir.
import { useMemo, useState } from 'react';
import { Alert, Badge, Box, Button, Flex, Paper, SegmentedControl, Stack, Text } from '@mantine/core';
import { useHotkeys } from '@mantine/hooks';
import { api } from '../../api/client';
import type { ToolId } from '../../config/tools';
import { tr } from '../../i18n/tr';
import { generationSeconds, useSessionStore } from '../../state/session';
import { useEditorStore } from '../../state/store';
import { HeadViewer } from '../../three/HeadViewer';
import { pivotCenter, type ShadingMode } from '../../three/headModel';
import { issueText } from '../upload/issueText';
import { ToolPanel } from './ToolPanel';
import { useJobMetadata } from './useJobMetadata';

export function EditorScreen() {
  useJobMetadata();
  const jobId = useSessionStore((s) => s.jobId);
  const job = useSessionStore((s) => s.job);
  const metadata = useSessionStore((s) => s.metadata);
  const seconds = useSessionStore(generationSeconds);
  const undo = useEditorStore((s) => s.undo);
  const redo = useEditorStore((s) => s.redo);

  const [shading, setShading] = useState<ShadingMode>('texture');
  const [activeTool, setActiveTool] = useState<ToolId | null>(null);
  const [loadFailed, setLoadFailed] = useState(false);
  const [reloadKey, setReloadKey] = useState(0);

  useHotkeys([
    ['mod+Z', undo],
    ['mod+shift+Z', redo],
    ['mod+Y', redo],
  ]);

  const url = jobId ? api.jobFileUrl(jobId, 'model.glb') : null;
  // pivotCenter her çağrıda yeni dizi döndürür: metadata değişmedikçe aynı hedef kalsın (kamera sıfırlanmasın).
  const target = useMemo(() => pivotCenter(metadata?.pivot), [metadata]);
  const videoFrames = metadata?.inputs_used?.video_frames ?? 0;
  const warnings = job?.warnings ?? [];

  const selectTool = (id: ToolId) => {
    if (id === activeTool) return;
    setActiveTool(id);
    // F7: Anıl'ın görünüm PR'ı (feat/viewer-views) birleşince: goToView(referenceView(id)).
  };

  const retry = () => {
    setLoadFailed(false);
    setReloadKey((key) => key + 1);
  };

  return (
    <Flex gap="md" h="100%" direction={{ base: 'column', md: 'row' }}>
      <Paper withBorder pos="relative" style={{ flex: 1, minHeight: 360, overflow: 'hidden' }}>
        <HeadViewer key={reloadKey} url={url} shading={shading} target={target} onError={() => setLoadFailed(true)} />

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

        <Box pos="absolute" top={12} right={12}>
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
        </Box>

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
                  {issueText(issue)}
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
