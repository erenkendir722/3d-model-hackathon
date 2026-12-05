import { useEffect, useState, type ChangeEvent } from 'react';
import { Button, Group, Paper, SegmentedControl, Select, Stack } from '@mantine/core';
import { TOOL_IDS, TOOLS } from '../config/tools';
import { tr } from '../i18n/tr';
import { HeadViewer } from '../three/HeadViewer';
import { referenceView } from '../three/cameraMotion';
import { VIEW_IDS, VIEW_PRESETS } from '../three/cameraPresets';
import type { ShadingMode } from '../three/headModel';
import { useViewRequest } from '../three/useViewRequest';

const TOOL_GROUPS = [
  { group: tr.editor.basicTools, level: 'basic' },
  { group: tr.editor.extraTools, level: 'extra' },
].map(({ group, level }) => ({
  group,
  items: TOOL_IDS.filter((id) => TOOLS[id].level === level).map((id) => ({ value: id, label: TOOLS[id].label })),
}));

/**
 * Görüntüleyiciyi yerel bir GLB ile denemek için geliştirici sahnesi. Sahip: Anıl.
 * Dosya tarayıcıda blob: URL olarak açılır, hiçbir yere yüklenmez.
 * Görünüm düğmeleri F10'u, araç seçimi F7'yi (kamera aracın referans görünümüne geçer) dener.
 */
export function ViewerPlayground() {
  const [url, setUrl] = useState<string | null>(null);
  const [shading, setShading] = useState<ShadingMode>('texture');
  const [view, goToView] = useViewRequest();

  useEffect(
    () => () => {
      if (url) URL.revokeObjectURL(url);
    },
    [url],
  );

  const pickFile = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.currentTarget.files?.[0];
    if (file) setUrl(URL.createObjectURL(file));
  };

  const pickTool = (value: string | null) => {
    const tool = TOOL_IDS.find((id) => id === value);
    if (tool) goToView(referenceView(tool));
  };

  return (
    <div style={{ position: 'fixed', inset: 0 }}>
      <HeadViewer
        url={url}
        shading={shading}
        view={view}
        onError={(error) => console.error('GLB yüklenemedi', error)}
      />
      <Paper withBorder shadow="sm" p="xs" style={{ position: 'absolute', top: 12, left: 12 }}>
        <Stack gap="xs">
          <Group gap="sm">
            <input type="file" accept=".glb,model/gltf-binary" onChange={pickFile} />
            <SegmentedControl
              value={shading}
              onChange={(value) => setShading(value === 'clay' ? 'clay' : 'texture')}
              data={[
                { value: 'texture', label: tr.editor.textureMode },
                { value: 'clay', label: tr.editor.clayMode },
              ]}
            />
          </Group>
          <Group gap={4}>
            {VIEW_IDS.map((id) => (
              <Button
                key={id}
                size="xs"
                variant={view.id === id ? 'filled' : 'default'}
                onClick={() => goToView(id)}
              >
                {VIEW_PRESETS[id].label}
              </Button>
            ))}
          </Group>
          <Select data={TOOL_GROUPS} onChange={pickTool} />
        </Stack>
      </Paper>
    </div>
  );
}
