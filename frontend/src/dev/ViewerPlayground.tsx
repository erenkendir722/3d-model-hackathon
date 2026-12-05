import { useEffect, useState, type ChangeEvent } from 'react';
import { Group, Paper, SegmentedControl } from '@mantine/core';
import { tr } from '../i18n/tr';
import { HeadViewer } from '../three/HeadViewer';
import type { ShadingMode } from '../three/headModel';

/**
 * Görüntüleyiciyi yerel bir GLB ile denemek için geliştirici sahnesi. Sahip: Anıl.
 * Dosya tarayıcıda blob: URL olarak açılır, hiçbir yere yüklenmez.
 */
export function ViewerPlayground() {
  const [url, setUrl] = useState<string | null>(null);
  const [shading, setShading] = useState<ShadingMode>('texture');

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

  return (
    <div style={{ position: 'fixed', inset: 0 }}>
      <HeadViewer url={url} shading={shading} onError={(error) => console.error('GLB yüklenemedi', error)} />
      <Paper withBorder shadow="sm" p="xs" style={{ position: 'absolute', top: 12, left: 12 }}>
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
      </Paper>
    </div>
  );
}
