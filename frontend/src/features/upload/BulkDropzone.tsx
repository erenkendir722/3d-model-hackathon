// Toplu bırakma alanı: tüm fotoğraflar ve video tek seferde; açılar tanınıp alanlara yerleşir. Sahip: Arda.
import { useState } from 'react';
import { Alert, Stack, Text } from '@mantine/core';
import { Dropzone } from '@mantine/dropzone';
import { tr } from '../../i18n/tr';
import { MEDIA_ACCEPT } from './fileTypes';
import { useUploadStore } from './uploadStore';

const ignore = () => {};

export function BulkDropzone() {
  const addFiles = useUploadStore((s) => s.addFiles);
  const checking = useUploadStore((s) => s.bulkChecking);
  const leftovers = useUploadStore((s) => s.bulkLeftovers);
  const generating = useUploadStore((s) => s.generating);
  const empty = useUploadStore((s) => Object.keys(s.slots).length === 0);
  const [rejected, setRejected] = useState(false);

  return (
    <Stack gap="xs">
      <Dropzone
        accept={MEDIA_ACCEPT}
        multiple
        onDrop={ignore}
        onDropAny={(files, rejections) => {
          setRejected(rejections.length > 0);
          if (files.length > 0) void addFiles(files);
        }}
        loading={checking}
        disabled={generating}
        p="lg"
        radius="md"
        style={{ cursor: generating ? 'not-allowed' : 'pointer' }}
      >
        <Stack align="center" gap={4} style={{ pointerEvents: 'none' }}>
          <Text fw={600} ta="center">
            {tr.upload.dropHint}
          </Text>
          <Text size="sm" c="dimmed" ta="center">
            {checking ? tr.upload.bulkChecking : tr.upload.bulkHint}
          </Text>
          {empty && !checking && (
            <Text size="xs" c="dimmed">
              {tr.upload.empty}
            </Text>
          )}
        </Stack>
      </Dropzone>
      {leftovers.length > 0 && (
        <Alert color="yellow" p="xs">
          <Text size="sm">{tr.upload.bulkLeftovers(leftovers)}</Text>
        </Alert>
      )}
      {rejected && (
        <Alert color="red" p="xs">
          <Text size="sm">{tr.issues.UNSUPPORTED_FILE}</Text>
        </Alert>
      )}
    </Stack>
  );
}
