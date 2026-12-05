import { useState, type MouseEvent } from 'react';
import { Alert, Badge, Box, Button, Card, Center, Group, Image, Loader, Stack, Text } from '@mantine/core';
import { Dropzone } from '@mantine/dropzone';
import { tr } from '../../i18n/tr';
import { issueText } from './issueText';
import { useUploadStore, type MediaSlot, type SlotEntry } from './uploadStore';

const PHOTO_ACCEPT = {
  'image/jpeg': ['.jpg', '.jpeg'],
  'image/png': ['.png'],
  'image/webp': ['.webp'],
  'image/heic': ['.heic'],
  'image/heif': ['.heif'],
};
const VIDEO_ACCEPT = { 'video/mp4': ['.mp4'], 'video/quicktime': ['.mov'] };
const PREVIEW_HEIGHT = 190;

const slotLabel = (slot: MediaSlot) => (slot === 'video' ? tr.upload.video : tr.upload.slots[slot]);
const stop = (event: MouseEvent) => event.stopPropagation();

function Placeholder({ slot }: { slot: MediaSlot }) {
  return (
    <Stack align="center" gap={6} h={PREVIEW_HEIGHT} justify="center">
      {slot !== 'video' && (
        <Image
          src={`${import.meta.env.BASE_URL}poses/${slot}.svg`}
          alt={tr.upload.poseAlt(slotLabel(slot))}
          h={110}
          w="auto"
          fit="contain"
        />
      )}
      <Text size="sm" c="dimmed" ta="center">
        {slot === 'video' ? tr.upload.videoHint : tr.upload.slotDropHint}
      </Text>
    </Stack>
  );
}

function Preview({ slot, entry }: { slot: MediaSlot; entry: SlotEntry }) {
  // HEIC'i Chrome çözemez, HEVC MOV'u bazı tarayıcılar oynatamaz: önizleme yoksa dosya adı gösterilir.
  const [broken, setBroken] = useState(false);
  const canShow = entry.previewUrl !== null && !broken;
  return (
    <Box h={PREVIEW_HEIGHT} pos="relative">
      {canShow && slot === 'video' && (
        <video
          src={entry.previewUrl!}
          muted
          playsInline
          controls
          preload="metadata"
          onError={() => setBroken(true)}
          onClick={stop}
          style={{ width: '100%', height: PREVIEW_HEIGHT, objectFit: 'contain', background: '#000' }}
        />
      )}
      {canShow && slot !== 'video' && (
        <Image src={entry.previewUrl} alt={slotLabel(slot)} h={PREVIEW_HEIGHT} fit="contain" onError={() => setBroken(true)} />
      )}
      {!canShow && (
        <Center h={PREVIEW_HEIGHT} bg="gray.1" style={{ borderRadius: 8 }}>
          <Stack gap={4} align="center" px="sm">
            <Text fw={600} size="sm" ta="center" style={{ wordBreak: 'break-all' }}>
              {entry.original.name}
            </Text>
            <Text size="xs" c="dimmed">
              {tr.common.fileSize(entry.original.size)}
            </Text>
            <Text size="xs" c="dimmed" ta="center">
              {tr.upload.noPreview}
            </Text>
          </Stack>
        </Center>
      )}
    </Box>
  );
}

function SlotStatusView({ entry }: { entry: SlotEntry }) {
  const swapSides = useUploadStore((s) => s.swapSides);
  if (entry.status === 'checking') {
    return (
      <Group gap="xs">
        <Loader size="xs" />
        <Text size="sm">{tr.upload.checking}</Text>
      </Group>
    );
  }
  if (entry.status === 'unchecked') {
    return (
      <Text size="sm" c="dimmed">
        {tr.upload.unchecked}
      </Text>
    );
  }
  if (entry.issues.length === 0) {
    return (
      <Text size="sm" c="green.8" fw={500}>
        ✓ {tr.upload.ok}
      </Text>
    );
  }
  return (
    <Stack gap={6}>
      {entry.issues.map((issue) => (
        <Alert key={issue.code} color={issue.severity === 'error' ? 'red' : 'yellow'} p="xs">
          <Text size="sm">{issueText(issue)}</Text>
          {issue.code === 'SWAPPED_SIDES' && (
            <Button size="xs" mt={6} variant="light" color="red" onClick={() => void swapSides()}>
              {tr.upload.swapSides}
            </Button>
          )}
        </Alert>
      ))}
    </Stack>
  );
}

export function PhotoSlotCard({ slot, required }: { slot: MediaSlot; required: boolean }) {
  const entry = useUploadStore((s) => s.slots[slot]);
  const setFile = useUploadStore((s) => s.setFile);
  const removeFile = useUploadStore((s) => s.removeFile);
  const generating = useUploadStore((s) => s.generating);
  const [rejected, setRejected] = useState(false);

  const borderColor =
    entry?.status === 'error' ? 'var(--mantine-color-red-6)' : entry?.status === 'warning' ? 'var(--mantine-color-yellow-6)' : undefined;

  return (
    <Card withBorder radius="md" padding="sm" style={borderColor ? { borderColor, borderWidth: 2 } : undefined}>
      <Group justify="space-between" wrap="nowrap" mb="xs">
        <Text fw={600} size="sm">
          {slotLabel(slot)}
        </Text>
        <Badge variant={required ? 'filled' : 'light'} color={required ? 'blue' : 'gray'} style={{ flexShrink: 0 }}>
          {required ? tr.upload.required : tr.upload.optional}
        </Badge>
      </Group>

      <Dropzone
        accept={slot === 'video' ? VIDEO_ACCEPT : PHOTO_ACCEPT}
        multiple={false}
        maxFiles={1}
        disabled={generating}
        onDrop={(files) => {
          setRejected(false);
          if (files[0]) void setFile(slot, files[0]);
        }}
        onReject={() => setRejected(true)}
        p={entry ? 0 : 'xs'}
        style={{ cursor: generating ? 'not-allowed' : 'pointer' }}
      >
        {entry ? <Preview key={entry.previewUrl ?? entry.original.name} slot={slot} entry={entry} /> : <Placeholder slot={slot} />}
      </Dropzone>

      <Stack gap="xs" mt="xs">
        {rejected && (
          <Alert color="red" p="xs">
            <Text size="sm">{tr.issues.UNSUPPORTED_FILE}</Text>
          </Alert>
        )}
        {entry && <SlotStatusView entry={entry} />}
        {entry && (
          <Button variant="subtle" color="gray" size="xs" disabled={generating} onClick={() => removeFile(slot)}>
            {tr.upload.remove}
          </Button>
        )}
      </Stack>
    </Card>
  );
}
