import { SimpleGrid, Stack, Text, Title } from '@mantine/core';
import { tr } from '../../i18n/tr';
import { BulkDropzone } from './BulkDropzone';
import { GeneratePanel } from './GeneratePanel';
import { PhotoSlotCard } from './PhotoSlotCard';
import { OPTIONAL_PHOTO_SLOTS, REQUIRED_SLOTS } from './uploadStore';

// Yükleme ekranı (F1/F2): toplu bırakma, 3 zorunlu alan + poz çizimleri, isteğe bağlı profiller ve video,
// uyarılar, ilerleme.
export function UploadScreen() {
  return (
    <Stack gap="md" maw={1200} mx="auto" pb="xl">
      <Stack gap={2}>
        <Title order={2}>{tr.upload.title}</Title>
        <Text c="dimmed">{tr.app.subtitle}</Text>
      </Stack>

      <BulkDropzone />

      <Title order={4}>{tr.upload.requiredSection}</Title>
      <SimpleGrid cols={{ base: 1, sm: 3 }}>
        {REQUIRED_SLOTS.map((slot) => (
          <PhotoSlotCard key={slot} slot={slot} required />
        ))}
      </SimpleGrid>

      <Title order={4}>{tr.upload.optionalSection}</Title>
      <SimpleGrid cols={{ base: 1, sm: 3 }}>
        {OPTIONAL_PHOTO_SLOTS.map((slot) => (
          <PhotoSlotCard key={slot} slot={slot} required={false} />
        ))}
        <PhotoSlotCard slot="video" required={false} />
      </SimpleGrid>

      <GeneratePanel />
    </Stack>
  );
}
