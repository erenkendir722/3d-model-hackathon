import { Paper, Stack, Text, Title } from '@mantine/core';
import { tr } from '../../i18n/tr';

// Yükleme ekranı (F1/F2). Görev 2'de doldurulacak: 3 zorunlu alan + poz çizimleri, profil/video, uyarılar, ilerleme.
export function UploadScreen() {
  return (
    <Stack>
      <Title order={2}>{tr.upload.title}</Title>
      <Paper withBorder p="md">
        <Text c="dimmed">{tr.upload.empty}</Text>
      </Paper>
    </Stack>
  );
}
