import { Flex, Paper, Stack, Title } from '@mantine/core';
import { tr } from '../../i18n/tr';
import { HeadViewer } from '../../three/HeadViewer';

// Düzenleme ekranı (F5–F7, F10, F11). Görev 3'te: araç paneli, görünüm düğmeleri, sıfırla/geri al/ileri al.
export function EditorScreen() {
  return (
    <Flex gap="md" h="100%" direction={{ base: 'column', md: 'row' }}>
      <Paper withBorder style={{ flex: 1, minHeight: 360 }}>
        <HeadViewer />
      </Paper>
      <Paper withBorder p="md" w={{ base: '100%', md: 340 }}>
        <Stack>
          <Title order={4}>{tr.editor.basicTools}</Title>
          <Title order={4}>{tr.editor.extraTools}</Title>
        </Stack>
      </Paper>
    </Flex>
  );
}
