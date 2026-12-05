import { Paper, Title } from '@mantine/core';
import { tr } from '../../i18n/tr';

// Karşılaştırma ekranı (F8/F9). Görev 4'te: yan yana + perde, senkron kamera, ÖNCESİ/SONRASI etiketleri.
export function CompareScreen() {
  return (
    <Paper withBorder p="md">
      <Title order={4}>{tr.compare.sideBySide}</Title>
    </Paper>
  );
}
