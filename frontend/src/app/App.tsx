import { useEffect, useState } from 'react';
import { AppShell, Badge, Group, Paper, Stack, Text, Title } from '@mantine/core';
import { getHealth } from '../api/client';
import type { HealthResponse } from '../api/types';
import { tr } from '../i18n/tr';
import { HeadViewer } from '../three/HeadViewer';

/** Başlıkta saniyeli canlı saat: ekran kaydında süre ölçümü için (PDF §10.2, F18). */
function LiveClock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const id = window.setInterval(() => setNow(new Date()), 250);
    return () => window.clearInterval(id);
  }, []);
  return (
    <Text ff="monospace" fw={600} aria-label={tr.app.clockLabel}>
      {now.toLocaleTimeString('tr-TR')}
    </Text>
  );
}

function HealthBadge() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setFailed(true));
  }, []);
  if (failed) return <Badge color="red">{tr.status.healthDown}</Badge>;
  if (!health) return <Badge color="gray">{tr.status.connecting}</Badge>;
  return <Badge color="green">{tr.status.healthOk(health.device)}</Badge>;
}

// Uygulama kabuğu (Arda). Akış: Yükleme → Düzenleme ↔ Karşılaştırma. Şimdilik yer tutucu.
export function App() {
  return (
    <AppShell header={{ height: 56 }} padding="md">
      <AppShell.Header>
        <Group h="100%" px="md" justify="space-between">
          <Title order={3}>{tr.app.title}</Title>
          <Group gap="md">
            <HealthBadge />
            <LiveClock />
          </Group>
        </Group>
      </AppShell.Header>
      <AppShell.Main>
        <Stack>
          <Paper withBorder p="md">
            <Text c="dimmed">{tr.upload.empty}</Text>
          </Paper>
          <Paper withBorder style={{ height: 420 }}>
            <HeadViewer />
          </Paper>
        </Stack>
      </AppShell.Main>
    </AppShell>
  );
}
