import { useEffect, useState, type ComponentType } from 'react';
import { AppShell, Badge, Box, Button, Drawer, Group, Notification, SegmentedControl, Text, Title, Tooltip } from '@mantine/core';
import { api, USE_MOCK_API } from '../api/client';
import type { HealthResponse } from '../api/types';
import { CompareScreen } from '../features/compare/CompareScreen';
import { EditorScreen } from '../features/editor/EditorScreen';
import { ExportPanel } from '../features/export/ExportPanel';
import { UploadScreen } from '../features/upload/UploadScreen';
import { tr } from '../i18n/tr';
import { isModelReady, useSessionStore, type Screen } from '../state/session';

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
    api
      .getHealth()
      .then(setHealth)
      .catch(() => setFailed(true));
  }, []);
  if (USE_MOCK_API) return <Badge color="yellow">{tr.status.mockMode}</Badge>;
  if (failed) return <Badge color="red">{tr.status.healthDown}</Badge>;
  if (!health) return <Badge color="gray">{tr.status.connecting}</Badge>;
  return <Badge color="green">{tr.status.healthOk(health.device)}</Badge>;
}

function ScreenNav() {
  const screen = useSessionStore((s) => s.screen);
  const goTo = useSessionStore((s) => s.goTo);
  const ready = useSessionStore(isModelReady);
  return (
    <Tooltip label={tr.nav.needsModel} disabled={ready}>
      <SegmentedControl
        aria-label={tr.nav.label}
        value={screen}
        onChange={(value) => goTo(value as Screen)}
        data={[
          { value: 'upload', label: tr.nav.upload },
          { value: 'editor', label: tr.nav.editor, disabled: !ready },
          { value: 'compare', label: tr.nav.compare, disabled: !ready },
        ]}
      />
    </Tooltip>
  );
}

/** Başlıktaki "Dışa aktar" düğmesi (F12): yalnız model hazırken görünür, paneli sağdan açar. */
function ExportButton() {
  const ready = useSessionStore(isModelReady);
  const [opened, setOpened] = useState(false);
  const [confirming, setConfirming] = useState(false);
  return (
    <>
      {ready && (
        <Button size="xs" onClick={() => setOpened(true)}>
          {tr.export.title}
        </Button>
      )}
      <Drawer
        opened={opened && ready}
        onClose={() => setOpened(false)}
        closeOnEscape={!confirming}
        position="right"
        title={tr.export.title}
      >
        <ExportPanel onDeleted={() => setOpened(false)} onConfirmChange={setConfirming} />
      </Drawer>
    </>
  );
}

const NOTICE_MS = 8000;

/** Kısa bilgi mesajı (örn. "Verilerimi sil" sonrası); birkaç saniye sonra kendiliğinden kapanır. */
function NoticeToast() {
  const notice = useSessionStore((s) => s.notice);
  const dismiss = useSessionStore((s) => s.dismissNotice);
  useEffect(() => {
    if (!notice) return;
    const id = window.setTimeout(dismiss, NOTICE_MS);
    return () => window.clearTimeout(id);
  }, [notice, dismiss]);
  if (!notice) return null;
  return (
    <Notification
      color="green"
      withBorder
      role="status"
      onClose={dismiss}
      pos="fixed"
      bottom={20}
      right={20}
      maw={420}
      style={{ zIndex: 500 }}
    >
      {notice}
    </Notification>
  );
}

const SCREENS: Record<Screen, ComponentType> = {
  upload: UploadScreen,
  editor: EditorScreen,
  compare: CompareScreen,
};

// Uygulama kabuğu (Arda). Akış: Yükleme → Düzenleme ↔ Karşılaştırma.
export function App() {
  const screen = useSessionStore((s) => s.screen);
  const ScreenView = SCREENS[screen];
  return (
    <AppShell header={{ height: 56 }} padding="md">
      <AppShell.Header>
        <Group h="100%" px="md" justify="space-between" wrap="nowrap">
          <Title order={3} visibleFrom="sm">
            {tr.app.title}
          </Title>
          <ScreenNav />
          <Group gap="md" wrap="nowrap">
            <ExportButton />
            <HealthBadge />
            <LiveClock />
          </Group>
        </Group>
      </AppShell.Header>
      <AppShell.Main>
        <Box
          h="calc(100dvh - var(--app-shell-header-height, 56px) - 2 * var(--mantine-spacing-md))"
          style={{ overflowY: 'auto' }}
        >
          <ScreenView />
        </Box>
        <NoticeToast />
      </AppShell.Main>
    </AppShell>
  );
}
