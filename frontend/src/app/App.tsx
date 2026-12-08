import { useEffect, useState, type ComponentType } from 'react';
import { AppShell, Badge, Box, Button, Drawer, Group, Notification, SegmentedControl, Text, Title, Tooltip } from '@mantine/core';
import { api, USE_MOCK_API } from '../api/client';
import { missingComponents } from '../api/health';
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
  // Eksik bileşen (FLAME, YOLO-pose…) akışı sessizce yedeğe düşürüyordu: model üretilmeden söylenir (Faz 0.4).
  const missing = missingComponents(health);
  if (missing.length > 0) {
    return (
      <Tooltip label={tr.status.healthMissingHint} multiline w={300}>
        <Badge color="orange">{tr.status.healthMissing(missing.map((key) => tr.status.components[key]))}</Badge>
      </Tooltip>
    );
  }
  return <Badge color="green">{tr.status.healthOk(health.device)}</Badge>;
}

function ScreenNav({ fullWidth = false }: { fullWidth?: boolean }) {
  const screen = useSessionStore((s) => s.screen);
  const goTo = useSessionStore((s) => s.goTo);
  const ready = useSessionStore(isModelReady);
  return (
    <Tooltip label={tr.nav.needsModel} disabled={ready}>
      <SegmentedControl
        fullWidth={fullWidth}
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
// Başlık genişliği: her şey tek satırda ~920 px ister. md (992 px) altında başlık gizlenir; sm (768 px) altında
// ekran seçimi ikinci satıra tam genişlikte iner ve canlı saat gizlenir (saat masaüstü ekran kaydı içindir, F18).
export function App() {
  const screen = useSessionStore((s) => s.screen);
  const ScreenView = SCREENS[screen];
  return (
    <AppShell header={{ height: { base: 100, sm: 56 } }} padding="md">
      <AppShell.Header>
        <Group h={56} px="md" justify="space-between" wrap="nowrap">
          <Title order={3} visibleFrom="md" style={{ whiteSpace: 'nowrap' }}>
            {tr.app.title}
          </Title>
          <Box visibleFrom="sm">
            <ScreenNav />
          </Box>
          {/* Telefonda bu satırda yalnız bu grup var: sağa yaslanır. Geniş ekranda eski yerleşim (space-between). */}
          <Group gap="md" wrap="nowrap" ml={{ base: 'auto', sm: 0 }}>
            <ExportButton />
            <HealthBadge />
            <Box visibleFrom="sm">
              <LiveClock />
            </Box>
          </Group>
        </Group>
        <Box hiddenFrom="sm" px="md">
          <ScreenNav fullWidth />
        </Box>
      </AppShell.Header>
      <AppShell.Main>
        {/* key: ekran değişince kaydırma başa döner (telefonda yükleme ekranının sonunda basılan düğme, düzenleme
            ekranını araç listesinin ortasında açıyordu). */}
        <Box
          key={screen}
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
