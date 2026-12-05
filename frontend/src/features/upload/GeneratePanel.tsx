import { useEffect, useState } from 'react';
import { Alert, Button, Card, Group, Progress, Stack, Text } from '@mantine/core';
import { tr } from '../../i18n/tr';
import { useSessionStore } from '../../state/session';
import { issueText } from './issueText';
import { hasUnreadableFile, isChecking, MAX_GENERATE_MS, missingRequired, useUploadStore } from './uploadStore';

/** "Oluştur"dan bu yana geçen süre (sn), 10 Hz güncellenir. */
function useElapsedSeconds(startedAt: number | null, active: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => setNow(Date.now()), 100);
    return () => window.clearInterval(id);
  }, [active]);
  return startedAt === null ? 0 : Math.max(0, (now - startedAt) / 1000);
}

export function GeneratePanel() {
  const slots = useUploadStore((s) => s.slots);
  const generating = useUploadStore((s) => s.generating);
  const startedAt = useUploadStore((s) => s.startedAt);
  const generateFailed = useUploadStore((s) => s.generateFailed);
  const generateIssues = useUploadStore((s) => s.generateIssues);
  const generateTimedOut = useUploadStore((s) => s.generateTimedOut);
  const waitingJobId = useUploadStore((s) => s.waitingJobId);
  const keepWaiting = useUploadStore((s) => s.keepWaiting);
  const generate = useUploadStore((s) => s.generate);
  const job = useSessionStore((s) => s.job);
  const elapsed = useElapsedSeconds(startedAt, generating);

  const missing = missingRequired(slots).length > 0;
  // Uyar ama kilitleme: fotoğraf uyarıları kilitlemez; yalnız eksik ya da okunamayan dosya.
  const blocked = hasUnreadableFile(slots);
  const checking = isChecking(slots);
  const stageLabel = job && job.status === 'running' ? tr.status.stages[job.stage] : tr.upload.uploading;

  return (
    <Card withBorder radius="md" padding="md">
      <Stack gap="sm">
        <Group justify="space-between" wrap="wrap">
          <Button size="lg" onClick={() => void generate()} disabled={missing || blocked || checking} loading={generating}>
            {tr.upload.generate}
          </Button>
          {generating && (
            <Text ff="monospace" fw={600} size="lg" aria-live="polite">
              {tr.status.elapsed}: {tr.common.seconds(elapsed)}
            </Text>
          )}
        </Group>

        {generating && (
          <Stack gap={4}>
            <Text size="sm">{stageLabel}</Text>
            <Progress value={(job?.progress ?? 0) * 100} animated striped size="lg" />
          </Stack>
        )}

        {!generating && missing && (
          <Text size="sm" c="dimmed">
            {tr.upload.missingRequired}
          </Text>
        )}
        {!generating && !missing && blocked && (
          <Text size="sm" c="red.7">
            {tr.upload.unreadableFile}
          </Text>
        )}

        {generateFailed && (
          <Alert color="red">
            {generateTimedOut && waitingJobId ? (
              <Stack gap="xs" align="flex-start">
                <Text size="sm">{tr.upload.generateTimeout(MAX_GENERATE_MS / 1000)}</Text>
                <Button size="xs" variant="light" color="red" onClick={() => void keepWaiting()}>
                  {tr.upload.keepWaiting}
                </Button>
              </Stack>
            ) : generateTimedOut ? (
              <Text size="sm">{tr.upload.uploadTimeout(MAX_GENERATE_MS / 1000)}</Text>
            ) : generateIssues.length > 0 ? (
              generateIssues.map((issue) => (
                <Text key={issue.code} size="sm">
                  {issueText(issue)}
                </Text>
              ))
            ) : (
              <Text size="sm">{tr.upload.generateFailed}</Text>
            )}
          </Alert>
        )}
      </Stack>
    </Card>
  );
}
