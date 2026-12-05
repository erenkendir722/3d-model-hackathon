// Dışa aktarma paneli (F12): orijinal GLB, değişiklik JSON'u, OBJ + doku ZIP, düzenlenmiş GLB ve "Verilerimi sil".
// Sahip: Arda.
// Başlıktaki "Dışa aktar" düğmesi bunu bir Drawer içinde açar (app/App.tsx); yalnız model hazırken görünür.
import { useState } from 'react';
import { Alert, Anchor, Button, Divider, DownloadTrigger, Group, Modal, Stack, Text, TextInput } from '@mantine/core';
import { useLoader } from '@react-three/fiber';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { api, type JobFile } from '../../api/client';
import { ApiError } from '../../api/errors';
import { tr } from '../../i18n/tr';
import { PAFTA_MIME, paftaBlob, type PaftaFormat } from '../pafta/pafta';
import { generationSeconds, useSessionStore } from '../../state/session';
import { useEditorStore } from '../../state/store';
import { GLB_MIME } from '../../three/editedGlb';
import { useUploadStore } from '../upload/uploadStore';
import {
  buildChangeJson,
  exportFileName,
  isValidSubject,
  serializeChangeJson,
  toChangeJsonMeasurements,
  toolChanges,
} from './changeJson';
import { fetchEditedGlb } from './editedModel';

type DownloadData = () => Promise<Blob | string> | Blob | string;

interface FileRowProps {
  label: string;
  fileName: string;
  /** Alt satırdaki kısa not (örn. neden kapalı). */
  note?: string;
  disabled?: boolean;
  data?: DownloadData;
  mimeType?: string;
  onError?: (error: unknown) => void;
  onDownload?: () => void;
}

function FileRow({ label, fileName, note, disabled = false, data, mimeType, onError, onDownload }: FileRowProps) {
  const button = (download?: () => void, loading = false) => (
    <Button size="xs" variant="light" onClick={download} loading={loading} disabled={!download} style={{ flexShrink: 0 }}>
      {tr.export.download}
    </Button>
  );
  return (
    <Group justify="space-between" wrap="nowrap" gap="sm">
      <Stack gap={0} style={{ minWidth: 0 }}>
        <Text size="sm" fw={500}>
          {label}
        </Text>
        <Text size="xs" c="dimmed" ff="monospace" truncate>
          {fileName}
        </Text>
        {note && (
          <Text size="xs" c="dimmed">
            {note}
          </Text>
        )}
      </Stack>
      {data && !disabled ? (
        <DownloadTrigger data={data} fileName={fileName} mimeType={mimeType} onError={onError} onDownloadComplete={onDownload}>
          {({ download, loading }) => button(download, loading)}
        </DownloadTrigger>
      ) : (
        button()
      )}
    </Group>
  );
}

/** İndirme anındaki durumla (son onaylı değerler, tüm kayıt) değişiklik JSON'u. */
function changesJsonText(): string {
  const session = useSessionStore.getState();
  const editor = useEditorStore.getState();
  return serializeChangeJson(
    buildChangeJson({
      subject: session.subject,
      committed: editor.committed,
      changeLog: editor.changeLog,
      generationSeconds: generationSeconds(session),
      now: Date.now(),
      measurements: toChangeJsonMeasurements(editor.measurementRows),
    }),
  );
}

/** İndirme anındaki onaylı değerler ve oturum metadata'sıyla düzenlenmiş GLB. */
function editedGlbBlob(jobId: string): Promise<Blob> {
  return fetchEditedGlb(api, {
    jobId,
    committed: useEditorStore.getState().committed,
    metadata: useSessionStore.getState().metadata,
  });
}

/** İndirilemeyen dosya: sunucudaki dosyalardan biri ya da tarayıcıda üretilen düzenlenmiş GLB. */
type FailedDownload = JobFile | 'editedGlb';

interface ExportPanelProps {
  /** Veriler silinip yükleme ekranına dönüldü: Drawer kapanır. */
  onDeleted?: () => void;
  /**
   * Onay penceresi açıldı/kapandı. Drawer bu sırada Escape ile kapanmamalı: Mantine yalnız aynı yığındaki
   * pencereler arasında Escape'i paylaşır, Drawer içindeki Modal'da tek Escape ikisini birden kapatır.
   */
  onConfirmChange?: (open: boolean) => void;
}

function DeleteDataSection({ jobId, onDeleted, onConfirmChange }: ExportPanelProps & { jobId: string }) {
  const [confirming, setConfirming] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [failed, setFailed] = useState(false);

  const setOpen = (open: boolean) => {
    setConfirming(open);
    onConfirmChange?.(open);
  };

  const close = () => {
    if (deleting) return;
    setOpen(false);
    setFailed(false);
  };

  const remove = async () => {
    setDeleting(true);
    setFailed(false);
    try {
      await api.deleteJob(jobId);
    } catch (error) {
      // 404: sunucuda zaten yok (önceden silinmiş ya da sunucu yeniden başlamış); yerelde de temizlenir.
      if (!(error instanceof ApiError && error.status === 404)) {
        setDeleting(false);
        setFailed(true);
        return;
      }
    }
    const modelUrl = api.jobFileUrl(jobId, 'model.glb');
    useUploadStore.getState().clear();
    useSessionStore.getState().clearSession();
    // Dokulu model (yüz) tarayıcı belleğinde de kalmasın.
    if (modelUrl) useLoader.clear(GLTFLoader, modelUrl);
    useSessionStore.getState().showNotice(tr.export.deleted);
    onConfirmChange?.(false);
    onDeleted?.();
  };

  return (
    <Stack gap="xs">
      <Text size="xs" fw={700} tt="uppercase" c="dimmed">
        {tr.export.privacy}
      </Text>
      <Text size="sm" c="dimmed">
        {tr.export.deleteHint}
      </Text>
      <Button color="red" variant="light" onClick={() => setOpen(true)}>
        {tr.export.deleteData}
      </Button>
      <Modal
        opened={confirming}
        onClose={close}
        title={tr.export.deleteTitle}
        centered
        zIndex={400}
        closeOnClickOutside={!deleting}
        closeOnEscape={!deleting}
        withCloseButton={!deleting}
      >
        <Stack gap="md">
          <Text size="sm">{tr.export.deleteWarning}</Text>
          {failed && (
            <Alert color="red" p="xs">
              <Text size="sm">{tr.export.deleteFailed}</Text>
            </Alert>
          )}
          <Group justify="flex-end" gap="sm">
            <Button variant="default" onClick={close} disabled={deleting}>
              {tr.common.cancel}
            </Button>
            <Button color="red" onClick={() => void remove()} loading={deleting}>
              {tr.export.deleteConfirm}
            </Button>
          </Group>
        </Stack>
      </Modal>
    </Stack>
  );
}

export function ExportPanel({ onDeleted, onConfirmChange }: ExportPanelProps) {
  const jobId = useSessionStore((s) => s.jobId);
  const subject = useSessionStore((s) => s.subject);
  const setSubject = useSessionStore((s) => s.setSubject);
  const [paftaFailed, setPaftaFailed] = useState(false);
  const committed = useEditorStore((s) => s.committed);
  const [failedFile, setFailedFile] = useState<FailedDownload | null>(null);

  if (!jobId) return null;

  const validSubject = isValidSubject(subject);
  // Pafta kareleri sunucudaki modelden çizilir: sahte sunucuda kapalı.
  const paftaAvailable = api.jobFileUrl(jobId, 'model.glb') !== null;
  const paftaRow = (format: PaftaFormat): FileRowProps => ({
    label: format === 'png' ? tr.export.paftaPng : tr.export.paftaPdf,
    fileName: exportFileName(subject, format === 'png' ? 'paftaPng' : 'paftaPdf'),
    note: paftaAvailable ? tr.export.paftaNote : tr.export.noServerFile,
    disabled: !paftaAvailable || !validSubject,
    data: () => paftaBlob(jobId, format),
    mimeType: PAFTA_MIME[format],
    onError: (error) => {
      console.error('Pafta oluşturulamadı', error);
      setPaftaFailed(true);
    },
    onDownload: () => setPaftaFailed(false),
  });
  const changeCount = toolChanges(committed).length;
  // Düzenlenmiş GLB tarayıcıda üretilir: "yeni sekmede aç" orijinali açacağı için o bağlantı gösterilmez.
  const failedUrl = failedFile && failedFile !== 'editedGlb' ? api.jobFileUrl(jobId, failedFile) : null;
  const modelOnServer = api.jobFileUrl(jobId, 'model.glb') !== null;

  /** Sunucudaki dosya: adres yoksa (sahte sunucu) düğme kapalı. */
  const serverFile = (file: JobFile): Pick<FileRowProps, 'note' | 'disabled' | 'data' | 'onError' | 'onDownload'> => {
    const available = api.jobFileUrl(jobId, file) !== null;
    return {
      note: available ? undefined : tr.export.noServerFile,
      disabled: !available || !validSubject,
      data: () => api.fetchJobFile(jobId, file),
      onError: () => setFailedFile(file),
      onDownload: () => setFailedFile(null),
    };
  };

  return (
    <Stack gap="lg">
      <TextInput
        label={tr.export.subject}
        description={tr.export.subjectHint}
        value={subject}
        onChange={(event) => setSubject(event.currentTarget.value.trim())}
        error={validSubject ? undefined : tr.export.subjectInvalid}
        spellCheck={false}
        autoComplete="off"
      />

      <Stack gap="md">
        <Text size="xs" fw={700} tt="uppercase" c="dimmed">
          {tr.export.files}
        </Text>
        <FileRow label={tr.export.originalGlb} fileName={exportFileName(subject, 'originalGlb')} {...serverFile('model.glb')} />
        <FileRow
          label={tr.export.changesJson}
          fileName={exportFileName(subject, 'changes')}
          note={tr.export.changeCount(changeCount)}
          disabled={!validSubject}
          data={changesJsonText}
          mimeType="application/json"
        />
        <FileRow {...paftaRow('png')} />
        <FileRow {...paftaRow('pdf')} />
        {paftaFailed && (
          <Alert color="red" p="xs">
            <Text size="sm">{tr.export.paftaFailed}</Text>
          </Alert>
        )}
        <FileRow label={tr.export.objZip} fileName={exportFileName(subject, 'zip')} {...serverFile('export.zip')} />
        <FileRow
          label={tr.export.editedGlb}
          fileName={exportFileName(subject, 'editedGlb')}
          note={modelOnServer ? (changeCount === 0 ? tr.export.editedUnchanged : undefined) : tr.export.noServerFile}
          disabled={!modelOnServer || !validSubject}
          data={() => editedGlbBlob(jobId)}
          mimeType={GLB_MIME}
          onError={(error) => {
            console.error('Düzenlenmiş GLB üretilemedi', error);
            setFailedFile('editedGlb');
          }}
          onDownload={() => setFailedFile(null)}
        />
        {failedFile && (
          <Alert color="red" p="xs">
            <Stack gap={4}>
              <Text size="sm">{failedFile === 'editedGlb' ? tr.export.editedFailed : tr.export.downloadFailed}</Text>
              {failedUrl && (
                <Anchor href={failedUrl} target="_blank" rel="noopener" size="sm">
                  {tr.export.openDirect}
                </Anchor>
              )}
            </Stack>
          </Alert>
        )}
      </Stack>

      <Divider />
      <DeleteDataSection jobId={jobId} onDeleted={onDeleted} onConfirmChange={onConfirmChange} />
    </Stack>
  );
}
