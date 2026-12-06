import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { Api } from '../../api/client';
import { ApiError } from '../../api/errors';
import type { JobStatus } from '../../api/types';
import { tr } from '../../i18n/tr';
import { useSessionStore } from '../../state/session';
import { hasUnreadableFile, MAX_GENERATE_MS, missingRequired, useUploadStore } from './uploadStore';

// Gerçek ağ yerine hızlı sahte sunucu (gecikme yok, üretim 50 ms).
const mocked = vi.hoisted(() => ({ api: null as unknown as Api }));
vi.mock('../../api/client', async () => {
  const { createMockApi } = await import('../../api/mock');
  mocked.api = createMockApi({ latencyMs: 0, durationS: 0.05 });
  return { api: mocked.api };
});

const upload = () => useUploadStore.getState();
const photo = (name: string) => new File([new Uint8Array([1, 2, 3])], name, { type: 'image/jpeg' });
const running = (job_id: string): JobStatus => ({
  job_id,
  status: 'running',
  stage: 'fitting',
  progress: 0.5,
  elapsed_s: 0,
  timings: {},
  warnings: [],
  error: null,
});

async function fillRequired() {
  await upload().setFile('front', photo('on.jpg'));
  await upload().setFile('right45', photo('sag.jpg'));
  await upload().setFile('left45', photo('sol.jpg'));
}

beforeEach(() => {
  vi.restoreAllMocks();
  useUploadStore.setState(useUploadStore.getInitialState(), true);
  useSessionStore.setState(useSessionStore.getInitialState(), true);
});

describe('yükleme durumu', () => {
  it('dosya eklenince kontrol edilir; uyarı kodu alana işlenir', async () => {
    await upload().setFile('front', photo('on_BLURRY.jpg'));
    const entry = upload().slots.front!;
    expect(entry.status).toBe('warning');
    expect(entry.issues.map((i) => i.code)).toEqual(['BLURRY']);
    expect(hasUnreadableFile(upload().slots)).toBe(false);
  });

  it('uyar ama kilitleme: fotoğraf uyarıları "Oluştur"u kilitlemez', async () => {
    await fillRequired();
    await upload().setFile('left45', photo('sol_FACE_NOT_FOUND.jpg'));
    await upload().setFile('front', photo('on_WRONG_POSE_MULTIPLE_FACES_NOSE_OCCLUDED.jpg'));
    expect(upload().slots.left45!.status).toBe('warning');
    expect(upload().slots.front!.status).toBe('warning');
    expect(hasUnreadableFile(upload().slots)).toBe(false);
    await upload().generate();
    expect(useSessionStore.getState().screen).toBe('editor');
  });

  it('okunamayan dosya kilitler; dosya değişince kilit kalkar', async () => {
    await fillRequired();
    await upload().setFile('left45', new File([new Uint8Array([1])], 'sol.txt', { type: 'text/plain' }));
    expect(upload().slots.left45!.status).toBe('error');
    expect(hasUnreadableFile(upload().slots)).toBe(true);
    await upload().generate();
    expect(useSessionStore.getState().jobId).toBeNull();
    await upload().setFile('left45', photo('sol.jpg'));
    expect(hasUnreadableFile(upload().slots)).toBe(false);
    await upload().generate();
    expect(useSessionStore.getState().screen).toBe('editor');
  });

  it('iş PIPELINE_FAILED ile biterse hata gösterilir, düzenleyiciye geçilmez', async () => {
    await fillRequired();
    await upload().setFile('front', photo('on_PIPELINE_FAILED.jpg'));
    await upload().generate();
    expect(upload().generateFailed).toBe(true);
    expect(upload().generateIssues.map((i) => i.code)).toEqual(['PIPELINE_FAILED']);
    expect(useSessionStore.getState().screen).toBe('upload');
  });

  it('kontrol isteği başarısız olursa fotoğraf "kontrol edilemedi" olarak kullanılabilir kalır', async () => {
    vi.spyOn(mocked.api, 'validatePhoto').mockRejectedValueOnce(new Error('ağ yok'));
    await upload().setFile('front', photo('on.jpg'));
    expect(upload().slots.front!.status).toBe('unchecked');
    expect(hasUnreadableFile(upload().slots)).toBe(false);
  });

  it('zorunlu fotoğraf eksikse MISSING_PHOTO gösterilir', async () => {
    await upload().setFile('front', photo('on.jpg'));
    expect(missingRequired(upload().slots)).toEqual(['right45', 'left45']);
    await upload().generate();
    expect(upload().generateFailed).toBe(true);
    expect(upload().generateIssues[0].code).toBe('MISSING_PHOTO');
  });

  it('sağ ve sol yer değiştirir ve yeniden kontrol edilir', async () => {
    await fillRequired();
    await upload().setFile('right90', photo('profil.jpg'));
    const right = upload().slots.right45!.original;
    const left = upload().slots.left45!.original;
    await upload().swapSides();
    const { slots } = upload();
    expect(slots.right45!.original).toBe(left);
    expect(slots.left45!.original).toBe(right);
    expect(slots.left90!.original.name).toBe('profil.jpg');
    expect(slots.right90).toBeUndefined();
    expect(slots.left45!.status).toBe('ok');
  });

  it('"Yerlerini değiştir" sonrası ters taraf uyarısı kalkar', async () => {
    await fillRequired();
    await upload().setFile('right45', photo('ters_SWAPPED_SIDES.jpg'));
    expect(upload().slots.right45!.status).toBe('warning');
    expect(hasUnreadableFile(upload().slots)).toBe(false); // uyar ama kilitleme
    await upload().swapSides();
    expect(upload().slots.left45!.original.name).toBe('ters_SWAPPED_SIDES.jpg');
    expect(upload().slots.left45!.status).toBe('ok');
    expect(upload().slots.right45!.status).toBe('ok');
    expect(hasUnreadableFile(upload().slots)).toBe(false);
  });

  it('üretim: istek → yoklama → model hazır → düzenleme ekranı, süre ölçülür', async () => {
    const reconstruct = vi.spyOn(mocked.api, 'reconstruct');
    await fillRequired();
    await upload().setFile('video', new File([new Uint8Array([0])], 'video.mov', { type: 'video/quicktime' }));
    await upload().generate();

    const sent = reconstruct.mock.calls[0][0];
    expect(Object.keys(sent.photos).sort()).toEqual(['front', 'left45', 'right45']);
    expect(sent.video?.name).toBe('video.mov');

    const session = useSessionStore.getState();
    expect(session.job?.status).toBe('done');
    expect(session.screen).toBe('editor');
    expect(session.startedAt).toBe(upload().startedAt);
    expect(session.finishedAt).not.toBeNull();
    expect(upload().generating).toBe(false);
  });

  it('sunucu 400 dönerse issues gösterilir', async () => {
    vi.spyOn(mocked.api, 'reconstruct').mockRejectedValueOnce(
      new ApiError(400, '/api/reconstruct', [{ code: 'UNSUPPORTED_FILE', severity: 'error', message: 'x' }]),
    );
    await fillRequired();
    await upload().generate();
    expect(upload().generateFailed).toBe(true);
    expect(upload().generateIssues[0].code).toBe('UNSUPPORTED_FILE');
    expect(upload().generating).toBe(false);
  });

  it('iş hata ile biterse hata gösterilir, düzenleyiciye geçilmez', async () => {
    vi.spyOn(mocked.api, 'getJob').mockResolvedValueOnce({
      job_id: 'mock-x',
      status: 'error',
      stage: 'fitting',
      progress: 0.3,
      elapsed_s: 2,
      timings: {},
      warnings: [],
      error: { code: 'FACE_NOT_FOUND', severity: 'error', message: 'x' },
    });
    vi.spyOn(mocked.api, 'reconstruct').mockResolvedValueOnce({ job_id: 'mock-x' });
    await fillRequired();
    await upload().generate();
    expect(upload().generateIssues[0].code).toBe('FACE_NOT_FOUND');
    expect(useSessionStore.getState().screen).toBe('upload');
  });

  it('üretim üst süre sınırında bitmezse yoklama bırakılır, zaman aşımı gösterilir', async () => {
    await fillRequired();
    vi.useFakeTimers();
    try {
      const getJob = vi.spyOn(mocked.api, 'getJob').mockImplementation(async (jobId) => running(jobId));
      const done = upload().generate();
      await vi.advanceTimersByTimeAsync(MAX_GENERATE_MS - 1_000);
      expect(upload().generating).toBe(true);
      await vi.advanceTimersByTimeAsync(2_000);
      await done;
      expect(upload().generating).toBe(false);
      expect(upload().generateFailed).toBe(true);
      expect(upload().generateTimedOut).toBe(true);
      expect(useSessionStore.getState().screen).toBe('upload');

      const calls = getJob.mock.calls.length;
      await vi.advanceTimersByTimeAsync(5_000);
      expect(getJob.mock.calls.length).toBe(calls); // yoklama gerçekten durdu
    } finally {
      vi.useRealTimers();
    }
  });

  it('cevap vermeyen yoklama isteği de süre dolunca kesilir', async () => {
    await fillRequired();
    vi.useFakeTimers();
    try {
      vi.spyOn(mocked.api, 'getJob').mockImplementation(() => new Promise<JobStatus>(() => {}));
      const done = upload().generate();
      await vi.advanceTimersByTimeAsync(MAX_GENERATE_MS);
      await done;
      expect(upload().generateTimedOut).toBe(true);
      expect(upload().generating).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it('"Beklemeye devam et": aynı işi yoklar, yeni iş açmaz', async () => {
    await fillRequired();
    vi.useFakeTimers();
    try {
      const reconstruct = vi.spyOn(mocked.api, 'reconstruct');
      let ready = false;
      vi.spyOn(mocked.api, 'getJob').mockImplementation(async (jobId) =>
        ready ? { ...running(jobId), status: 'done', stage: 'done', progress: 1 } : running(jobId),
      );
      const first = upload().generate();
      await vi.advanceTimersByTimeAsync(MAX_GENERATE_MS + 1_000);
      await first;
      const jobId = upload().waitingJobId;
      expect(upload().generateTimedOut).toBe(true);
      expect(jobId).toBe(useSessionStore.getState().jobId);

      ready = true;
      const again = upload().keepWaiting();
      expect(upload().generating).toBe(true);
      expect(upload().generateTimedOut).toBe(false);
      await vi.advanceTimersByTimeAsync(1_000);
      await again;
      expect(reconstruct).toHaveBeenCalledTimes(1);
      expect(useSessionStore.getState().jobId).toBe(jobId);
      expect(useSessionStore.getState().screen).toBe('editor');
      expect(upload().generateFailed).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it('"Beklemeye devam et" de 90 sn sonra yeniden durur', async () => {
    await fillRequired();
    vi.useFakeTimers();
    try {
      vi.spyOn(mocked.api, 'getJob').mockImplementation(async (jobId) => running(jobId));
      const first = upload().generate();
      await vi.advanceTimersByTimeAsync(MAX_GENERATE_MS + 1_000);
      await first;
      const again = upload().keepWaiting();
      await vi.advanceTimersByTimeAsync(MAX_GENERATE_MS + 1_000);
      await again;
      expect(upload().generateTimedOut).toBe(true);
      expect(upload().generating).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it('fotoğraflar gönderilirken süre dolarsa beklenecek iş yoktur', async () => {
    await fillRequired();
    vi.useFakeTimers();
    try {
      const getJob = vi.spyOn(mocked.api, 'getJob');
      vi.spyOn(mocked.api, 'reconstruct').mockImplementation(() => new Promise(() => {}));
      const first = upload().generate();
      await vi.advanceTimersByTimeAsync(MAX_GENERATE_MS);
      await first;
      expect(upload().generateTimedOut).toBe(true);
      expect(upload().waitingJobId).toBeNull();
      await upload().keepWaiting();
      expect(upload().generating).toBe(false);
      expect(getJob).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it('yeni üretim önceki zaman aşımı bayrağını temizler', async () => {
    useUploadStore.setState({ generateFailed: true, generateTimedOut: true });
    await fillRequired();
    await upload().generate();
    expect(upload().generateTimedOut).toBe(false);
    expect(useSessionStore.getState().screen).toBe('editor');
  });
});

describe('toplu bırakma', () => {
  const video = () => new File([new Uint8Array([0])], 'cekim.MOV', { type: 'video/quicktime' });

  it('açısı tanınan alanına, tanınmayan sıradaki boş alana, video video alanına', async () => {
    const validate = vi.spyOn(mocked.api, 'validatePhoto');
    await upload().addFiles([photo('IMG_1.jpg'), video(), photo('sol45.jpg'), photo('kisi_on_BLURRY.jpg'), photo('IMG_2.jpg')]);
    const { slots, bulkChecking, bulkLeftovers } = upload();
    expect(slots.front!.original.name).toBe('kisi_on_BLURRY.jpg');
    expect(slots.left45!.original.name).toBe('sol45.jpg');
    expect(slots.right45!.original.name).toBe('IMG_1.jpg');
    expect(slots.right90!.original.name).toBe('IMG_2.jpg');
    expect(slots.video!.original.name).toBe('cekim.MOV');
    expect(slots.left90).toBeUndefined();
    // Tanınan açıda ilk kontrolün sonucu kullanılır (uyarı korunur); sıraya düşenler alanıyla yeniden kontrol edilir.
    expect(slots.front!.status).toBe('warning');
    expect(slots.right45!.status).toBe('ok');
    const slotted = validate.mock.calls.filter(([, slot]) => slot !== undefined).map(([file, slot]) => [file.name, slot]);
    expect(slotted.sort()).toEqual([
      ['IMG_1.jpg', 'right45'],
      ['IMG_2.jpg', 'right90'],
    ]);
    expect(bulkChecking).toBe(false);
    expect(bulkLeftovers).toEqual([]);
  });

  it('dolu alanlar korunur; yer kalmayan dosyalar adlarıyla bildirilir', async () => {
    await upload().setFile('front', photo('eski_on.jpg'));
    await upload().addFiles([photo('a.jpg'), photo('b.jpg'), photo('c.jpg'), photo('d.jpg'), photo('e.jpg')]);
    const { slots, bulkLeftovers } = upload();
    expect(slots.front!.original.name).toBe('eski_on.jpg');
    expect([slots.right45, slots.left45, slots.right90, slots.left90].map((e) => e!.original.name)).toEqual([
      'a.jpg',
      'b.jpg',
      'c.jpg',
      'd.jpg',
    ]);
    expect(bulkLeftovers).toEqual(['e.jpg']);
  });

  it('açı tahmini isteği düşerse fotoğraf yine yerleşir ve alanıyla kontrol edilir', async () => {
    vi.spyOn(mocked.api, 'validatePhoto').mockRejectedValueOnce(new Error('ağ yok'));
    await upload().addFiles([photo('on.jpg')]);
    expect(upload().slots.front!.status).toBe('ok');
  });

  it('"Taşı": boş alana taşır, dolu alanla yer değiştirir ve yeniden kontrol eder', async () => {
    await upload().setFile('front', photo('a.jpg'));
    await upload().setFile('right45', photo('ters_SWAPPED_SIDES.jpg'));
    expect(upload().slots.right45!.status).toBe('warning');

    await upload().moveFile('right45', 'left45');
    expect(upload().slots.right45).toBeUndefined();
    expect(upload().slots.left45!.original.name).toBe('ters_SWAPPED_SIDES.jpg');
    expect(upload().slots.left45!.status).toBe('ok'); // sol alanda uyarı yok

    await upload().moveFile('front', 'left45');
    expect(upload().slots.front!.original.name).toBe('ters_SWAPPED_SIDES.jpg');
    expect(upload().slots.left45!.original.name).toBe('a.jpg');
  });
});

describe('üretim süre sınırı', () => {
  it('yarışmanın 10 dakikalık sınırından önce vazgeçmez', () => {
    expect(MAX_GENERATE_MS).toBeGreaterThan(10 * 60_000);
  });

  it('zaman aşımı metni süreyi dakikayla, tam dakika değilse saniyeyle söyler', () => {
    expect(tr.upload.generateTimeout(MAX_GENERATE_MS / 1000)).toContain('15 dakika içinde');
    expect(tr.upload.uploadTimeout(MAX_GENERATE_MS / 1000)).toContain('15 dakika içinde');
    expect(tr.upload.generateTimeout(90)).toContain('90 saniye içinde');
  });
});
