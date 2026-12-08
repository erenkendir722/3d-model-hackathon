import { describe, expect, it } from 'vitest';
import { ApiError, issuesFromBody } from './errors';
import { jobWarningText, issueText, splitJobWarnings } from '../features/upload/issueText';
import { tr } from '../i18n/tr';
import { createMockApi } from './mock';
import type { Issue, IssueCode } from './types';

const photo = (name: string, type = 'image/jpeg') => new File([new Uint8Array([1, 2, 3])], name, { type });

function clockApi() {
  let t = 1_000_000;
  const api = createMockApi({ latencyMs: 0, durationS: 10, now: () => t });
  return { api, advance: (seconds: number) => (t += seconds * 1000) };
}

describe('sahte sunucu', () => {
  it('validate: alan açısını ve dosya adındaki uyarı kodunu döndürür', async () => {
    const { api } = clockApi();
    const res = await api.validatePhoto(photo('sag_BLURRY.jpg'), 'right45');
    expect(res.detected_view).toBe('right45');
    expect(res.yaw).toBe(45);
    expect(res.issues.map((i) => i.code)).toEqual(['BLURRY']);
    expect(res.issues[0].severity).toBe('warning');
  });

  it('validate: SWAPPED_SIDES yalnız sağ alanlarda döner', async () => {
    const { api } = clockApi();
    const onRight = await api.validatePhoto(photo('ters_SWAPPED_SIDES.png'), 'right45');
    expect(onRight.issues.map((i) => i.code)).toEqual(['SWAPPED_SIDES']);
    const onLeft = await api.validatePhoto(photo('ters_SWAPPED_SIDES.png'), 'left45');
    expect(onLeft.issues).toEqual([]);
  });

  it('validate: slot yoksa açı dosya adından tahmin edilir (toplu bırakma)', async () => {
    const { api } = clockApi();
    expect((await api.validatePhoto(photo('kisi1_on.jpg'))).detected_view).toBe('front');
    expect((await api.validatePhoto(photo('IMG_sag45.jpg'))).detected_view).toBe('right45');
    expect((await api.validatePhoto(photo('left90.png'))).detected_view).toBe('left90');
    const unknown = await api.validatePhoto(photo('IMG_0042.jpg'));
    expect(unknown).toMatchObject({ detected_view: null, yaw: null });
  });

  it('validate: fotoğraf olmayan dosyada UNSUPPORTED_FILE', async () => {
    const { api } = clockApi();
    const res = await api.validatePhoto(photo('not.txt', 'text/plain'));
    expect(res.issues[0]).toMatchObject({ code: 'UNSUPPORTED_FILE', severity: 'error' });
  });

  it('reconstruct: zorunlu fotoğraf eksikse 400 + MISSING_PHOTO', async () => {
    const { api } = clockApi();
    const err = await api.reconstruct({ photos: { front: photo('a.jpg') } }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(400);
    expect((err as ApiError).issues[0].code).toBe('MISSING_PHOTO');
  });

  it('iş aşamaları sırayla ilerler ve süre sonunda biter', async () => {
    const { api, advance } = clockApi();
    const { job_id } = await api.reconstruct({
      photos: { front: photo('a.jpg'), right45: photo('b.jpg'), left45: photo('c.jpg') },
    });
    const first = await api.getJob(job_id);
    expect(first).toMatchObject({ status: 'running', stage: 'io', progress: 0 });

    advance(5);
    const middle = await api.getJob(job_id);
    expect(middle.status).toBe('running');
    expect(middle.progress).toBeCloseTo(0.5);
    expect(['fitting', 'nose_refine']).toContain(middle.stage);

    advance(6);
    const done = await api.getJob(job_id);
    expect(done).toMatchObject({ status: 'done', stage: 'done', progress: 1, elapsed_s: 10 });
    expect(done.timings.total).toBe(10);
  });

  it('photos/<alan>.jpg yüklenen fotoğrafı döndürür; yüklenmeyen alan ve silinen iş 404', async () => {
    const { api } = clockApi();
    const front = photo('a.jpg');
    const { job_id } = await api.reconstruct({ photos: { front, right45: photo('b.jpg'), left45: photo('c.jpg') } });
    expect(await api.fetchJobFile(job_id, 'photos/front.jpg')).toBe(front);
    await expect(api.fetchJobFile(job_id, 'photos/left90.jpg')).rejects.toMatchObject({ status: 404 });
    await expect(api.fetchJobFile(job_id, 'model.glb')).rejects.toMatchObject({ status: 404 });
    await api.deleteJob(job_id);
    await expect(api.fetchJobFile(job_id, 'photos/front.jpg')).rejects.toMatchObject({ status: 404 });
  });

  it('silinen iş 404 döner', async () => {
    const { api } = clockApi();
    const { job_id } = await api.reconstruct({
      photos: { front: photo('a.jpg'), right45: photo('b.jpg'), left45: photo('c.jpg') },
    });
    await api.deleteJob(job_id);
    await expect(api.getJob(job_id)).rejects.toMatchObject({ status: 404 });
  });
});

describe('hata gövdesi', () => {
  it('sözleşme ve FastAPI detail biçimlerini okur', () => {
    const issues = [{ code: 'MISSING_PHOTO', severity: 'error', message: 'x' }];
    expect(issuesFromBody({ issues })).toEqual(issues);
    expect(issuesFromBody({ detail: { issues } })).toEqual(issues);
    expect(issuesFromBody({ detail: 'Not Found' })).toEqual([]);
    expect(issuesFromBody(null)).toEqual([]);
  });
});

describe('uyar ama kilitleme sözleşmesi (docs/api.md)', () => {
  const photos = (front = 'on.jpg') => ({ front: photo(front), right45: photo('sag.jpg'), left45: photo('sol.jpg') });

  it('validate üretim kodlarını (MISSING_PHOTO, PIPELINE_FAILED) döndürmez', async () => {
    const { api } = clockApi();
    const res = await api.validatePhoto(photo('on_MISSING_PHOTO_PIPELINE_FAILED_NOSE_OCCLUDED.jpg'), 'front');
    expect(res.issues.map((i) => i.code)).toEqual(['NOSE_OCCLUDED']);
  });

  it('ön fotoğrafta yüz yoksa iş yedek yolla biter, uyarı warnings içinde döner', async () => {
    const { api, advance } = clockApi();
    const { job_id } = await api.reconstruct({ photos: photos('on_FACE_NOT_FOUND.jpg') });
    advance(11);
    const job = await api.getJob(job_id);
    expect(job.status).toBe('done');
    expect(job.warnings).toMatchObject([{ code: 'FACE_NOT_FOUND', severity: 'warning' }]);
    expect((await api.getMetadata(job_id)).warnings).toHaveLength(1);
  });

  it('validate yedek yol uyarılarını (yalnız iş kodları) döndürmez', async () => {
    const { api } = clockApi();
    const res = await api.validatePhoto(photo('on_PLACEHOLDER_HEAD_PROFILE_DROPPED_BLURRY.jpg'), 'front');
    expect(res.issues.map((i) => i.code)).toEqual(['BLURRY']);
  });

  it('yedek yol uyarısı dosya adından işin warnings listesine gelir', async () => {
    const { api, advance } = clockApi();
    const { job_id } = await api.reconstruct({
      photos: { ...photos('on_PLACEHOLDER_HEAD.jpg'), right90: photo('sag90_PROFILE_DROPPED.jpg') },
    });
    advance(11);
    const job = await api.getJob(job_id);
    expect(job.status).toBe('done');
    expect(job.warnings.map((w) => w.code)).toEqual(['PLACEHOLDER_HEAD', 'PROFILE_DROPPED']);
    expect(job.warnings.every((w) => w.severity === 'warning')).toBe(true);
  });

  it('sağlık yanıtı bütün bileşenleri hazır döndürür', async () => {
    const { api } = clockApi();
    const health = await api.getHealth();
    expect(Object.values(health.components).every((c) => c?.ok)).toBe(true);
  });

  it('PIPELINE_FAILED: iş üretimin ortasında hatayla biter', async () => {
    const { api, advance } = clockApi();
    const { job_id } = await api.reconstruct({ photos: photos('on_PIPELINE_FAILED.jpg') });
    advance(1);
    expect((await api.getJob(job_id)).status).toBe('running');
    advance(4);
    const job = await api.getJob(job_id);
    expect(job.status).toBe('error');
    expect(job.error).toMatchObject({ code: 'PIPELINE_FAILED', severity: 'error' });
  });
});

describe('iş uyarısı metni', () => {
  const warning = (code: IssueCode): Issue => ({ code, severity: 'warning', message: 'yedek' });

  it('iş bittikten sonra geçmiş zamanlı metin; yoksa fotoğraf metni', () => {
    expect(jobWarningText(warning('FACE_NOT_FOUND'))).toBe(tr.jobWarnings.FACE_NOT_FOUND);
    expect(jobWarningText(warning('BLURRY'))).toBe(tr.issues.BLURRY);
    expect(issueText(warning('NOSE_OCCLUDED'))).toBe(tr.issues.NOSE_OCCLUDED);
  });

  it('yalnız iş kodlarının metni issues içinden gelir', () => {
    expect(jobWarningText(warning('PROFILE_DROPPED'))).toBe(tr.issues.PROFILE_DROPPED);
  });

  it('kişiye özgü olmayan model uyarıları ayrılır, sıra korunur', () => {
    const { notPersonal, other } = splitJobWarnings([
      warning('PROFILE_DROPPED'),
      warning('PLACEHOLDER_HEAD'),
      warning('TEXTURE_DEGRADED'),
      warning('AVERAGE_FACE'),
    ]);
    expect(notPersonal.map((w) => w.code)).toEqual(['PLACEHOLDER_HEAD', 'AVERAGE_FACE']);
    expect(other.map((w) => w.code)).toEqual(['PROFILE_DROPPED', 'TEXTURE_DEGRADED']);
  });
});
