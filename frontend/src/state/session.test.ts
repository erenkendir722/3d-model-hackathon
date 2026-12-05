import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { JobStatus } from '../api/types';
import { generationSeconds, isModelReady, useSessionStore } from './session';
import { useEditorStore } from './store';

const session = () => useSessionStore.getState();

const job = (job_id: string, status: JobStatus['status']): JobStatus => ({
  job_id,
  status,
  stage: status === 'done' ? 'done' : 'fitting',
  progress: status === 'done' ? 1 : 0.4,
  elapsed_s: 3,
  timings: {},
  warnings: [],
  error: null,
});

afterEach(() => vi.useRealTimers());

beforeEach(() => {
  useSessionStore.setState(useSessionStore.getInitialState(), true);
  useEditorStore.setState(useEditorStore.getInitialState(), true);
});

describe('oturum durumu', () => {
  it('model hazır değilken düzenlemeye geçilmez', () => {
    session().goTo('editor');
    expect(session().screen).toBe('upload');
    session().startJob('j1');
    session().updateJob(job('j1', 'running'));
    session().goTo('compare');
    expect(session().screen).toBe('upload');
  });

  it('iş bitince otomatik düzenleme ekranına geçer, sonra serbest gezinilir', () => {
    session().startJob('j1');
    session().updateJob(job('j1', 'done'));
    expect(isModelReady(session())).toBe(true);
    expect(session().screen).toBe('editor');
    session().goTo('compare');
    session().updateJob(job('j1', 'done')); // tekrar gelen "done" ekranı değiştirmez
    expect(session().screen).toBe('compare');
  });

  it('eski işin geç gelen cevabını yok sayar', () => {
    session().startJob('j1');
    session().startJob('j2');
    session().updateJob(job('j1', 'done'));
    expect(session().job).toBeNull();
    expect(session().screen).toBe('upload');
  });

  it('yeni iş araç değerlerini ve değişiklik kaydını sıfırlar', () => {
    useEditorStore.getState().setValue('dorsal_hump', -2);
    useEditorStore.getState().commit();
    useEditorStore.getState().reset();
    expect(useEditorStore.getState().changeLog).toHaveLength(2);
    session().startJob('j2');
    expect(useEditorStore.getState().values.dorsal_hump).toBe(0);
    expect(useEditorStore.getState().past).toHaveLength(0);
    expect(useEditorStore.getState().changeLog).toEqual([]);
  });

  it('kişi kodu yeni işte ve sıfırlamada korunur; bilgi mesajı temizlenir', () => {
    expect(session().subject).toBe('kisi1');
    session().setSubject('kisi2');
    session().showNotice('x');
    session().startJob('j1');
    expect(session().subject).toBe('kisi2');
    expect(session().notice).toBeNull();
    session().clearSession();
    session().showNotice('silindi');
    expect(session().subject).toBe('kisi2');
    expect(session().notice).toBe('silindi');
    session().dismissNotice();
    expect(session().notice).toBeNull();
  });

  it('üretim süresi "Oluştur" anından model hazır olana kadar ölçülür', () => {
    vi.useFakeTimers();
    vi.setSystemTime(10_000);
    session().startJob('j1', 7_500);
    session().updateJob(job('j1', 'running'));
    expect(generationSeconds(session())).toBeNull();
    session().updateJob(job('j1', 'done'));
    expect(generationSeconds(session())).toBe(2.5);
  });

  it('metadata yalnız güncel işe yazılır ve yeni işte temizlenir', () => {
    session().startJob('j1');
    session().setMetadata('eski', { pivot: {} });
    expect(session().metadata).toBeNull();
    session().setMetadata('j1', { pivot: { nasion: [0, 0, 0] } });
    expect(session().metadata?.pivot).toEqual({ nasion: [0, 0, 0] });
    session().startJob('j2');
    expect(session().metadata).toBeNull();
  });

  it('clearSession başa döner', () => {
    session().startJob('j1');
    session().updateJob(job('j1', 'done'));
    session().clearSession();
    expect(session()).toMatchObject({ screen: 'upload', jobId: null, job: null, startedAt: null, finishedAt: null });
  });
});
