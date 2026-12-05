import { describe, expect, it } from 'vitest';
import { ApiError } from '../../api/errors';
import { createMockApi } from '../../api/mock';
import { TOOL_IDS, TOOLS } from '../../config/tools';
import { sliderRange, stepPrecision } from './sliderMath';
import { fetchJobMetadata, isFlameModel } from './useJobMetadata';

const photo = (name: string) => new File([new Uint8Array([1])], name, { type: 'image/jpeg' });
const photos = { front: photo('a.jpg'), right45: photo('b.jpg'), left45: photo('c.jpg') };

describe('kaydırıcı hassasiyeti', () => {
  it('adımın ondalık basamağı', () => {
    expect(stepPrecision(0.1)).toBe(1);
    expect(stepPrecision(0.5)).toBe(1);
    expect(stepPrecision(1)).toBe(0);
    expect(stepPrecision(0.05)).toBe(2);
  });

  it('her araçta adım, hassasiyetle tam ifade edilir (aralık sınırları adıma oturur)', () => {
    for (const id of TOOL_IDS) {
      const { step, min, max } = TOOLS[id];
      const scale = 10 ** stepPrecision(step);
      expect(Math.abs(step * scale - Math.round(step * scale))).toBeLessThan(1e-9);
      expect(Math.abs((max - min) / step - Math.round((max - min) / step))).toBeLessThan(1e-9);
    }
  });
});

describe('kaydırıcı aralığı (deformer.limits)', () => {
  const hump = TOOLS.dorsal_hump; // −4…+2 mm, adım 0,1

  it('sınır yoksa aracın aralığı', () => {
    expect(sliderRange(hump)).toEqual({ min: -4, max: 2 });
    expect(sliderRange(hump, {})).toEqual({ min: -4, max: 2 });
  });

  it('kemeri az olan burun: azaltma kemer yüksekliğiyle sınırlı', () => {
    expect(sliderRange(hump, { min: -1, max: 2 })).toEqual({ min: -1, max: 2 });
  });

  it('sınır adıma içe doğru yuvarlanır (burun gösterilen değere ulaşır)', () => {
    expect(sliderRange(hump, { min: -1.2345, max: 1.98 })).toEqual({ min: -1.2, max: 1.9 });
    expect(sliderRange(hump, { min: -0.3 })).toEqual({ min: -0.3, max: 2 }); // −0,3 / 0,1 gürültüsü adım kaybettirmez
  });

  it('aracın aralığından geniş sınır aralığı genişletmez; 0 hep içeride', () => {
    expect(sliderRange(hump, { min: -10, max: 10 })).toEqual({ min: -4, max: 2 });
    expect(sliderRange(hump, { min: 0.5 })).toEqual({ min: 0, max: 2 });
    expect(sliderRange(hump, { min: Number.NaN })).toEqual({ min: -4, max: 2 });
  });
});

describe('metadata yükleme', () => {
  it('sahte sunucu: pivot ve video kare sayısı', async () => {
    const api = createMockApi({ latencyMs: 0 });
    const { job_id } = await api.reconstruct({ photos, video: new File([new Uint8Array([0])], 'v.mov') });
    const metadata = await fetchJobMetadata(api, job_id, { delayMs: 0 });
    expect(metadata?.pivot).toHaveProperty('pronasale');
    expect(metadata?.inputs_used?.video_frames).toBeGreaterThan(0);
    expect(api.jobFileUrl(job_id, 'model.glb')).toBeNull();
  });

  it('geçici hatada yeniden dener', async () => {
    let calls = 0;
    const flaky = {
      getMetadata: async () => {
        calls += 1;
        if (calls < 3) throw new ApiError(503, '/metadata.json');
        return { pivot: { nasion: [0, 0.03, 0.09] } };
      },
    };
    const metadata = await fetchJobMetadata(flaky, 'j', { retries: 3, delayMs: 0 });
    expect(calls).toBe(3);
    expect(metadata?.pivot).toEqual({ nasion: [0, 0.03, 0.09] });
  });

  it('hep başarısızsa null döner (akış durmaz)', async () => {
    const broken = { getMetadata: async () => Promise.reject(new Error('ağ yok')) };
    expect(await fetchJobMetadata(broken, 'j', { retries: 2, delayMs: 0 })).toBeNull();
  });

  it('iptal edilince yeni deneme yapmaz', async () => {
    let calls = 0;
    const broken = {
      getMetadata: async () => {
        calls += 1;
        throw new Error('ağ yok');
      },
    };
    let cancelled = false;
    const pending = fetchJobMetadata(broken, 'j', { retries: 5, delayMs: 0, isCancelled: () => cancelled });
    cancelled = true;
    expect(await pending).toBeNull();
    expect(calls).toBe(1);
  });
});

describe('ölçüm yalnız FLAME modelde (metadata.topology)', () => {
  it('FLAME2023 ve "FLAME 2023 (…)" ölçülür; yedek yol ve eksik metadata ölçülmez', () => {
    expect(isFlameModel({ topology: 'FLAME2023' })).toBe(true);
    expect(isFlameModel({ topology: 'FLAME 2023 (5023 vertex)' })).toBe(true);
    expect(isFlameModel({ topology: 'PLACEHOLDER' })).toBe(false);
    expect(isFlameModel({})).toBe(false);
    expect(isFlameModel(null)).toBe(false);
  });
});
