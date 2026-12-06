import { afterEach, describe, expect, it, vi } from 'vitest';
import { ApiError } from '../../api/errors';
import {
  chooseOverlayPhoto,
  overlayPhotoFile,
  peekServerPhoto,
  prefetchServerPhotos,
  releaseServerPhotos,
  serverPhotoUrl,
} from './serverPhoto';

const jpeg = () => new Blob([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], { type: 'image/jpeg' });

/** Sahte istemci: her çağrıyı kaydeder; yanıtı elle bitirilebilir. */
function fakeClient(respond: (file: string) => Promise<Blob> = () => Promise.resolve(jpeg())) {
  const calls: [string, string][] = [];
  return {
    calls,
    fetchJobFile: (jobId: string, file: string) => {
      calls.push([jobId, file]);
      return respond(file);
    },
  };
}

afterEach(() => {
  releaseServerPhotos();
  vi.restoreAllMocks();
});

describe('bindirme fotoğrafı sunucudan', () => {
  it('dosya adı docs/api.md\'deki yol: photos/{slot}.jpg', () => {
    expect(overlayPhotoFile('right45')).toBe('photos/right45.jpg');
  });

  it('aynı iş ve açı için tek istek; eşzamanlı çağrılar aynı adresi alır', async () => {
    const client = fakeClient();
    const [a, b] = await Promise.all([serverPhotoUrl(client, 'is1', 'front'), serverPhotoUrl(client, 'is1', 'front')]);
    expect(a).toMatch(/^blob:/);
    expect(b).toBe(a);
    expect(client.calls).toEqual([['is1', 'photos/front.jpg']]);
    expect(peekServerPhoto('is1', 'front')).toBe(a);
    expect(await serverPhotoUrl(client, 'is1', 'front')).toBe(a);
    expect(client.calls).toHaveLength(1);
  });

  it('sunucuda yoksa (404, eski sunucu) null: çağıran yükleme önizlemesine döner', async () => {
    const client = fakeClient(() => Promise.reject(new ApiError(404, '/api/jobs/is1/photos/left90.jpg')));
    expect(await serverPhotoUrl(client, 'is1', 'left90')).toBeNull();
    expect(peekServerPhoto('is1', 'left90')).toBeNull();
  });

  it('tünelin HTML uyarı sayfası ya da boş yanıt fotoğraf sayılmaz', async () => {
    const html = fakeClient(() => Promise.resolve(new Blob(['<html>uyarı</html>'], { type: 'text/html' })));
    expect(await serverPhotoUrl(html, 'is1', 'front')).toBeNull();
    const empty = fakeClient(() => Promise.resolve(new Blob([], { type: 'image/jpeg' })));
    expect(await serverPhotoUrl(empty, 'is1', 'right45')).toBeNull();
  });

  it('yüklenirken ya da istenmemişken bilinmiyor (undefined); başka işin sonucu görünmez', async () => {
    let finish: (blob: Blob) => void = () => {};
    const client = fakeClient(() => new Promise<Blob>((resolve) => (finish = resolve)));
    const request = serverPhotoUrl(client, 'is1', 'front');
    expect(peekServerPhoto('is1', 'front')).toBeUndefined();
    expect(peekServerPhoto('is1', 'left45')).toBeUndefined();
    finish(jpeg());
    await request;
    expect(peekServerPhoto('is1', 'front')).toMatch(/^blob:/);
    expect(peekServerPhoto('is2', 'front')).toBeUndefined();
  });

  it('iş değişince eski adresler bırakılır, yeni iş için yeniden çekilir', async () => {
    const revoke = vi.spyOn(URL, 'revokeObjectURL');
    const client = fakeClient();
    const old = await serverPhotoUrl(client, 'is1', 'front');
    const fresh = await serverPhotoUrl(client, 'is2', 'front');
    expect(revoke).toHaveBeenCalledWith(old);
    expect(fresh).not.toBe(old);
    expect(client.calls).toEqual([
      ['is1', 'photos/front.jpg'],
      ['is2', 'photos/front.jpg'],
    ]);
    expect(peekServerPhoto('is1', 'front')).toBeUndefined();
  });

  it('istek sürerken bırakılırsa (oturum kapandı) adres hiç oluşturulmaz', async () => {
    const create = vi.spyOn(URL, 'createObjectURL');
    let finish: (blob: Blob) => void = () => {};
    const client = fakeClient(() => new Promise<Blob>((resolve) => (finish = resolve)));
    const request = serverPhotoUrl(client, 'is1', 'front');
    releaseServerPhotos();
    finish(jpeg());
    expect(await request).toBeNull();
    expect(create).not.toHaveBeenCalled();
    expect(peekServerPhoto('is1', 'front')).toBeUndefined();
  });
});

describe('hangi fotoğraf gösterilir (useOverlayPhotoUrl)', () => {
  const base = { jobId: 'is1', cameraSlots: ['front', 'right45'] as const, preview: 'blob:onizleme' };

  it('yalnız kamerası olan açılar çekilir', async () => {
    const client = fakeClient();
    await prefetchServerPhotos(client, 'is1', base.cameraSlots);
    expect(client.calls.map(([, file]) => file)).toEqual(['photos/front.jpg', 'photos/right45.jpg']);
  });

  it('alt görünüm ve kamerası olmayan açı → null; iş yoksa önizleme', () => {
    expect(chooseOverlayPhoto({ ...base, slot: null })).toBeNull();
    expect(chooseOverlayPhoto({ ...base, slot: 'left90' })).toBeNull();
    expect(chooseOverlayPhoto({ ...base, slot: 'front', jobId: null })).toBe('blob:onizleme');
  });

  it('yüklenirken null; sunucuda varsa o, yoksa önizleme', async () => {
    let finish: (blob: Blob) => void = () => {};
    const client = fakeClient((file) =>
      file === 'photos/front.jpg'
        ? new Promise<Blob>((resolve) => (finish = resolve))
        : Promise.reject(new ApiError(404, file)),
    );
    let settled = 0;
    const done = prefetchServerPhotos(client, 'is1', base.cameraSlots, () => settled++);
    await vi.waitFor(() => expect(settled).toBe(1)); // right45 (404) bitti, front hâlâ yükleniyor: beklemeden bildirildi
    expect(chooseOverlayPhoto({ ...base, slot: 'right45' })).toBe('blob:onizleme');
    expect(chooseOverlayPhoto({ ...base, slot: 'front' })).toBeNull();
    finish(jpeg());
    await done;
    expect(settled).toBe(2);
    expect(chooseOverlayPhoto({ ...base, slot: 'front' })).toMatch(/^blob:/);
    expect(chooseOverlayPhoto({ ...base, slot: 'front' })).not.toBe('blob:onizleme');
    expect(chooseOverlayPhoto({ ...base, slot: 'right45' })).toBe('blob:onizleme');
  });
});
