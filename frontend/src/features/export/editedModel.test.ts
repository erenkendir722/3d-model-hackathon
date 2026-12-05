import { describe, expect, it, vi } from 'vitest';
import type { Api, JobMetadata } from '../../api/client';
import { zeroValues } from '../../state/store';
import type { EditedGlbInput } from '../../three/editedGlb';
import { fetchEditedGlb } from './editedModel';

const BYTES = Uint8Array.from([1, 2, 3, 4]);

const client = (fetchJobFile: Api['fetchJobFile'] = async () => new Blob([BYTES])) => ({
  fetchJobFile: vi.fn(fetchJobFile),
});

const metadata: JobMetadata = { vertex_map: [0, 1, 1, 2], pivot: { pronasale: [0, 0, 0.1] } };
const committed = { ...zeroValues(), dorsal_hump: -2, tip_rotation: 5 };

describe('düzenlenmiş model (GLB) indirmesi', () => {
  it('görüntüleyiciyle aynı girdiler: sunucudaki model.glb baytları, onaylı değerler, vertex_map ve pivot', async () => {
    const api = client();
    const result = new Blob(['glb']);
    const build = vi.fn(async (_input: EditedGlbInput) => result);

    await expect(fetchEditedGlb(api, { jobId: 'is1', committed, metadata }, build)).resolves.toBe(result);

    expect(api.fetchJobFile).toHaveBeenCalledWith('is1', 'model.glb');
    expect(build).toHaveBeenCalledOnce();
    const input = build.mock.calls[0][0];
    expect(new Uint8Array(input.original)).toEqual(BYTES);
    expect(input.values).toEqual(committed);
    expect(input.vertexMap).toEqual([0, 1, 1, 2]);
    expect(input.pivot).toEqual({ pronasale: [0, 0, 0.1] });
  });

  it('metadata yoksa vertexMap ve pivot null (görüntüleyicinin yedek yolu)', async () => {
    const build = vi.fn(async (_input: EditedGlbInput) => new Blob());
    await fetchEditedGlb(client(), { jobId: 'is1', committed, metadata: null }, build);
    expect(build.mock.calls[0][0]).toMatchObject({ vertexMap: null, pivot: null });
  });

  it('model.glb indirilemezse reject eder, GLB üretilmeye çalışılmaz', async () => {
    const build = vi.fn(async (_input: EditedGlbInput) => new Blob());
    const failing = client(async () => {
      throw new Error('ağ hatası');
    });
    await expect(fetchEditedGlb(failing, { jobId: 'is1', committed, metadata }, build)).rejects.toThrow('ağ hatası');
    expect(build).not.toHaveBeenCalled();
  });

  it('varsayılan üretici buildEditedGlb: GLB olmayan dosyada reject eder (senkron atmaz)', async () => {
    const promise = fetchEditedGlb(client(), { jobId: 'is1', committed, metadata });
    await expect(promise).rejects.toBeInstanceOf(Error);
  });
});
