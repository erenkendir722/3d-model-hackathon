// metadata.json yükleme: dönme merkezi (pivot), video kare sayısı, süreler. Sahip: Arda.
// Akış durmaz: yüklenemezse varsayılanlarla (orijin, video rozeti yok) devam edilir.
import { useEffect } from 'react';
import { api, type Api, type JobMetadata } from '../../api/client';
import { isModelReady, useSessionStore } from '../../state/session';

const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

interface FetchOptions {
  retries?: number;
  delayMs?: number;
  /** true olunca yeni deneme yapılmaz (ekran kapandı ya da iş değişti). */
  isCancelled?: () => boolean;
}

/** metadata.vertex_map; yoksa ya da dizi değilse null (motor o zaman aynı konumdaki vertex'leri birleştirir). */
export function vertexMapOf(metadata: JobMetadata | null): number[] | null {
  return Array.isArray(metadata?.vertex_map) ? metadata.vertex_map : null;
}

/** Model FLAME ile mi oturtuldu (metadata.topology "FLAME…")? Değilse ölçümler gösterilmez; metadata yoksa false. */
export function isFlameModel(metadata: JobMetadata | null): boolean {
  return typeof metadata?.topology === 'string' && metadata.topology.trim().toUpperCase().startsWith('FLAME');
}

/** Birkaç kez dener; olmazsa null. */
export async function fetchJobMetadata(
  client: Pick<Api, 'getMetadata'>,
  jobId: string,
  { retries = 3, delayMs = 500, isCancelled = () => false }: FetchOptions = {},
): Promise<JobMetadata | null> {
  for (let attempt = 0; attempt < retries && !isCancelled(); attempt++) {
    try {
      return await client.getMetadata(jobId);
    } catch {
      if (attempt < retries - 1) await sleep(delayMs);
    }
  }
  return null;
}

/** Model hazır olunca metadata.json'u bir kez yükler ve oturuma yazar. */
export function useJobMetadata(): void {
  const jobId = useSessionStore((s) => s.jobId);
  const ready = useSessionStore(isModelReady);
  const loaded = useSessionStore((s) => s.metadata !== null);

  useEffect(() => {
    if (!jobId || !ready || loaded) return;
    let cancelled = false;
    void fetchJobMetadata(api, jobId, { isCancelled: () => cancelled }).then((metadata) => {
      if (metadata && !cancelled) useSessionStore.getState().setMetadata(jobId, metadata);
    });
    return () => {
      cancelled = true;
    };
  }, [jobId, ready, loaded]);
}
