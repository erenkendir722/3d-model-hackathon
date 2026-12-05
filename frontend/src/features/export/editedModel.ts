// Düzenlenmiş model (GLB) indirmesi (F12). Sahip: Arda. GLB'yi three/editedGlb.ts → buildEditedGlb (Anıl) üretir.
// Girdiler görüntüleyiciye verilenlerin aynısı (EditorScreen): sunucudaki model.glb, onaylı araç değerleri,
// oturumdaki metadata'nın vertex_map'i ve pivot'u. Böylece dosya ekrandaki modelin birebir aynısı olur.
import type { Api, JobMetadata } from '../../api/client';
import type { ToolValues } from '../../state/store';
import { buildEditedGlb, type EditedGlbInput } from '../../three/editedGlb';
import { vertexMapOf } from '../editor/useJobMetadata';

export interface EditedModelRequest {
  jobId: string;
  /** Onaylı araç değerleri (store.committed); sürüklenmekte olan değer dosyaya girmez. */
  committed: ToolValues;
  /** Oturumdaki metadata (görüntüleyicinin kullandığı); yüklenemediyse null, motor o zaman yedek yolla çalışır. */
  metadata: JobMetadata | null;
}

/** Sunucudan model.glb'yi alır, düzenlenmiş GLB'yi üretir. İndirme ya da üretim başarısızsa reject eder. */
export async function fetchEditedGlb(
  client: Pick<Api, 'fetchJobFile'>,
  { jobId, committed, metadata }: EditedModelRequest,
  build: (input: EditedGlbInput) => Promise<Blob> = buildEditedGlb,
): Promise<Blob> {
  const original = await (await client.fetchJobFile(jobId, 'model.glb')).arrayBuffer();
  return build({ original, values: committed, vertexMap: vertexMapOf(metadata), pivot: metadata?.pivot ?? null });
}
