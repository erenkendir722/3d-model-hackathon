import { useCallback, useState } from 'react';
import type { ViewId } from './cameraPresets';
import type { ViewRequest } from './cameraMotion';

/**
 * Görünüm durumu (F10, F7). Sahip: Anıl. Ekran bunu tutar ve isteği HeadViewer'a verir; karşılaştırmadaki
 * iki görüntüleyiciye aynı istek verilince ikisi de aynı görünüme geçer.
 *
 *   const [view, goToView] = useViewRequest();
 *   <HeadViewer view={view} />
 *   goToView('right90');                        // görünüm düğmesi (F10)
 *   goToView(referenceView('dorsal_hump'));     // araç seçildi (F7)
 */
export function useViewRequest(initial: ViewId = 'front'): [ViewRequest, (id: ViewId) => void] {
  const [request, setRequest] = useState<ViewRequest>({ id: initial, seq: 0 });
  const goToView = useCallback(
    (id: ViewId) => setRequest((previous) => ({ id, seq: previous.seq + 1 })),
    [],
  );
  return [request, goToView];
}
