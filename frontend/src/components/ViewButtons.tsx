// 6 standart görünüm düğmesi (F10): düzenleme ve karşılaştırma ekranında ortak. Sahip: Arda.
// İstek her tıklamada yenilenir: kullanıcı döndürdükten sonra aynı düğme yeniden o görünüme götürür.
// Yatay dizilişte uzun adlar telefonda sığmaz (~370 px): 576 px altında kısa adlar ("Sağ 45°") görünür, erişilebilir ad aynı kalır.
import { Box, Button } from '@mantine/core';
import { tr } from '../i18n/tr';
import { VIEW_IDS, type ViewId } from '../three/cameraPresets';

interface ViewButtonsProps {
  /** Son istenen görünüm (useViewRequest → view.id); düğmesi dolu görünür. */
  active: ViewId;
  onSelect: (id: ViewId) => void;
  orientation?: 'horizontal' | 'vertical';
}

export function ViewButtons({ active, onSelect, orientation = 'horizontal' }: ViewButtonsProps) {
  return (
    <Button.Group orientation={orientation} aria-label={tr.editor.views}>
      {VIEW_IDS.map((id) => (
        <Button
          key={id}
          size="compact-xs"
          variant={active === id ? 'filled' : 'default'}
          aria-label={tr.viewer.views[id]}
          onClick={() => onSelect(id)}
        >
          {orientation === 'horizontal' ? (
            <>
              <Box component="span" visibleFrom="xs">
                {tr.viewer.views[id]}
              </Box>
              <Box component="span" hiddenFrom="xs">
                {tr.viewer.viewsShort[id]}
              </Box>
            </>
          ) : (
            tr.viewer.views[id]
          )}
        </Button>
      ))}
    </Button.Group>
  );
}
