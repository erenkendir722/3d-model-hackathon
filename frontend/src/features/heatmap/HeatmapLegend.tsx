// Fark haritası lejantı (F16): −5 … +5 mm, içe mavi, dışa kırmızı. Sahip: Anıl.
// Çubuktaki renkler haritayla aynı ölçekten gelir (colorScale.ts); metin tr.ts'den, sayılar tr-TR biçiminde.

import { Paper, Text } from '@mantine/core';
import { tr } from '../../i18n/tr';
import { HEATMAP_LIMIT_MM, legendGradient } from './colorScale';

const GRADIENT = legendGradient();
const TICKS = [-HEATMAP_LIMIT_MM, -HEATMAP_LIMIT_MM / 2, 0, HEATMAP_LIMIT_MM / 2, HEATMAP_LIMIT_MM];
const tickFormat = new Intl.NumberFormat('tr-TR', { maximumFractionDigits: 1, signDisplay: 'exceptZero' });

/** Görüntüleyicinin üstüne yerleştirilir (ör. sol alt köşe); fark haritası açıkken gösterilir. */
export function HeatmapLegend() {
  return (
    <Paper withBorder shadow="xs" px="sm" py={6} w={240}>
      <Text size="xs" fw={600}>
        {tr.compare.heatmap}
      </Text>
      <div aria-hidden style={{ height: 10, marginTop: 6, borderRadius: 2, background: GRADIENT }} />
      <div style={{ position: 'relative', height: 18, marginTop: 2 }}>
        {TICKS.map((value) => {
          const percent = ((value + HEATMAP_LIMIT_MM) / (2 * HEATMAP_LIMIT_MM)) * 100;
          return (
            <Text
              key={value}
              size="xs"
              c="dimmed"
              style={{ position: 'absolute', left: `${percent}%`, transform: `translateX(-${percent}%)` }}
            >
              {tickFormat.format(value)}
            </Text>
          );
        })}
      </div>
    </Paper>
  );
}
