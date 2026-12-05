// Fark haritası lejantı (F16): −5 … +5 mm, içe mavi, dışa kırmızı. Sahip: Anıl.
// Çubuktaki renkler haritayla aynı ölçekten gelir (colorScale.ts); metin tr.ts'den, sayılar tr-TR biçiminde.
// Çubuğun altında uçların anlamı (İçe / Dışa, uçların renginde) ve verilirse en büyük sapma.

import { Group, Paper, Text } from '@mantine/core';
import { tr } from '../../i18n/tr';
import { HEATMAP_LIMIT_MM, HEATMAP_STOPS, legendGradient } from './colorScale';

const GRADIENT = legendGradient();
const TICKS = [-HEATMAP_LIMIT_MM, -HEATMAP_LIMIT_MM / 2, 0, HEATMAP_LIMIT_MM / 2, HEATMAP_LIMIT_MM];
const tickFormat = new Intl.NumberFormat('tr-TR', { maximumFractionDigits: 1, signDisplay: 'exceptZero' });
const INWARD_COLOR = HEATMAP_STOPS[0];
const OUTWARD_COLOR = HEATMAP_STOPS[HEATMAP_STOPS.length - 1];

export interface HeatmapLegendProps {
  /**
   * En büyük sapma (mm, mutlak): HeadViewer `onHeatmapMax`'ın bildirdiği değer. Verilmezse ya da null ise
   * gösterilmez. ±5 mm'yi aşarsa haritada renk doygundur; değer yine gerçek büyüklüğü söyler.
   */
  maxMm?: number | null;
}

/** Görüntüleyicinin üstüne yerleştirilir (ör. sol alt köşe); fark haritası açıkken gösterilir. */
export function HeatmapLegend({ maxMm = null }: HeatmapLegendProps) {
  const max = maxMm !== null && Number.isFinite(maxMm) && maxMm >= 0 ? maxMm : null;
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
      <Group justify="space-between" gap={4} wrap="nowrap">
        <Text size="xs" fw={600} c={INWARD_COLOR}>
          {tr.compare.heatmapInward}
        </Text>
        {max !== null && (
          <Text size="xs" data-heatmap-max={max.toFixed(2)}>
            {tr.compare.heatmapMax(max)}
          </Text>
        )}
        <Text size="xs" fw={600} c={OUTWARD_COLOR}>
          {tr.compare.heatmapOutward}
        </Text>
      </Group>
    </Paper>
  );
}
