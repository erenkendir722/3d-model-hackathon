import { describe, expect, it } from 'vitest';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { MantineProvider } from '@mantine/core';
import { tr } from '../../i18n/tr';
import { HeatmapLegend, type HeatmapLegendProps } from './HeatmapLegend';

const render = (props: HeatmapLegendProps = {}) =>
  renderToStaticMarkup(createElement(MantineProvider, null, createElement(HeatmapLegend, props)));

describe('fark haritası lejantı', () => {
  it('çubuğun uçlarında İçe ve Dışa, tr.ts metinleriyle', () => {
    const html = render();
    expect(html).toContain(tr.compare.heatmap);
    expect(html).toContain(tr.compare.heatmapInward);
    expect(html).toContain(tr.compare.heatmapOutward);
    expect(html.indexOf(tr.compare.heatmapInward)).toBeLessThan(html.indexOf(tr.compare.heatmapOutward));
  });

  it('en büyük sapma verilince virgüllü mm ile gösterilir', () => {
    const html = render({ maxMm: 2.34 });
    expect(html).toContain('En büyük: 2,3 mm');
    expect(render({ maxMm: 7.06 })).toContain('En büyük: 7,1 mm'); // ±5 mm'yi aşsa da gerçek değer
  });

  it.each([undefined, null, Number.NaN, -1, Number.POSITIVE_INFINITY])('maxMm = %s ise gösterilmez', (maxMm) => {
    expect(render({ maxMm })).not.toContain('data-heatmap-max');
  });
});
