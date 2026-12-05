// Ölçüm çizgileri ve etiketleri (F15): görüntüleyicinin üstünde SVG + etiket katmanı. Sahip: Anıl.
// Noktalar her karede 3B'den ekrana izdüşürülür (MeasureProjector, Canvas içinde); katman DOM'dadır (MeasureLayer,
// Canvas'ın yanında). Çizgi kalınlığı ve yazı boyutu yakınlaştırmadan bağımsızdır, çizgiler burnun arkasında
// kaybolmaz, etiketler üst üste binmez. Her ölçüm kendi görünümünde çizilir: profil (±90°), ön ya da alt.
// Ara açılarda (±45°) çizgi yoktur. Etiket yalnız sayı ve birimdir; ölçüm adları panelde (MeasurePanel).

import { useFrame } from '@react-three/fiber';
import type { CSSProperties, Ref, RefObject } from 'react';
import { Vector3 } from 'three';
import type { Vec3 } from '../../three/cameraPresets';
import {
  MEASUREMENT_IDS,
  MEASUREMENTS,
  formatMeasurement,
  type LabelSide,
  type MeasurementId,
  type MeasurementSet,
} from './measurements';
import { classifyView, placeLabels, type LabelBox } from './overlayLayout';

const LABEL_OFFSET_PX = 12;
const LABEL_GAP_PX = 4;
const LINE_COLOR = '#1f2937';
const HALO_COLOR = '#ffffff';

interface Item {
  id: MeasurementId;
  segments: readonly (readonly [Vec3, Vec3])[];
  anchor: Vec3;
  side: LabelSide;
  text: string;
}

function itemsOf(set: MeasurementSet): Item[] {
  return MEASUREMENT_IDS.flatMap((id) => {
    const measurement = set[id];
    const figure = measurement?.figure;
    if (!measurement || !figure) return [];
    return [{ id, ...figure, text: formatMeasurement(measurement.value, MEASUREMENTS[id].unit) }];
  });
}

const LAYER_STYLE: CSSProperties = { position: 'absolute', inset: 0, pointerEvents: 'none', overflow: 'hidden' };
const SVG_STYLE: CSSProperties = { position: 'absolute', inset: 0, width: '100%', height: '100%' };
const LABEL_STYLE: CSSProperties = {
  position: 'absolute',
  left: 0,
  top: 0,
  display: 'none',
  padding: '0 5px',
  borderRadius: 4,
  background: 'rgba(255, 255, 255, 0.92)',
  boxShadow: '0 1px 2px rgba(0, 0, 0, 0.3)',
  color: LINE_COLOR,
  fontSize: 11,
  fontWeight: 600,
  lineHeight: '16px',
  whiteSpace: 'nowrap',
  fontVariantNumeric: 'tabular-nums',
};

interface LayerProps {
  set: MeasurementSet;
  ref?: Ref<HTMLDivElement>;
}

/**
 * Çizgi ve etiket öğeleri. Konumlarını MeasureProjector her karede yazar; React yalnız ölçüm değişince çizer.
 * Süsleme katmanıdır (aria-hidden); aynı değerler ekran okuyucuya MeasurePanel'deki tablodan ulaşır.
 */
export function MeasureLayer({ set, ref }: LayerProps) {
  const items = itemsOf(set);
  return (
    <div ref={ref} style={LAYER_STYLE} aria-hidden>
      <svg style={SVG_STYLE}>
        {items.flatMap(({ id, segments }) =>
          segments.map((_, k) => (
            <g key={`${id}:${k}`} data-id={id} data-k={k} display="none" strokeLinecap="round">
              <line stroke={HALO_COLOR} strokeOpacity={0.85} strokeWidth={4} />
              <line stroke={LINE_COLOR} strokeWidth={2} />
            </g>
          )),
        )}
      </svg>
      {items.map(({ id, text }) => (
        <div key={id} data-id={id} style={LABEL_STYLE}>
          {text}
        </div>
      ))}
    </div>
  );
}

interface ProjectorProps {
  set: MeasurementSet;
  layer: RefObject<HTMLDivElement | null>;
}

const scratch = new Vector3();
const ORIGIN = new Vector3();

/** Canvas içinde: her karede noktaları ekrana izdüşürür ve MeasureLayer'daki öğeleri yerleştirir. */
export function MeasureProjector({ set, layer }: ProjectorProps) {
  useFrame((state) => {
    const root = layer.current;
    if (!root) return;
    const { camera, size } = state;
    const target = (state.controls as { target?: Vector3 } | null)?.target ?? ORIGIN;
    const view = classifyView(
      camera.position.x - target.x,
      camera.position.y - target.y,
      camera.position.z - target.z,
    );
    const project = ([x, y, z]: Vec3): [number, number] | null => {
      scratch.set(x, y, z).project(camera);
      if (scratch.z < -1 || scratch.z > 1) return null; // kameranın arkasında
      return [((scratch.x + 1) / 2) * size.width, ((1 - scratch.y) / 2) * size.height];
    };
    const visible = (id: string): boolean => view !== null && MEASUREMENTS[id as MeasurementId]?.view === view;

    for (const group of root.querySelectorAll<SVGGElement>('g[data-id]')) {
      const id = group.dataset.id ?? '';
      const segment = set[id as MeasurementId]?.figure?.segments[Number(group.dataset.k)];
      const from = segment && visible(id) ? project(segment[0]) : null;
      const to = segment && visible(id) ? project(segment[1]) : null;
      if (!from || !to) {
        group.setAttribute('display', 'none');
        continue;
      }
      group.setAttribute('display', 'inline');
      for (const line of group.children) {
        line.setAttribute('x1', from[0].toFixed(1));
        line.setAttribute('y1', from[1].toFixed(1));
        line.setAttribute('x2', to[0].toFixed(1));
        line.setAttribute('y2', to[1].toFixed(1));
      }
    }

    const labels: HTMLElement[] = [];
    const boxes: LabelBox[] = [];
    for (const label of root.querySelectorAll<HTMLElement>('div[data-id]')) {
      const id = label.dataset.id ?? '';
      const figure = set[id as MeasurementId]?.figure;
      const at = figure && visible(id) ? project(figure.anchor) : null;
      if (!figure || !at) {
        label.style.display = 'none';
        continue;
      }
      label.style.display = 'block';
      const width = label.offsetWidth;
      const dy = figure.side === 'above' ? -LABEL_OFFSET_PX : figure.side === 'below' ? LABEL_OFFSET_PX : 0;
      const dx = figure.side === 'right' ? LABEL_GAP_PX * 2 + width / 2 : 0;
      labels.push(label);
      boxes.push({ x: at[0] + dx, y: at[1] + dy, width, height: label.offsetHeight });
    }
    placeLabels(boxes).forEach((box, k) => {
      const left = Math.round(box.x - box.width / 2);
      const top = Math.round(box.y - box.height / 2);
      labels[k].style.transform = `translate(${left}px, ${top}px)`;
    });
  });
  return null;
}
