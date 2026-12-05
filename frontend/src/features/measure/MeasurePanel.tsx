// Ölçüm paneli (F15): "öncesi → sonrası (Δ)" tablosu. Sahip: Anıl.
// Karşılaştırma ekranı yerleştirir; satırları "sonrası" görüntüleyicinin onMeasure'ı verir. Değişen ölçümün
// farkı kalın, değişmeyenin soluk yazılır. Ekrandaki çizgilerin (MeasureOverlay) erişilebilir karşılığı bu tablodur.

import { Paper, Table, Text } from '@mantine/core';
import { tr } from '../../i18n/tr';
import { formatMeasurement, type MeasurementRow, type MeasurementUnit } from './measurements';

/** Farkın ekranda görünür sayılacağı en küçük değer: gösterilen son basamağın yarısı. */
const VISIBLE_CHANGE: Record<MeasurementUnit, number> = { mm: 0.05, deg: 0.05, ratio: 0.005 };

function Value({ value, unit, signed = false }: { value: number | null; unit: MeasurementUnit; signed?: boolean }) {
  if (value === null) {
    return (
      <Text span c="dimmed" title={tr.measure.unavailable} aria-label={tr.measure.unavailable}>
        —
      </Text>
    );
  }
  return <>{formatMeasurement(value, unit, signed)}</>;
}

export interface MeasurePanelProps {
  /** HeadViewer onMeasure'dan gelen satırlar. null: bu modelde burun noktaları bulunamadı. */
  rows: readonly MeasurementRow[] | null;
}

export function MeasurePanel({ rows }: MeasurePanelProps) {
  if (!rows) {
    return (
      <Paper withBorder p="sm">
        <Text size="sm" c="dimmed">
          {tr.measure.unavailable}
        </Text>
      </Paper>
    );
  }
  return (
    <Paper withBorder p="xs">
      <Table
        captionSide="top"
        verticalSpacing={4}
        horizontalSpacing="xs"
        fz="sm"
        style={{ fontVariantNumeric: 'tabular-nums' }}
      >
        <Table.Caption>{tr.compare.measurements}</Table.Caption>
        <Table.Thead>
          <Table.Tr>
            <Table.Th>{tr.measure.columns.name}</Table.Th>
            <Table.Th ta="right">{tr.measure.columns.before}</Table.Th>
            <Table.Th ta="right">{tr.measure.columns.after}</Table.Th>
            <Table.Th ta="right">{tr.measure.columns.delta}</Table.Th>
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {rows.map((row) => {
            const changed = row.delta !== null && Math.abs(row.delta) >= VISIBLE_CHANGE[row.unit];
            return (
              <Table.Tr key={row.id}>
                <Table.Td>{tr.measure.names[row.id]}</Table.Td>
                <Table.Td ta="right">
                  <Value value={row.before} unit={row.unit} />
                </Table.Td>
                <Table.Td ta="right">
                  <Value value={row.after} unit={row.unit} />
                </Table.Td>
                <Table.Td ta="right" fw={changed ? 700 : undefined} c={changed ? undefined : 'dimmed'}>
                  <Value value={row.delta} unit={row.unit} signed />
                </Table.Td>
              </Table.Tr>
            );
          })}
        </Table.Tbody>
      </Table>
    </Paper>
  );
}
