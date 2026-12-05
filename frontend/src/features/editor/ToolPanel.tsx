// Araç paneli (F6, F11): 12 kaydırıcı (Temel/Ek), mm/derece değeri, geri al / ileri al / sıfırla. Sahip: Arda.
// Kaydırıcı sürüklenirken değer canlı güncellenir (deformasyon bunu okur); bırakınca geçmişe yazılır.
// Aralık ve etkinlik store'dan: deformasyon motoru bu burun için daraltır ya da aracı pasif yapar (setConstraints).
import { Alert, Box, Button, Group, ScrollArea, Slider, Stack, Text, Title, Tooltip } from '@mantine/core';
import { TOOL_IDS, TOOLS, formatToolValue, type ToolDef, type ToolId, type ToolLevel } from '../../config/tools';
import { tr } from '../../i18n/tr';
import { canRedo, canUndo, isPristine, useEditorStore } from '../../state/store';
import { stepPrecision } from './sliderMath';

const GROUPS: readonly { level: ToolLevel; title: string }[] = [
  { level: 'basic', title: tr.editor.basicTools },
  { level: 'extra', title: tr.editor.extraTools },
];

/** Aralık ucu; motor bu burun için daralttıysa turuncu ve açıklamalı. */
function RangeEnd({ tool, value, limited }: { tool: ToolDef; value: number; limited: boolean }) {
  const text = (
    <Text size="xs" c={limited ? 'orange.7' : 'dimmed'} fw={limited ? 600 : undefined}>
      {formatToolValue(tool, value)}
    </Text>
  );
  return limited ? <Tooltip label={tr.editor.rangeLimited}>{text}</Tooltip> : text;
}

function ToolSlider({ tool, active, onSelect }: { tool: ToolDef; active: boolean; onSelect: (id: ToolId) => void }) {
  const value = useEditorStore((s) => s.values[tool.id]);
  const range = useEditorStore((s) => s.ranges[tool.id]);
  const available = useEditorStore((s) => s.available[tool.id]);
  const setValue = useEditorStore((s) => s.setValue);
  const commit = useEditorStore((s) => s.commit);
  // Pasif araç seçilmez: kamera da referans görünüme geçmez.
  const select = () => {
    if (available) onSelect(tool.id);
  };

  return (
    <Box
      p="xs"
      onPointerDown={select}
      onFocus={select}
      style={{
        borderRadius: 'var(--mantine-radius-md)',
        background: active ? 'var(--mantine-color-blue-light)' : undefined,
      }}
    >
      <Group justify="space-between" wrap="nowrap" gap="xs">
        <Text size="sm" fw={500} c={available ? undefined : 'dimmed'}>
          {tool.label}
        </Text>
        <Text size="sm" ff="monospace" fw={600} c={value !== 0 ? 'blue.7' : 'dimmed'} style={{ flexShrink: 0 }}>
          {formatToolValue(tool, value)}
        </Text>
      </Group>
      <Slider
        mt={8}
        min={range.min}
        max={range.max}
        step={tool.step}
        precision={stepPrecision(tool.step)}
        disabled={!available}
        value={value}
        onChange={(next) => setValue(tool.id, next)}
        onChangeEnd={() => commit()}
        // Dolgu 0'dan değere çizilir (−4…+2 aralığında 0 ortada değil); değer zaten sağ üstte yazıyor.
        startPointValue={0}
        label={null}
        marks={range.min < 0 && range.max > 0 ? [{ value: 0 }] : []}
        thumbLabel={tool.label}
        thumbValueText={(next) => formatToolValue(tool, next)}
      />
      <Group justify="space-between" mt={4}>
        <RangeEnd tool={tool} value={range.min} limited={range.min !== tool.min} />
        <RangeEnd tool={tool} value={range.max} limited={range.max !== tool.max} />
      </Group>
      {!available ? (
        <Text size="xs" c="dimmed" mt={4}>
          {tr.editor.toolUnavailable}
        </Text>
      ) : (
        active && (
          <Text size="xs" c="dimmed" mt={4}>
            {tool.description}
          </Text>
        )
      )}
    </Box>
  );
}

export function ToolPanel({ activeTool, onSelect }: { activeTool: ToolId | null; onSelect: (id: ToolId) => void }) {
  const undo = useEditorStore((s) => s.undo);
  const redo = useEditorStore((s) => s.redo);
  const reset = useEditorStore((s) => s.reset);
  const undoable = useEditorStore(canUndo);
  const redoable = useEditorStore(canRedo);
  const pristine = useEditorStore(isPristine);
  const noTools = useEditorStore((s) => TOOL_IDS.every((id) => !s.available[id]));

  return (
    <Stack h="100%" gap="sm">
      <Title order={4}>{tr.editor.panelTitle}</Title>
      <Group gap="xs" grow>
        <Tooltip label={tr.editor.undoHint}>
          <Button variant="default" size="xs" onClick={undo} disabled={!undoable}>
            {tr.editor.undo}
          </Button>
        </Tooltip>
        <Tooltip label={tr.editor.redoHint}>
          <Button variant="default" size="xs" onClick={redo} disabled={!redoable}>
            {tr.editor.redo}
          </Button>
        </Tooltip>
        <Tooltip label={tr.editor.resetHint}>
          <Button variant="light" color="red" size="xs" onClick={reset} disabled={pristine}>
            {tr.editor.reset}
          </Button>
        </Tooltip>
      </Group>
      {noTools && (
        <Alert color="yellow" p="xs">
          <Text size="xs">{tr.editor.noToolsAvailable}</Text>
        </Alert>
      )}
      <ScrollArea style={{ flex: 1 }} offsetScrollbars type="auto">
        <Stack gap="md">
          {GROUPS.map(({ level, title }) => (
            <Stack key={level} gap={2}>
              <Text size="xs" fw={700} tt="uppercase" c="dimmed">
                {title}
              </Text>
              {TOOL_IDS.filter((id) => TOOLS[id].level === level).map((id) => (
                <ToolSlider key={id} tool={TOOLS[id]} active={activeTool === id} onSelect={onSelect} />
              ))}
            </Stack>
          ))}
        </Stack>
      </ScrollArea>
    </Stack>
  );
}
