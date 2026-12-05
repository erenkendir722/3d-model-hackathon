# Değişiklik JSON'u (`<kişi>_changes.json`)

- **Sahipler:** Arda (üretim, dışa aktarma paneli) ve Anıl (ölçümler).
- **Ne zaman:** her test kişisi için orijinal GLB ile birlikte teslim edilir (Yarışma Raporu §10.1).
- **Biçim:** dosya UTF-8 kodlu, girintili JSON'dur.

## Alanlar

| Alan | Tip | Açıklama |
|---|---|---|
| `schema_version` | string | `"1.0"` |
| `subject` | string | Kişi kodu, örnek `"kisi1"` |
| `created_at` | string | ISO 8601, saat dilimiyle (`+03:00`) |
| `base_model` | string | Düzenlenmemiş modelin dosya adı |
| `units` | object | `{"length": "mm", "angle": "deg", "ratio": "%"}` |
| `generation_time_s` | number | Yüklemeden düzenlenebilir modele süre (sn) |
| `changes[]` | array | Sıfır olmayan araçlar, `TOOL_IDS` sırasıyla |
| `changes[].tool` | string | Araç kimliği (`docs/conventions.md`) |
| `changes[].label` | string | Türkçe araç adı |
| `changes[].value` | number | Son değer, aracın biriminde |
| `changes[].unit` | string | `mm \| deg \| percent` |
| `changes[].range` | [number, number] | Aracın aralığı |
| `changes[].reference_view` | string | Birincil referans görünüm kimliği |
| `measurements` | object | Ölçüm anahtarı → `{"before", "after", "unit"}` |
| `history[]` | array | Onaylanan her değişiklik, zaman sırasıyla: `{"t", "tool", "from", "to"}`; `from` ve `to` sayıdır. Sıfırlama tek kayıttır: `"tool": "reset"`, `from` ve `to` o an sıfır olmayan araçların değerlerini taşıyan nesnelerdir, ör. `{"tool": "reset", "from": {"dorsal_hump": -2}, "to": {"dorsal_hump": 0}}` |

## Örnek

```json
{
  "schema_version": "1.0",
  "subject": "kisi1",
  "created_at": "2026-12-06T12:41:05+03:00",
  "base_model": "kisi1_original.glb",
  "units": {"length": "mm", "angle": "deg", "ratio": "%"},
  "generation_time_s": 23.4,
  "changes": [
    {"tool": "dorsal_hump", "label": "Burun sırtı kemeri", "value": -2.0, "unit": "mm", "range": [-4, 2], "reference_view": "right90"},
    {"tool": "tip_rotation", "label": "Burun ucu kalkıklığı", "value": 5.0, "unit": "deg", "range": [-15, 15], "reference_view": "right90"}
  ],
  "measurements": {
    "nasofrontal_angle_deg": {"before": 128.4, "after": 131.0, "unit": "deg"},
    "nasolabial_angle_deg": {"before": 96.2, "after": 101.5, "unit": "deg"},
    "tip_projection_mm": {"before": 28.1, "after": 28.3, "unit": "mm"},
    "nose_length_mm": {"before": 47.9, "after": 47.6, "unit": "mm"}
  },
  "history": [
    {"t": "2026-12-06T12:39:51+03:00", "tool": "dorsal_hump", "from": 0, "to": -2.0},
    {"t": "2026-12-06T12:40:22+03:00", "tool": "tip_rotation", "from": 0, "to": 5.0}
  ]
}
```

**Ölçüm anahtarları** (12 ölçüm, `frontend/src/features/measure/measurements.ts → MEASUREMENT_IDS`). Anahtar = ölçüm kimliği + birim eki; `goode_ratio` eksizdir:
- `nasofrontal_angle_deg`, `nasolabial_angle_deg`
- `tip_projection_mm`, `goode_ratio`
- `nose_length_mm`, `hump_height_mm`, `midline_deviation_mm`
- `alar_width_mm`, `dorsum_width_mm`, `tip_width_mm`
- `alar_base_width_mm`, `columella_length_mm`

Kurallar:
- `goode_ratio` 0–1 arası kesirdir (ör. 0.47), `"unit": "ratio"`. Yüzde değildir; `units.ratio` yalnız `%` birimli araç değerleri (`deviation`) içindir.
- Ölçülemeyen satır (nokta bulunamadı ya da model FLAME değil) `measurements` içine yazılmaz; `null` değer yoktur.
