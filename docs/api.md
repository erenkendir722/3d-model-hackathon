# API sözleşmesi (v0.1)

- **Sahip:** Eren. Kickoff'ta dondurulur.
- **Değişiklik kuralı:** önce gruba duyurulur. `backend/app/api/schemas.py`, `frontend/src/api/types.ts` ve bu dosya **aynı PR'da** güncellenir.
- **Taban adres:** geliştirmede `http://localhost:8000`. Frontend, Vite proxy ile `/api` isteklerini buraya yönlendirir.
- **Colab yedeği:** `.env` içinde `VITE_API_BASE=<tünel URL'si>`.

## Uçlar

| Metot | Yol | Açıklama |
|---|---|---|
| GET | `/api/health` | Sunucu ve cihaz durumu |
| POST | `/api/validate` | Tek fotoğrafın uygunluk kontrolü (yükleme anında, alan başına) |
| POST | `/api/reconstruct` | 3D üretimi başlatır, iş kimliği döner |
| GET | `/api/jobs/{id}` | İş durumu (arayüz ~4 Hz yoklar) |
| GET | `/api/jobs/{id}/model.glb` | Dokulu, düzenlenmemiş model |
| GET | `/api/jobs/{id}/metadata.json` | vertex_map, kameralar, süreler |
| GET | `/api/jobs/{id}/export.zip` | GLB + OBJ/MTL/PNG |
| DELETE | `/api/jobs/{id}` | İşe ait tüm kişisel veriyi (girdiler + çıktılar) siler |

### `GET /api/health`

```json
{"status": "ok", "device": "cuda", "version": "0.1.0"}
```

### `POST /api/validate`

İstek `multipart/form-data` olarak gönderilir:
- `file`: JPG, PNG ya da HEIC.
- `slot`: isteğe bağlı; `front | right45 | left45 | right90 | left90`. Boş bırakılırsa açı otomatik tahmin edilir (toplu bırakma).

```json
{
  "detected_view": "right45",
  "yaw": 41.2,
  "pitch": -3.5,
  "issues": [{"code": "BLURRY", "severity": "warning", "message": "Fotoğraf bulanık görünüyor. ..."}]
}
```

### `POST /api/reconstruct`

İstek `multipart/form-data` olarak gönderilir:

| Alan | Zorunlu | Not |
|---|---|---|
| `front`, `right45`, `left45` | ✔ | JPG / PNG / HEIC |
| `right90`, `left90` | – | profil silüeti ve doku için |
| `video` | – | MP4 / MOV. Kareleri oturtmaya ve dokuya girer (+5 bonus) |

Başarılı yanıt:

```json
{"job_id": "3f2a9c1e"}
```

Zorunlu bir alan eksik ya da dosya okunamıyorsa HTTP 400 döner:

```json
{"issues": [{"code": "MISSING_PHOTO", "severity": "error", "message": "..."}]}
```

### `GET /api/jobs/{id}`

```json
{
  "job_id": "3f2a9c1e",
  "status": "running",
  "stage": "texture",
  "progress": 0.72,
  "elapsed_s": 14.8,
  "timings": {"io": 1.1, "landmarks": 2.3, "fitting": 5.4, "nose_refine": 3.1},
  "warnings": [],
  "error": null
}
```

- `status`: `queued | running | done | error`
- `stage`: `queued | io | landmarks | fitting | nose_refine | texture | export | done`
- `error` yalnız `status = "error"` iken doludur ve bir `Issue` taşır. Akış yedek yollarla devam ettiyse bu durum `warnings` içinde görünür.

## `metadata.json`

```json
{
  "schema_version": "1.0",
  "units": "m",
  "frame": {"up": "+Y", "forward": "+Z", "left": "+X"},
  "topology": "FLAME2023",
  "flame_vertex_count": 5023,
  "vertex_map": [0, 1, 2, 2, 3],
  "cameras": [
    {"view": "front", "K": [[1450, 0, 600], [0, 1450, 800], [0, 0, 1]],
     "R": [[1, 0, 0], [0, -1, 0], [0, 0, -1]], "t": [0, 0, 0.45], "width": 1200, "height": 1600}
  ],
  "pivot": {"nasion": [0, 0.03, 0.09], "pronasale": [0, 0, 0.11], "subnasale": [0, -0.015, 0.095]},
  "inputs_used": {"front": true, "right45": true, "left45": true, "right90": false, "left90": false, "video_frames": 9},
  "timings": {"io": 1.1, "landmarks": 2.3, "fitting": 5.4, "nose_refine": 3.1, "texture": 5.2, "export": 1.4, "total": 18.5},
  "warnings": []
}
```

- **`vertex_map[i]`:** GLB'deki i. vertex'in karşılık geldiği FLAME vertex'i. UV dikişleri vertex'leri çoğaltır. Deformasyon FLAME vertex'lerinde hesaplanır ve bu eşlemeyle dağıtılır; aksi hâlde dikişlerde yırtılma olur.
- **`cameras`:** OpenCV konvansiyonunu kullanır. Kamera ekseninde x sağ, y aşağı, z ileridir; dönüşüm `X_kamera = R · X_dünya + t` şeklindedir. three.js kamerasına çevirirken Y ve Z eksenleri ters çevrilir (bindirme görünümü).
- **`pivot`:** metre cinsinden kanonik çerçevedeki landmark konumları. Dönme araçları ve görüntüleyici hedefi bunları kullanır.

## Uyarı ve hata kodları

Kodlar `backend/app/core/errors.py` içindedir. Arayüz önce `frontend/src/i18n/tr.ts → issues[code]` metnini gösterir; backend `message` alanı yedektir.

| Kod | Önem | Ne zaman |
|---|---|---|
| `MISSING_PHOTO` | error | Zorunlu üç fotoğraftan biri yok |
| `UNSUPPORTED_FILE` | error | Dosya türü okunamıyor |
| `FACE_NOT_FOUND` | error | Yüz bulunamadı |
| `MULTIPLE_FACES` | error | Birden fazla yüz var |
| `WRONG_POSE` | error | Açı alana uymuyor: ön \|yaw\| ≤ 15°; çapraz 25–65° ve doğru yönde; profil ≥ 70° |
| `SWAPPED_SIDES` | error | Sağ ve sol çapraz yer değiştirmiş. Arayüz "yerlerini değiştir" önerir |
| `BLURRY` | warning | Yüz kırpıntısında Laplacian varyansı düşük |
| `BAD_LIGHTING` | warning | Parlaklık düşük ya da yüzün sol ve sağ yarısı dengesiz |
| `FACE_TOO_SMALL` | warning | Yüz yüksekliği görüntünün %30'undan az |
| `NOT_NEUTRAL` | warning | Gülümseme, açık ağız ya da kapalı göz (blendshape) |
| `GLASSES` | warning | Gözlük var (YOLO-cls) |
| `FOREHEAD_COVERED` | warning | Alın saç ya da şapkayla kapalı (YOLO-cls ya da saç maskesi) |
