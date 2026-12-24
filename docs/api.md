# API sözleşmesi (v0.1)

- **Sahip:** Eren. Kickoff'ta dondurulur.
- **Değişiklik kuralı:** `backend/app/api/schemas.py`, `frontend/src/api/types.ts` ve bu dosya **aynı commit'te** güncellenir (CLAUDE.md §2).
- **Taban adres:** geliştirmede `http://localhost:8000`. Frontend, Vite proxy ile `/api` isteklerini buraya yönlendirir.
- **Uzak backend** (ör. başka makinedeki Docker): `.env` içinde `VITE_API_BASE=<adres>`.

## Uçlar

| Metot | Yol | Açıklama |
|---|---|---|
| GET | `/api/health` | Sunucu, cihaz ve bileşen durumu |
| POST | `/api/validate` | Tek fotoğrafın uygunluk kontrolü (yükleme anında, alan başına) |
| POST | `/api/reconstruct` | 3D üretimi başlatır, iş kimliği döner |
| GET | `/api/jobs/{id}` | İş durumu (arayüz ~4 Hz yoklar) |
| GET | `/api/jobs/{id}/model.glb` | Dokulu, düzenlenmemiş model (düğümler: aşağıda `model.glb`) |
| GET | `/api/jobs/{id}/metadata.json` | vertex_map, kameralar, süreler |
| GET | `/api/jobs/{id}/export.zip` | GLB + OBJ/MTL/PNG (+ saç varsa `hair.obj`, `hair.mtl`, `hair_texture.jpg`) |
| GET | `/api/jobs/{id}/photos/{slot}.jpg` | Oturtmada kullanılan fotoğraf (bindirme görünümü) |
| DELETE | `/api/jobs/{id}` | İşe ait tüm kişisel veriyi (girdiler + çıktılar) siler |

### `GET /api/health`

```json
{
  "status": "ok",
  "device": "cuda",
  "version": "0.1.0",
  "components": {
    "pipeline": {"ok": true, "detail": "torch, cv2, mediapipe, open3d, scipy, trimesh, xatlas"},
    "flame": {"ok": true, "detail": "flame2023_Open.pkl"},
    "mediapipe": {"ok": true, "detail": "face_landmarker.task, selfie_multiclass_256x256.tflite"},
    "ultralytics": {"ok": true, "detail": "kurulu"},
    "yolo_pose": {"ok": false, "detail": "assets/weights/best_pose.pt yok (assets/weights/README.md)"},
    "yolo_seg": {"ok": true, "detail": "best_seg.pt"}
  }
}
```

- **`components`:** akışın yedeğe düşmemesi için gereken bileşenler (`backend/app/core/components.py`). Hepsi zorunludur. Biri `ok: false` ise akış yine çalışır ama yedek yola düşer: FLAME yoksa yer tutucu kafa, YOLO-pose yoksa gerçek ±90° profil düşer. Arayüz başlıkta "Eksik bileşen" uyarısı gösterir.
- **Denetim hafiftir:** dosyalara, ayarlara (`BURUN_ENABLE_FITTING`, `BURUN_ENABLE_CLASSIFIERS`) ve paketlerin kurulu olup olmadığına bakar; model yüklemez. Modelleri gerçekten yükleyen derin denetim `make doctor`'dır.
- **`detail`:** Türkçe ve tekniktir: kullanılan dosya; eksikse neden ve çözüm. Arayüz bileşen adını `tr.ts`'ten gösterir.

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

- **Uyar ama kilitleme:** `UNSUPPORTED_FILE` dışındaki her sorun `warning` döner. Hiçbiri "Oluştur"u kilitlemez.
- **`detected_view`:** `slot` verildiyse o alan. Boşsa yaw'dan tahmin edilen görünüm (toplu bırakma): \|yaw\| ≤ 20° ön, 20–50° çapraz, ≥ 50° profil (`landmarks.classify_view`). Açı bulunamazsa `null`.
- **`yaw`, `pitch`:** derece; yaw + = kamera kişinin sağında. Yüz bulunamadıysa `null`.
- Kontrol modülü ya da modeli yoksa (`make models`) `issues` boş döner; yükleme sürer.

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

HTTP 400 yalnız iki durumda döner: zorunlu bir alan eksikse (`MISSING_PHOTO`) ya da zorunlu bir fotoğraf okunamıyorsa (`UNSUPPORTED_FILE`). Fotoğraf kontrolü uyarıları üretimi durdurmaz: ön fotoğrafta yüz bulunamasa bile akış yedek yola geçer, sorun işin `warnings` listesinde döner. İsteğe bağlı profil okunamazsa akış onsuz sürer.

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
- `error` yalnız `status = "error"` iken doludur ve bir `Issue` taşır (`UNSUPPORTED_FILE` ya da `PIPELINE_FAILED`). Akış yedek yollarla devam ettiyse bu durum `warnings` içinde görünür (ör. ön fotoğrafta yüz yoksa `FACE_NOT_FOUND`, FLAME yoksa `PLACEHOLDER_HEAD`). Hiçbir yedek yol sessiz kalmaz; kodlar aşağıdaki tablonun "yalnız iş" bölümündedir.

### `GET /api/jobs/{id}/photos/{slot}.jpg`

Bindirme görünümünün arka planı. Yüklenen dosya yerine bunu kullanın: Chrome HEIC açamıyor.

- `slot`: `front | right45 | left45 | right90 | left90`. Bilinmeyen alan 422 döner.
- **200 `image/jpeg`:** oturtmada kullanılan görüntünün kendisi (`io.load_image` çıktısı): EXIF yönü uygulanmış, uzun kenarı 1600 px'e küçültülmüş. Boyutu `metadata.json → cameras` içindeki aynı `view`'in `width × height` değeriyle birebir aynıdır, K matrisi doğrudan bu görüntüye uyar.
- **404:** iş yok, iş silinmiş ya da o alana fotoğraf yüklenmemiş.
- `Cache-Control: no-store`: "Verilerimi sil"den sonra tarayıcı önbelleğinde yüz fotoğrafı kalmaz.
- Fotoğraf yüklenmiş ama o açıda yüz bulunamamışsa kamerası `cameras`'ta yer almaz; uç yine 200 döner. Arayüz yalnız kamerası olan alanları ister.
- Akışa dokunmaz: dosya istek gelince yeniden işlenir. 12 MP JPEG'de ~0,2 sn sürer, yanıt ~330 KB'tır (M serisi Mac).
- Uç yeni dosya ya da günlük kaydı yazmaz. Kaynak, iş klasöründeki yüklenen fotoğraftır (`data/runtime/<iş>/inputs/`). `DELETE /api/jobs/{id}` ve `make purge` onu da siler.

## `model.glb`

GLB 2.0, metre, kanonik çerçeve (`+Y` yukarı, `+Z` ileri). Düğümlerde dönüşüm yoktur.

- **`head`:** FLAME kafası, dokulu (`skin` malzemesi, `baseColorTexture`). `metadata.json → vertex_map` ve düzenleme araçları yalnız bu düğümün vertex'lerine uygulanır. Ölçüm (`make eval`) de yalnız bu düğümü okur. Saç eklendiyse başın arkası saçın altına alınmış (en çok 25 mm; Eren'in iki çekiminde 10 ve 14 mm), kulaklar taramadaki yerlerine kaymıştır (en çok 15 mm); yüzün, burnun ve başın ön yarısının vertex'leri saçsız modeldekiyle aynıdır. Doku bu kafaya pişer: kulakta, kulak arkasında ve başın arkasında saç çizgisinin çevresinde saçsız modelden farklıdır, yüzde fark gözle görülmez. Kafa tamponları (bufferView 0–4) saç olsa da aynı yerde durur; arayüz düzenlenen konumları yerinde yazar.
- **`hair` (isteğe bağlı, Faz 2.8):** taramanın saçı; oturtmanın kafa derisinin üstünde düzgün bir katman. Yalnız yüklenen videonun hazır taraması varsa (`make scan`; video dosyası birebir aynı olmalı) ve saç çıkarılabildiyse bulunur. Tarama var ama saç çıkmazsa `HAIR_NOT_USED` uyarısı döner; videonun taraması yoksa ya da video verilmediyse uyarı da yoktur. Kendi dokusu vardır (taramanın karelerinden) ve iki primitive'dir: opak bölüm (`hair` malzemesi) ve saç çizgisinin dışına taşıp saydamlaşan kenar (`hair_edge`: `alphaMode: BLEND`, saydamlık `COLOR_0`'ın alfasında, `COLOR_0`'ın rengi beyaz). Dokusu yapılamazsa tek primitive'dir: opak, dokusuz, renk `COLOR_0`'da (glTF kuralı, doğrusal; `TEXTURE_DEGRADED`). Malzemeler çift yüzlüdür. Düzenlenmez; kafa düzenlense de olduğu gibi çizilir. FLAME topolojisinde değildir, `vertex_map`'e girmez.
- **Kafayı bulma:** adı `head` olan düğüm. "En büyük mesh" kuralı yalnız adlı düğüm yoksa (eski ya da dışarıdan gelen GLB) yedektir.
- **`export.zip`:** `model.glb`, `model.obj` + `model.mtl` + `texture.png` (yalnız kafa). Saç varsa ayrıca `hair.obj` + `hair.mtl` + `hair_texture.jpg`: OBJ'de vertex saydamlığı olmadığı için saydam kenar kesilmiştir. Saçın dokusu yapılamadıysa yerine `hair.ply` (ikili PLY, vertex rengi sRGB `uchar`): OBJ'nin standart vertex rengi yoktur.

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

Kodlar `backend/app/core/errors.py` içindedir. Arayüz önce `frontend/src/i18n/tr.ts → issues[code]` metnini gösterir; backend `message` alanı yedektir. Yeni kod eklenince bu tablo, `errors.py`, `frontend/src/api/types.ts` (`IssueCode`), `tr.ts` ve sahte API'nin önem tablosu (`frontend/src/api/mock.ts → ISSUE_SEVERITY`) aynı commit'te güncellenir; `frontend/src/api/contract.test.ts` eşleşmeyi denetler.

**Önem kuralı (uyar ama kilitleme):** `error` yalnız dosya kullanılamıyorsa ya da iş başarısız olduysa döner. Fotoğraf kontrollerinin hepsi `warning`dır; arayüz "Oluştur"u kilitlemez. İş bittikten sonra `warnings` içinde dönen kodlar için arayüz geçmiş zamanlı metin gösterir.

| Kod | Önem | Nerede | Ne zaman |
|---|---|---|---|
| `MISSING_PHOTO` | error | `/reconstruct` (400) | Zorunlu üç fotoğraftan biri yok |
| `UNSUPPORTED_FILE` | error | `/validate`, `/reconstruct` (400), iş `error` | Dosya türü okunamıyor |
| `PIPELINE_FAILED` | error | iş `error` | Üretim beklenmedik bir hatayla durdu |
| `FACE_NOT_FOUND` | warning | `/validate`, iş `warnings` | Yüz bulunamadı. İşte: ön fotoğrafta yüz yok, akış yedek yola geçti |
| `MULTIPLE_FACES` | warning | `/validate` | Birden fazla yüz var; en büyüğü kullanılır |
| `WRONG_POSE` | warning | `/validate` | Açı alana uymuyor: ön \|yaw\| ≤ 18°; çapraz 15–68° ve doğru yönde; profil \|yaw\| ≥ 40° ve doğru yönde |
| `SWAPPED_SIDES` | warning | `/validate` | Sağ ve sol (çapraz ya da profil) yer değiştirmiş. Arayüz "yerlerini değiştir" önerir |
| `BLURRY` | warning | `/validate` | Yüz kırpıntısında Laplacian varyansı 10'dan düşük |
| `BAD_LIGHTING` | warning | `/validate` | Parlaklık düşük ya da yüzün sol ve sağ yarısı dengesiz |
| `FACE_TOO_SMALL` | warning | `/validate` | Yüz yüksekliği görüntünün %22'sinden ya da 150 pikselden az |
| `NOT_NEUTRAL` | warning | `/validate` | Gülümseme, açık ağız ya da kapalı göz (blendshape) |
| `GLASSES` | warning | `/validate` | Gözlük var (YOLO-seg; model yoksa kontrol atlanır) |
| `NOSE_OCCLUDED` | warning | `/validate` | Burun el, maske ya da aksesuarla kısmen kapalı (YOLO-seg; yalnız ön ve çapraz; model yoksa atlanır) |
| `FOREHEAD_COVERED` | warning | `/validate` | Alın saç ya da şapkayla kapalı (alın bölgesinde saç maskesi oranı; YOLO-seg, yoksa MediaPipe saç maskesi) |

**Yalnız iş uyarıları (yedek yollar).** Yalnız işin `warnings` listesinde ve `metadata.json → warnings` içinde döner, `/validate` döndürmez (`errors.py → JOB_ONLY_CODES`, `types.ts → JobOnlyIssueCode`). Her biri akışın bir yedek yola düştüğünü söyler. Nedenin ayrıntısı sunucu günlüğündedir; kurulum eksiği `make doctor` ile görülür. Arayüz `PLACEHOLDER_HEAD` ve `AVERAGE_FACE`'i modelin üstünde kırmızı "Bu model kişiye özgü değil" kutusunda, ötekileri altta sarı "Uyarılar" kutusunda gösterir.

| Kod | Aşama | Ne zaman |
|---|---|---|
| `PLACEHOLDER_HEAD` | texture | Oturtma yok: kapalı (`BURUN_ENABLE_FITTING=false`), FLAME ya da modül eksik, oturtma çöktü ya da sonuç akla yatkın değil. Yer tutucu kafa çıktı |
| `AVERAGE_FACE` | fitting | Hiçbir görünümde PnP tutmadı; ortalama FLAME şablonu döndü. Görünümlerin düşmesi bunun içindedir, ayrıca uyarılmaz |
| `PROFILE_DROPPED` | io, fitting | Yüklenen ±90° profil okunamadı ya da yüz noktası bulunamadı (MediaPipe ve YOLO-pose); kamerası varsayım. Dokudan ve bindirmeden çıktı |
| `OBLIQUE_DROPPED` | fitting | Yüklenen 45° fotoğrafta yüz noktası bulunamadı; dokudan ve bindirmeden çıktı |
| `PROFILE_MISALIGNED` | nose_refine, texture | Profilin silüeti ince ayarda kullanılamadı (hiza tutmadı ya da silüet çıkmadı) ya da YOLO-pose profil kamerası doku için ön kontura hizalanamadı |
| `NOSE_REFINE_REJECTED` | nose_refine | Burun ince ayarı çöktü, emniyet denetiminden geçemedi ya da profil kontur hatasını 0,5 mm'den fazla büyüttü; oturtmanın burnu kaldı |
| `SEGMENTATION_MISSING` | texture | Kişi maskesi çıkarılamadı; doku maskesiz pişti |
| `TEXTURE_FALLBACK` | texture | Doku pişirme çöktü; yalnız ön fotoğraf izdüşümü |
| `TEXTURE_DEGRADED` | texture | Dokunun bir iç adımı atlandı: çok bantlı harmanlama, yüzde dikiş düzleme, bölge kuralları, video ton eşleme, yüksek çözünürlüklü kaynak, göz maskesi, saçın ya da kulağın dokusu… Liste günlükte |
| `VIDEO_NOT_USED` | io, texture | Video verildi ama okunamadı ya da hiçbir karesi modele katılmadı |
| `HAIR_NOT_USED` | fitting, export | Videonun hazır taraması var (`make scan`, Faz 2.8) ama saç eklenemedi: tarama okunamadı, yüz noktası hizası tutmadı, saç bulunamadı, başın arkasının kayması akla yatkın çıkmadı, oturtma ortalama yüze düştü ya da saçlı GLB yazılamadı. GLB'de `hair` düğümü yok; kafa saçsız modeldeki gibi |

Eşikler `backend/app/pipeline/quality.py` (`FRONT_MAX_YAW`, `OBLIQUE_YAW`, `PROFILE_MIN_YAW`, `BLUR_MIN_LAPLACIAN`, `MIN_FACE_HEIGHT_*`) ve `landmarks.classify_view` ile aynıdır; biri değişirse öteki de güncellenir. Değerler FEI ve takım ölçümleriyle ayarlandı (#28).
