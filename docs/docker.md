# Docker ile kurum içi (on-premise) kurulum

Burun 3D tek bir Docker imajı olarak kurulur. Arayüz ve API aynı porttan sunulur. İmaj çalışırken internete ihtiyaç duymaz. Fotoğraflar ve üretilen modeller kurumun kendi makinesinden çıkmaz.

- **Tek komut:** `docker compose up -d --build`, ardından tarayıcıda `http://localhost:8000`.
- **İnternetsiz makine:** imaj bir dosyaya kaydedilip (`make docker-save`) USB ile taşınır ve `docker load` ile yüklenir.
- **GPU şart değil:** varsayılan imaj CPU'da çalışır. NVIDIA GPU varsa ayrı bir ek dosyayla kullanılır.

## Gereksinimler

| | En az | Önerilen |
|---|---|---|
| Docker | Docker Desktop (Windows / macOS) ya da Docker Engine + Compose v2 (Linux) | |
| Bellek | Docker'a 6 GB | 8 GB |
| Disk | 5 GB (imaj ~2 GB + derleme) | 10 GB |
| İşlemci | 4 çekirdek, x86_64 ya da arm64 | 8 çekirdek |

## Hızlı başlangıç (kaynak koddan)

```bash
git clone https://github.com/erenkendir722/3d-model-hackathon.git
cd 3d-model-hackathon
# İsteğe bağlı ama önerilir: FLAME 2023 Open → assets/flame/flame2023_Open.pkl (assets/flame/README.md)
docker compose up -d --build
```

- İlk derleme 5–10 dakika sürer: paketler, MediaPipe modelleri ve arayüz derlemesi. Sonraki derlemeler önbellekten gelir.
- Hazır olunca `docker compose ps` çıktısında durum `healthy` görünür. Uygulama: `http://localhost:8000`.
- Kısayollar: `make docker-up`, `make docker-logs`, `make docker-down`, `make docker-purge`.

## İnternetsiz makineye kurulum (imaj dosyası)

Derleyen makinede:

```bash
make docker-build          # ya da: docker compose build
make docker-save           # → dist/burun3d-<mimari>.tar.gz
```

Hedef makineye `dist/burun3d-<mimari>.tar.gz` ve `docker-compose.yml` götürülür:

```bash
docker load -i burun3d-amd64.tar.gz
docker compose up -d       # compose dosyasının bulunduğu klasörde
# compose dosyası yoksa aynı şey tek satırla:
docker run -d --name burun3d -p 127.0.0.1:8000:8000 -v burun-veri:/data --restart unless-stopped burun3d:latest
```

**Mimari:** imaj, hedef makinenin mimarisinde derlenmeli.
- Windows ve Linux PC'ler `amd64`, Apple Silicon Mac'ler `arm64` ister.
- Apple Silicon'da `make docker-build PLATFORM=linux/amd64` öykünmeyle çalışır. Yavaştır, derleme sonundaki öz denetim de çökebilir.
- `amd64` imajını bir x86 makinede derlemek en güvenlisidir (ör. Ayhan'ın laptop'u).

## FLAME

FLAME 2023 Open kayıt gerektirdiği için repoda yoktur. İmaja girmesinin iki yolu var:

1. **Derlemede (önerilen):** dosya derleme sırasında `assets/flame/` altındaysa imaja girer. Önbellekleri (`flame_cached.npz`, `mp_to_flame_embedding.npz`) derlemede üretilir, böylece ilk iş hızlı başlar. FLAME yokken derlemenin durması için: `REQUIRE_FLAME=1 docker compose build`.
2. **Çalışma anında:** `docker-compose.yml` içindeki FLAME `volumes` satırını açın. Önbellek ilk açılışta üretilir ve kapsayıcı yeniden oluşturulunca baştan üretilir.

FLAME yoksa akış çökmez, yer tutucu kafayla çalışır. Derleme günlüğünde ve öz denetimde `! FLAME yok` uyarısı görünür.

## Lisans

- **Varsayılan imajda Ultralytics YOLO yoktur** (THIRD_PARTY_LICENSES.md, "Docker imajı").
  - Ultralytics YOLO (AGPL-3.0, ✖) yalnız `WITH_YOLO=1` ile girer: `WITH_YOLO=1 docker compose build`. O zaman `assets/weights/` altındaki `best_seg.pt` (ten/burun/gözlük maskesi) ve `best_pose.pt` (profil yedeği) de imaja kopyalanır.
  - Varsayılan imajdaki tek ✖ bileşen, çekirdek akıştaki MediaPipe→FLAME nokta gömmesinin kalibrasyonudur: burun ve göz noktalarının konumu ticari kullanıma kapalı FEI + AxonData yüzlerinden ölçülen medyanla düzeltilir (THIRD_PARTY_LICENSES.md).
- **FLAME 2023 Open** CC-BY-4.0 lisanslıdır. Yeniden dağıtıma izin verir, atıf zorunludur. Atıf imajın içindeki `/app/THIRD_PARTY_LICENSES.md` dosyasındadır.
  - Takım kuralı: FLAME'li imaj herkese açık bir registry'ye (Docker Hub, GHCR vb.) ya da herkese açık bir bağlantıya konmaz. Dosya elden verilir (`assets/flame/README.md`).
- `dist/` gitignored'dır. `make docker-save` çıktısı commit edilmez.

## GPU (NVIDIA)

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

- **Gerekenler:** NVIDIA sürücüsü ve NVIDIA Container Toolkit. Windows'ta Docker Desktop + WSL2 yeterli.
- **torch sürümü:** varsayılan `cu128` (CUDA 12.8, sürücü ≥ 570). Daha eski bir sürücüde `TORCH_VARIANT=cu126` kullanın.
- **Ölçüm:** M1'de CPU (3,8 sn) MPS'ten (13,7 sn) hızlıydı. GPU'nun bu akışta kazandırıp kazandırmadığı RTX 4060 ölçümüyle belli olacak. GPU imajı henüz bir NVIDIA makinede denenmedi.

## Ayarlar

Değişkenler kabuktan ya da repo kökündeki `.env`'den okunur.

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `BURUN_BIND` | `127.0.0.1` | Yalnız bu makineden erişim. Kurum ağına açmak için `0.0.0.0` (uygulamada kimlik doğrulama yok; yalnız güvenilen iç ağda açın) |
| `BURUN_PORT` | `8000` | Makinedeki port |
| `BURUN_DEVICE` | `auto` | `auto` · `cpu` · `cuda` |
| `BURUN_ENABLE_FITTING` | `true` | `false`: FLAME oturtma kapalı, yer tutucu kafa (acil durum anahtarı) |
| `BURUN_ENABLE_NOSE_REFINE` | `false` | Profil silüetiyle burun ince ayarı (Set B'de profili kötüleştirdiği için kapalı; `docs/benzerlik_plani.md`, 1.3) |
| `BURUN_ENABLE_EYELID_FIT` | `true` | Göz kapağı açıklığını fotoğraflara uydurma. `false`: FLAME şablonunun geniş açıklığı kalır (`docs/benzerlik_plani.md`, 1.1) |
| `BURUN_TEXTURE_SIZE` | `4096` | Doku çözünürlüğü (texel). Renk fotoğrafın en çok bu kenardaki hâlinden örneklenir; 12 MP'lik fotoğraf tam çözünürlükte. Bellek ya da süre sıkışırsa `3072` ya da `2048` |
| `BURUN_TEXTURE_EQUALIZE` | `false` | `true`: görünümler arası renk eşitleme (L\*a\*b\*). Dokuya ~0,2 sn ekler (5 fotoğraf, 2048 px) |
| `BURUN_VIDEO_MAX_FRAMES` | `24` | Videodan alınan aday kare sayısı (zaman dilimi başına en net kare; her biri MediaPipe'tan geçer, oturtmaya en çok 7'si girer). Süre 10 dk sınırına yaklaşırsa `12` |
| `BURUN_VIDEO_DEADLINE_S` | `60` | Video çözme üst sınırı, sn. Kesilirse dönüşün sonu (bir taraf) kaybolur; 4K60 20 sn video ≈10 sn |
| `TORCH_VARIANT` (derleme) | `cpu` | `cpu` · `cu126` · `cu128` · `lock` (uv.lock'taki PyPI torch'u, CUDA 13) |
| `WITH_YOLO` (derleme) | `0` | `1`: Ultralytics + YOLO ağırlıkları (AGPL, ✖) |
| `REQUIRE_FLAME` (derleme) | `0` | `1`: FLAME yoksa derleme durur |

## Kişisel veri

- **Derleme bağlamı izin listesiyle kurulur** (`.dockerignore`). `data/`, `submission/`, fotoğraf ve video dosyaları bağlama giremez, bu yüzden imaja da giremez.
- **Yüklenen fotoğraflar ve üretilen modeller** yalnız `burun-veri` volume'unda (`/data`) durur.
  - Uygulamadaki "Verilerimi sil" düğmesi bir işin dosyalarını siler.
  - `make docker-purge` (`docker compose down -v`) volume'un tamamını siler.
- **Dış bağlantı yok:** imaj çalışırken hiçbir dış servise bağlanmaz. Modeller imajın içindedir ve telemetri yoktur.
- **Kısıtlı yetki:** kapsayıcı root olmayan `burun` kullanıcısıyla çalışır. Port varsayılan olarak yalnız `127.0.0.1`'e açılır.

## Denetim ve sorun giderme

```bash
docker compose ps                                              # durum: healthy
curl -s http://localhost:8000/api/health                       # {"status":"ok","device":"cpu",...}
docker compose exec burun3d python /app/scripts/docker_smoke.py   # paketler, modeller, FLAME
docker compose logs -f                                         # günlük ("ısınma bitti: … sn")
```

- **Port dolu:** `BURUN_PORT=8080 docker compose up -d`.
- **Derleme bellek hatasıyla duruyor:** Docker Desktop → Settings → Resources → Memory ≥ 6 GB.
- **İlk iş yavaş:** açılıştaki ısınma (modeller, UV atlası) bitmeden gelen iş onu bekler. Günlükte `ısınma bitti` satırını bekleyin.
- **Güncelleme:** `git pull && docker compose up -d --build`. Volume'daki veriler korunur.
- **Öz denetim derlemede duruyor:** `✖` satırı eksik paketi ya da modeli söyler. Yaygın nedenler: ağ kesintisi (MediaPipe indirmesi) ya da öykünmeyle başka mimari için derleme.
