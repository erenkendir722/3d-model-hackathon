# Ultralytics modelleri (sahip: Ayhan)

Kritik yolda değil. Ağırlık yoksa ya da `BURUN_ENABLE_CLASSIFIERS=false` ise akış MediaPipe ile aynen çalışır. Gerekçeler `PLAN.md` §1 (karar 4) ve §8'de.

| Model | Görev | Eğitim verisi | Etiket kaynağı | Akışta kullanımı |
|---|---|---|---|---|
| `best_seg.pt` (YOLO26s-seg, 512 px) | 7 sınıf: `0 skin, 1 nose, 2 eyebrow, 3 eye, 4 lip, 5 hair_hat, 6 eyeglasses` (`skin` yalnız yüz derisi; kulak ve boyun hiçbir sınıfta yok) | CelebAMask-HQ, 2.412 görüntü (212'si gözlüklü) | CelebAMask-HQ maskeleri (elle çizilmiş) | `GLASSES` / `FOREHEAD_COVERED` uyarısı, dokuda ten maskesi, önden burun konturu |
| `best_pose.pt` (YOLO26s-pose, 512 px) | 18 burun/yüz noktası, `kpt_shape: [18, 3]` | AFLW2000-3D + FEI + AxonData kareleri, 2.667 görüntü | MediaPipe noktaları (damıtma) | Yalnız MediaPipe'ın yüz bulamadığı görünümde yedek; ölçülmeden açılmaz |

## 18 nokta (MediaPipe indeksi)

| # | Nokta | MP | # | Nokta | MP |
|---|---|---|---|---|---|
| 0 | Nasion | 168 | 9 | Kanat kavisi (görüntü solu) | 129 |
| 1 | Rhinion | 6 | 10 | Kanat kavisi (görüntü sağı) | 358 |
| 2 | Orta burun sırtı | 197 | 11 | Burun deliği (görüntü solu) | 79 |
| 3 | Supratip | 195 | 12 | Burun deliği (görüntü sağı) | 309 |
| 4 | Pronasale | 4 | 13 | Göz dış köşesi (görüntü solu) | 33 |
| 5 | Infratip | 1 | 14 | Göz dış köşesi (görüntü sağı) | 263 |
| 6 | Subnasale | 2 | 15 | Dudak köşesi (görüntü solu) | 61 |
| 7 | Kanat tabanı (görüntü solu) | 98 | 16 | Dudak köşesi (görüntü sağı) | 291 |
| 8 | Kanat tabanı (görüntü sağı) | 327 | 17 | Menton | 152 |

- "Görüntü solu" kişinin **sağ** tarafıdır. Kodda kişiye göre adlandır (+X = kişinin solu, `docs/conventions.md`).
- `flip_idx: [0, 1, 2, 3, 4, 5, 6, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 17]`
- 18 noktanın hepsi MediaPipe'ın 478 noktası içinde var. MediaPipe çalışıyorsa akış doğrudan onları kullanır.

## Veri ve eğitim

- Veri ve hazırlama betikleri Ayhan'ın makinesinde, repo dışındaki hazırlık klasöründe. Betikler yolları parametreli hâle getirilip bu klasöre taşınacak; veri taşınmaz.
- Eğitim Ultralytics platformunda yapıldı: seg 80 epoch, pose 90 epoch, ikisi de 512 px, batch 64. Yedek: aynı ayarlarla yerelde RTX 4060 (seg 35 epoch, pose 50 epoch, batch 16).
- `ml/datasets/` ve `ml/runs/` gitignored'dır.

## Kabul ölçütü

- **Seg:** doğrulama setinde görüntü düzeyinde gözlük var/yok doğruluğu ≥ %95. Takım üyelerinin gözlüklü ve gözlüksüz fotoğraflarıyla elle test edilir.
- **Pose:** MediaPipe'a göre nokta hatası raporlanır. Akışa girmesi için dev sette profil kontur hatasını düşürmesi gerekir.
- **Sızıntı:** FEI ve AxonData kareleri pose eğitiminde de var. Bu kişilerle ölçülen YOLO-pose başarısı geçerli sayılmaz.

## Çıkarım, gizlilik ve lisans

- Çıktı `.pt` ya da ONNX olarak `assets/weights/` altına konur. Backend çıkarımı ONNX ve onnxruntime ile de yapılabilir; böylece çalışma zamanında Ultralytics gerekmez. Karar Ayhan'da. Gerekirse `make setup-ml` çalıştır.
- Eğitim verisinde katılımcı yüzü yoktur; yalnız kamuya açık araştırma setleri kullanıldı. Takım ve test fotoğrafları platforma yüklenmez. Görüntüler asistana gösterilmez (`CLAUDE.md` §3).
- Lisans: Ultralytics AGPL-3.0. CelebAMask-HQ, AFLW2000-3D ve FEI yalnız ticari olmayan araştırma içindir. AxonData örnek setinin lisansı doğrulanacak. Hepsi README'de ✖ ile işaretlenir.
