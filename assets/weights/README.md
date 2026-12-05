# Eğitilmiş ağırlıklar (gitignored)

Sorumlu: **Ayhan**. Ultralytics platformunda eğitilen modeller buraya konur:

- `best_seg.pt` ya da `best_seg.onnx`: YOLO26s-seg, 7 sınıf (ten, burun, kaş, göz, dudak, saç/şapka, gözlük)
- `best_pose.pt` ya da `best_pose.onnx`: YOLO26s-pose, 18 burun/yüz noktası

Ayrıntılar `ml/README.md`'de.

- Dosyalar takıma elden paylaşılır.
- Lisans: Ultralytics AGPL-3.0; eğitim verisi yalnız ticari olmayan araştırma içindir. README'de ✖ ile işaretli.
- Dosya yoksa ya da `BURUN_ENABLE_CLASSIFIERS=false` ise bu modeller devre dışı kalır; akış etkilenmez.
