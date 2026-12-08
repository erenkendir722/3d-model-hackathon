# Arşiv: hackathon sonu tanı betikleri (6 Aralık 2026)

Model ilk kez gerçek bir yüzle görüldükten sonra, 6 Aralık 06:00–08:50 arasında, doku ve hizalama hatalarını bulmak için yazıldılar. Geçici klasörden olduğu gibi kopyalandılar ve bakımları yapılmıyor.

- **Yalnız sayı:** hepsi yalnız sayı yazar, görüntü üretmez (CLAUDE.md §3).
- **Sabit yollar:**
  - `sys.path` eski worktree'nin backend'ine (`../3d-model-hackathon-doku/backend`) işaret ediyor.
  - Önbellek yolu eski geçici klasördeki `fit_cache.pkl`.
  - Çalıştırmadan önce ikisi de güncellenmeli.
  - `fit_cache.pkl`'yi `diag.py` üretir. Yüz verisinden türediği için repoda yok.
- **Kullanım:** `docs/benzerlik_plani.md` Faz 0.5'teki `scripts/eval_likeness.py` bunlardan yazılacak. En çok işe yarayanlar:
  - `photo_consistency.py`: renk farkı ve keskinlik.
  - `profile_reg.py`: dönmeli profil hizası.

| Betik | Ne ölçer ya da ne yapar |
|---|---|
| `photo_consistency.py` | GLB'yi her fotoğraf kamerasından çizer; görünüm ve bölge başına ΔE76, ΔL ve keskinlik oranı verir |
| `diag.py` | Oturtmayı süreç içinde çalıştırır; görünüm başına, bölge bölge izdüşüm hatasını ölçer; `fit_cache.pkl`'yi yazar |
| `profile_reg.py` | Profil kamerasını ön kontura dönmeli 2B ICP ile hizalama prototipi |
| `run_variant.py`, `bake_exp.py` | Akışı ya da yalnız doku pişirmeyi farklı `BURUN_*` ayarlarıyla çalıştırır |
| `view_stats.py`, `view_stats2.py` | Girdi görünümlerinde video renk etiketi, deri ve saç L*a*b* değerleri, sınıf oranları |
| `tone_check.py` | Video ton eşlemesinden önce ve sonra deri ve saç L*a*b* medyanları |
| `region_cov.py`, `region_tex.py`, `neck_glb.py` | Bölge bölge kapsama ve doku L* dağılımı, boyunda koyu leke oranı |
| `eye_check.py`, `eye_front.py`, `eye_tex.py` | Göz küresinde fotoğraftan ve dolgudan gelen pay, sklera benzeri piksel oranı, kapak bandının L* değeri |
| `blob_check.py`, `fill_check.py`, `side_check.py` | Kulak arkası ve yan kafa texel'lerinin kaynağı, profil dolgusunun katkısı |
