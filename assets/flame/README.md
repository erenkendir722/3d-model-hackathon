# FLAME 2023 Open (gitignored)

Sorumlu: **Ayhan**. Bu klasördeki model dosyaları repoya **girmez** (`.gitignore`).

1. https://flame.is.tue.mpg.de adresine kaydol. E-posta onayı gerekir; ilk iş bu.
2. **Downloads** sayfasından **FLAME 2023 Open** paketini indir. Lisansı CC-BY-4.0'dır ve ticari kullanıma açıktır; atıf zorunludur (`THIRD_PARTY_LICENSES.md`).
3. `flame2023_Open.pkl` dosyasını bu klasöre koy: `assets/flame/flame2023_Open.pkl`.
4. İsteğe bağlı: aynı sayfada MediaPipe nokta gömmesi varsa indir. Lisansını kontrol et ve `THIRD_PARTY_LICENSES.md`'ye işle.
5. Dosyayı takıma elden ya da USB ile ver. GitHub'a ya da herkese açık bir bağlantıya koyma.

Notlar:
- **Doku uzayı:** FLAME'in hazır doku uzayı (`FLAME_texture`) CC BY-NC-SA lisanslıdır ve ticari kullanıma kapalıdır. Dokuyu fotoğraflardan üretiyoruz. UV düzeni bu paketten alınırsa README'de ✖ ile işaretlenir; alınmazsa `xatlas` ile kendi UV'mizi üretiriz.
- **Yükleme hatası** (ör. chumpy bağımlılığı) olursa pkl'yi bir kez npz'ye dönüştürüp öyle kullanırız.
- **Kayıt gecikirse** yedek: ICT-FaceKit (MIT, tam kafa, UV'li). Bkz. `PLAN.md` §12.
