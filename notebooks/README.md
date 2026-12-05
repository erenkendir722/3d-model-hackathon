# Notebook'lar (sahip: Eren)

## `colab_backend.ipynb`: yedek backend

Tek hücrede ayağa kalkar:
1. Repoyu klonlar.
2. Bağımlılıkları kurar. Colab'daki torch kullanılır; yalnız eksik paketler `pip` ile eklenir.
3. FLAME'i Drive'dan kopyalar.
4. Sunucuyu başlatır.
5. cloudflared tünel URL'sini yazdırır.

Frontend yerelde çalışır. `.env` dosyasına `VITE_API_BASE=<tünel URL'si>` yazılır.

**Kurallar:**
- Gizli test seti Colab'da yalnız organizasyon izin verirse işlenir. Varsayılan, yerelde işlemektir.
- Notebook'lar **çıktısız** commit edilir: `jupyter nbconvert --clear-output --inplace <dosya>.ipynb`.
- GPU: varsayılan L4. Ağır deney için A100. TPU kullanmayın; akışımıza uygun değil.

`experiments/` klasörü hızlı denemeler içindir; yüz görüntüsü içeren hücre çıktısı commit edilmez.
