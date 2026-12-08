# Puan kartı (insan değerlendirmesi)

Benzerliğin asıl ölçütü budur (`docs/benzerlik_plani.md` §2.1). Sayısal ölçüler (`make eval`) yalnız yol gösterir. Bu şablon her ölçümde kopyalanır: `docs/sonuclar/<YYYY-AA-GG>_<sürüm>_<kişi>_puan.md`.

## Kurallar

- **Puanlayıcılar:** en az iki kişi. Biri Eren dışında, kişiyi tanıyan biri olur. Eren'in puanı tek başına yetmez.
- **Bağımsızlık:** herkes ötekinin puanını görmeden puan verir. Sonra konuşulabilir, ama yazılan puan değişmez.
- **Kör karşılaştırma:** iki sürüm karşılaştırılıyorsa puanlayıcıya hangisinin yeni olduğu söylenmez. Sürümler "X" ve "Y" diye gösterilir.
- **Nasıl bakılır:** model uygulamada açılır. Her Set B fotoğrafı bindirme aracıyla modelin üstüne getirilir ve aynı açıdan yan yana görülür. Set B hiçbir zaman girdi olmamış fotoğraflardır (§3).
- **Puan:** her madde 0–4 arası tam sayıdır. Aşağıdaki tanımlardan modele en çok uyanı seçilir; arada kalınırsa düşük olan yazılır.
- **Kişisel veri:** bu dosyaya fotoğraf ya da ekran görüntüsü girmez. Puanlayıcının adı değil rolü yazılır (Eren, tanıyan kişi, tanımayan kişi). Notlar kişinin yüzünü değil, modelin kusurunu anlatır: "sol 90°'de burun ucu kısa", "boyunda leke".

## Maddeler

### A1 Tanınırlık

Kişiyi tanıyan biri, modeli fotoğrafla aynı açıdan yan yana görünce onu tanıyor mu?

| Puan | Tanım |
|---|---|
| 0 | Başka biri gibi; tanınmıyor. |
| 1 | Söylenince benzerlik görülüyor, kendiliğinden tanınmıyor. |
| 2 | Birkaç özellik tanıdık; ilk bakışta değil, ikinci bakışta tanınıyor. |
| 3 | İlk bakışta tanınıyor; bir iki fark hemen göze çarpıyor. |
| 4 | İlk bakışta tanınıyor; farklar ancak aranınca bulunuyor. |

### A2 Ten dokusu

Ten rengi, tonu ve ayrıntısı fotoğrafa uyuyor mu?

| Puan | Tanım |
|---|---|
| 0 | Doku yok ya da bozuk: gri, yanlış yere boyanmış (ör. boyunda kıyafet), büyük renk blokları. |
| 1 | Belirgin kusurlar: lekeler, dikiş izleri; ton fotoğraftan çok farklı. |
| 2 | Ton yakın ama doku bulanık, ya da birkaç bölgede leke veya dikiş görünüyor. |
| 3 | Ton ve keskinlik iyi; küçük kusurlar var (göz çevresi, saç çizgisi, kulak). |
| 4 | Fotoğrafla aynı ton ve keskinlikte; dikiş ve leke görünmüyor. |

### A3 Profilde burun (±90°)

Sağ ve sol 90° fotoğrafta burnun konturu (kök, sırt, kambur, uç, kolumella) modelle örtüşüyor mu? İki yan farklıysa kötü olan yanın puanı yazılır; notta o yan belirtilir.

| Puan | Tanım |
|---|---|
| 0 | Burun profili bambaşka. |
| 1 | Boyu kabaca tutuyor; kambur, uç ya da kök belirgin biçimde yanlış. |
| 2 | Kontur kabaca örtüşüyor; bir bölgede (kambur, uç ya da kök) gözle görülür sapma var. |
| 3 | Kontur örtüşüyor; sapma küçük ve ancak bakınca fark ediliyor. |
| 4 | Bindirmede kontur fotoğrafla çakışıyor. |

### A4 Önden ve alttan burun

Önden ve alttan fotoğrafta burnun genişliği, kanatları, delikleri ve simetrisi uyuyor mu?

| Puan | Tanım |
|---|---|
| 0 | Burun önden ya da alttan bambaşka: çok geniş, çok dar ya da yamuk. |
| 1 | Genişlik ya da kanat konumu belirgin biçimde yanlış, ya da burun yana kaymış. |
| 2 | Genişlik yakın; kanatlarda, deliklerde ya da sırt çizgisinde gözle görülür fark var. |
| 3 | Genişlik, kanatlar ve simetri uyuyor; fark küçük. |
| 4 | Önden ve alttan bindirmede burun fotoğrafla çakışıyor. |

### A5 Bütünlük

Model bir bütün olarak sağlam ve inandırıcı mı?

| Puan | Tanım |
|---|---|
| 0 | Delik, sivri çıkıntı, ters yüz ya da kopuk parça var; kafa bozuk. |
| 1 | Göz, ağız, kulak ya da saç çizgisinde gözle görülür bozukluklar var. |
| 2 | Bütün sağlam; bir iki bölge (kulak, boyun, saç) yapay ya da orantısız. |
| 3 | Sağlam ve orantılı; küçük yapaylıklar var. |
| 4 | Kusur yok; her açıdan inandırıcı. |

## Kopyalanacak şablon

```markdown
# Puan kartı: <YYYY-AA-GG>, <sürüm>, <kişi>

- Sürüm: `<etiket ya da commit>`
- İş: `<iş kimliği>`; girdi: Set A, <5 foto + video | yalnız 5 foto>
- Sayısal ölçüm: `docs/sonuclar/<dosya>.json`
- Bakılan Set B görünümleri: front, right45, left45, right90, left90, alttan, üstten
- Kör karşılaştırma: <yok | X = …, Y = … (puanlamadan sonra açılır)>

| Madde | P1 (Eren) | P2 (tanıyan kişi) | Ortalama | Not |
|---|---|---|---|---|
| A1 Tanınırlık | | | | |
| A2 Ten dokusu | | | | |
| A3 Profilde burun (±90°) | | | | |
| A4 Önden ve alttan burun | | | | |
| A5 Bütünlük | | | | |
| **Toplam (/20)** | | | | |

Önceki ölçüme göre: <ilk ölçüm | A1 +1, A3 −1, …>
```
