// 12 burun aracının ağırlık ve yön alanları (F6). Sahip: Anıl.
// Her alan: ağırlık w ∈ [0, 1] (düz tepeli çekirdek + C2 yumuşak düşüş, dışında tam 0) × yön.
// Düşüş genişliği ≥ 2,3 × en büyük hareket: smootherstep'in en dik eğimi 1,875 olduğundan komşu
// vertex'lerin hareket farkı aralarındaki uzaklığın ~%80'ini aşmaz; yüzey katlanmaz, basamak oluşmaz.
// Araçlar birlikte kullanılınca eğimler toplanır: araç çiftleri uç değerlerde de katlanmaz (testli); daha çok
// aracın aynı yerde toplandığı uç birleşimlerde son güvenlik ağı foldGuard.ts'tir.
// Boyutlar ortalama buruna (45 mm) göre mm yazılır ve frame.scale ile kişinin burnuna ölçeklenir. Kanat
// araçlarının yanal pencereleri ise ölçülen kanat genişliğiyle ölçeklenir (alae.ts): kanat genişliği burun
// uzunluğuyla orantılı değildir. Düşüş genişlikleri her zaman frame.scale'dedir (katlanma payı harekete bağlı).
// Simetrik araçlar yalnız |x|'e bağlıdır; yanal yönler x'e göre tektir: sol ve sağ ayna görüntüsüdür.

import { TOOLS, type ToolId } from '../../config/tools';
import { REFERENCE_ALAR_HALF_WIDTH_M, type Alae } from './alae';
import { band, softSign } from './falloff';
import type { NoseCoords, NoseFrame } from './noseFrame';

const MM = 0.001;
const DEG = Math.PI / 180;
/** Alanın en büyük ağırlığı bunun altındaysa çekirdek burnu yakalayamamıştır: araç kapatılır (yanlış yeri büyütmeyiz). */
const MIN_PEAK = 0.3;
/** Kemer bundan alçaksa "kemer yok" sayılır: azaltma bir şey yapmaz. */
const MIN_HUMP_M = 0.1 * MM;
/**
 * Sırt kemerinin bölgesi, sırt ekseni boyunca (0 = nasion, 1 = pronasale). Kemer azaltma burada tam etkilidir;
 * kemer artırmanın tümseği de bunun içindedir. Ölçüm (kemer yüksekliği) aynı bölgede ölçülür (landmarks.ts): uca
 * yakın kısım (sd ≈ 0,74-0,84) uç üstü aracınındır. FLAME'in dışbükey sırtında en yüksek nokta sd 0,8'dedir;
 * bölge oraya uzansaydı ölçülen tepe tümseğin dışında kalır, kemer +1,5 ölçümde +1,18 görünürdü.
 */
export const HUMP_SD_RANGE: readonly [number, number] = [0.15, 0.7];
/**
 * Sırt şeridinin orta hattan yarı genişliği (mm, burun uzunluğuna ölçekli): kemer yüksekliği bu şeritte ölçülür
 * (landmarks.ts) ve kemer azaltmanın ölçekleyicisi de buradan alınır; ikisi aynı tepeyi görür, Δ = değer olur.
 * Eğri burunda sırt yana kayabilir, şerit bu yüzden ±4 mm.
 */
export const HUMP_RIDGE_HALF_WIDTH_MM = 4;

export interface ToolField {
  /** Etkilenen kaynak (FLAME) vertex'leri. */
  readonly indices: Uint32Array;
  /** Araç değerini (arayüz birimi: mm, ° ya da %) yer değiştirmeye çevirip `out`a ekler (metre). */
  accumulate(value: number, source: Float64Array, out: Float64Array): void;
}

export interface ToolRange {
  min: number;
  max: number;
}

export interface ToolFields {
  fields: Partial<Record<ToolId, ToolField>>;
  /** Bu burunda geçerli aralık; araç aralığından dar olabilir (kemer en çok kendi yüksekliği kadar azalır). */
  limits: Partial<Record<ToolId, ToolRange>>;
}

type Vec = [number, number, number];

interface Sparse {
  indices: Uint32Array;
  vectors: Float64Array;
  peak: number;
}

/** Sıfır olmayan vektörleri toplar. `fill` vektörü v'ye yazar (başta sıfırdır). */
function collect(count: number, fill: (i: number, v: Vec) => void): Sparse {
  const indices: number[] = [];
  const vectors: number[] = [];
  const v: Vec = [0, 0, 0];
  let peak = 0;
  for (let i = 0; i < count; i++) {
    v[0] = 0;
    v[1] = 0;
    v[2] = 0;
    fill(i, v);
    const magnitude = Math.hypot(v[0], v[1], v[2]);
    if (magnitude === 0) continue;
    indices.push(i);
    vectors.push(v[0], v[1], v[2]);
    if (magnitude > peak) peak = magnitude;
  }
  return { indices: Uint32Array.from(indices), vectors: Float64Array.from(vectors), peak };
}

function addScaled(sparse: Sparse, factor: number, out: Float64Array): void {
  const { indices, vectors } = sparse;
  for (let k = 0; k < indices.length; k++) {
    const o = 3 * indices[k];
    out[o] += factor * vectors[3 * k];
    out[o + 1] += factor * vectors[3 * k + 1];
    out[o + 2] += factor * vectors[3 * k + 2];
  }
}

/**
 * Doğrusal araç: yer değiştirme = değer × alan. Alan, en büyük vektörü `peak` olacak biçimde ölçeklenir:
 * kaydırıcı 2 mm ise en çok hareket eden vertex tam 2 mm (genişlikte her taraf 1 mm) gider.
 */
function linearField(count: number, peak: number, unit: number, fill: (i: number, v: Vec) => void): ToolField | null {
  const sparse = collect(count, fill);
  if (sparse.peak < MIN_PEAK) return null;
  const scale = (peak * unit) / sparse.peak;
  for (let k = 0; k < sparse.vectors.length; k++) sparse.vectors[k] *= scale;
  return { indices: sparse.indices, accumulate: (value, _source, out) => addScaled(sparse, value, out) };
}

function unionIndices(...lists: Uint32Array[]): Uint32Array {
  return Uint32Array.from(new Set(lists.flatMap((list) => Array.from(list)))).sort();
}

/** `alae`: ölçülen kanatlar (measureAlae); null ise kanat pencereleri burun uzunluğuyla ölçeklenir. */
export function buildToolFields(coords: NoseCoords, frame: NoseFrame, alae: Alae | null = null): ToolFields {
  const { count, x, sd, hd, sb, hb, dy, dz, r } = coords;
  const mm = (value: number) => value * MM * frame.scale;
  /** Kanat araçlarının yanal konumları (17 mm = ortalama kanatta alare). */
  const alarScale = alae ? alae.halfWidth / REFERENCE_ALAR_HALF_WIDTH_M : frame.scale;
  const am = (value: number) => value * MM * alarScale;
  /** Kanat lobülünün yüksekliği (subnasale'nin üstü): ölçülen alare, yoksa ortalama burundaki 5,5 mm. */
  const alareDy = alae ? alae.dy : mm(5.5);
  const ax = (i: number) => Math.abs(x[i]);
  /** Güvenlik zarfı: burun merkezinden ~5,5 cm ötesi hiçbir araçta kıpırdamaz. */
  const envelope = (i: number) => band(r[i], 0, mm(45), mm(12));
  const { axis, dorsalNormal: nd, baseNormal: nb } = frame;
  const fields: Partial<Record<ToolId, ToolField>> = {};
  const limits: Partial<Record<ToolId, ToolRange>> = {};
  const add = (id: ToolId, field: ToolField | null) => {
    if (field) fields[id] = field;
  };

  // --- Burun ucu: lobül tam, sırtın alt yarısı ve kolumella yumuşakça eşlik eder; dudak kıpırdamaz.
  const tip = (i: number, columellaEnd: number, dorsumFall = 0.5) =>
    band(sd[i], 0.86, Infinity, dorsumFall) *
    band(ax(i), 0, mm(6), mm(14)) *
    band(sb[i], -Infinity, columellaEnd, 1 - columellaEnd) *
    envelope(i);

  // Uç çıkıklığı: +Z (öne). Pronasale tam değer kadar gider.
  add('tip_projection', linearField(count, 1, MM, (i, v) => {
    v[2] = tip(i, 0.35);
  }));

  // Uç kalkıklığı: uç hizası ve altı subnasale çevresinde döner, üstündeki sırt ucu izler (tipRotationField).
  const tipHeight = frame.anchors.pronasale[1] - frame.anchors.subnasale[1];
  add('tip_rotation', tipRotationField(count, (i) => tip(i, 0.75, 0.6), (i) => dy[i] - tipHeight, mm(7), frame));

  // Uç genişliği: orta hatta göre yanal ölçekleme; ±5 mm'deki kubbeler değer/2 kadar gider.
  add('tip_width', linearField(count, 0.5, MM, (i, v) => {
    const w = band(sd[i], 0.84, Infinity, 0.3) * band(ax(i), 0, mm(7), mm(8)) * band(sb[i], -Infinity, 0.4, 0.4);
    v[0] = w * envelope(i) * softSign(x[i] / mm(5));
  }));

  // Kanat tabanı genişliği: kanadın yüze birleştiği yer (subnasale hizası, ~15 mm yanda), her taraf değer/2.
  add('alar_base_width', linearField(count, 0.5, MM, (i, v) => {
    const w = band(dy[i], -mm(2), mm(6), mm(6)) * band(ax(i), am(11), am(17), mm(8), mm(6)) * band(dz[i], -mm(10), mm(8), mm(6));
    v[0] = w * envelope(i) * Math.sign(x[i]);
  }));

  // Sırt genişliği: orta üçlüdeki yan duvarlar, her taraf değer/2. Kök (göz pınarı) ve uç kıpırdamaz.
  add('dorsum_width', linearField(count, 0.5, MM, (i, v) => {
    const w = band(sd[i], 0.2, 0.7, 0.15) * band(ax(i), 0, mm(10), mm(8)) * band(hd[i], -mm(10), Infinity, mm(6));
    v[0] = w * envelope(i) * softSign(x[i] / mm(6));
  }));

  // Burun kökü: nasion öne/arkaya (+Z). Yukarıda glabellaya, aşağıda sırtın ortasına doğru söner.
  add('radix', linearField(count, 1, MM, (i, v) => {
    v[2] =
      band(sd[i], -0.08, 0.08, 0.25, 0.3) * band(ax(i), 0, mm(4), mm(8)) * band(hd[i], -mm(4), Infinity, mm(8)) * envelope(i);
  }));

  // Burun uzunluğu: uç, sırt ekseni boyunca; kökten uca doğru artan ağırlık sırtı düzgünce uzatır.
  // Pronasale eksen üzerinde tam değer kadar gider: nasion→pronasale uzunluğu tam değer kadar değişir.
  add('nose_length', linearField(count, 1, MM, (i, v) => {
    const w =
      band(sd[i], 0.78, Infinity, 0.6) *
      band(ax(i), 0, mm(10), mm(12)) *
      band(sb[i], -Infinity, 0.3, 0.6) *
      band(hd[i], -mm(10), Infinity, mm(12)) *
      envelope(i);
    v[0] = w * axis[0];
    v[1] = w * axis[1];
    v[2] = w * axis[2];
  }));

  // Kolumella: uç–subnasale çizgisine dik, aşağı (+). Uç ve dudak birleşimi sabit kalır.
  add('columella', linearField(count, 1, MM, (i, v) => {
    const w =
      band(sb[i], 0.3, 0.65, 0.3, 0.35) * band(ax(i), 0, mm(3), mm(7)) * band(hb[i], -mm(3), Infinity, mm(7)) * envelope(i);
    v[0] = w * nb[0];
    v[1] = w * nb[1];
    v[2] = w * nb[2];
  }));

  // Kanat açıklığı: kanat lobülünün en dış kısmı dışa (+) ya da içe (−). Genişlik aracıdır: değer toplam
  // değişimdir, her kanat değer/2 (docs/conventions.md); kanatlar arası genişlik tam değer kadar değişir.
  // Pencere alare'de ortalanır: alare (ve kanadın yan duvarı) tam değer/2 kadar gider.
  add('alar_flare', linearField(count, 0.5, MM, (i, v) => {
    const w =
      band(dy[i], alareDy - mm(3.5), alareDy + mm(3.5), mm(5)) *
      band(ax(i), am(11), am(17), mm(8), mm(5)) *
      band(dz[i], -mm(4), mm(10), mm(6));
    v[0] = w * envelope(i) * Math.sign(x[i]);
  }));

  // Uç üstü: sırtın uca yakın kısmı, dışa (+ doldurur) ya da içe (− derinleştirir).
  add('supratip', linearField(count, 1, MM, (i, v) => {
    const w = band(sd[i], 0.74, 0.84, 0.12) * band(ax(i), 0, mm(3), mm(6)) * band(hd[i], -mm(4), Infinity, mm(5)) * envelope(i);
    v[0] = w * nd[0];
    v[1] = w * nd[1];
    v[2] = w * nd[2];
  }));

  const hump = humpField(coords, frame, envelope, mm);
  add('dorsal_hump', hump.field);
  if (hump.limit) limits.dorsal_hump = hump.limit;

  add('deviation', deviationField(coords, envelope, mm));

  return { fields, limits };
}

/**
 * Uç kalkıklığı (°). Uç hizası ve altı (lobül, kolumella, kanatlar) subnasale'den geçen yanal eksen etrafında
 * döner (Rodrigues; eksen −X, + = uç yukarı). Kolumella katı döndüğünden burun–dudak açısı tam değer kadar
 * değişir. Uç hizasının üstündeki sırt dönmez, ayağının (aynı derinlikte, uç hizasındaki noktanın) yer
 * değiştirmesini azalarak izler: subnasale'den yüksekteki noktalar döndürülseydi geriye savrulup uç üstünde
 * çentik açarlardı (ameliyatta da tripod döner, sırt yerinde kalır). Ucun kendi yer değiştirmesi izlenseydi,
 * subnasale'ye daha yakın olup daha az dönen lobül yanları ile üstlerindeki katman arasında doku sıkışırdı
 * (−15°'de üçgen alanı %5'e iner; başka bir araçla birlikte katlanır).
 */
function tipRotationField(
  count: number,
  outer: (i: number) => number,
  aboveTip: (i: number) => number,
  fall: number,
  frame: NoseFrame,
): ToolField | null {
  const indices: number[] = [];
  const rotating: number[] = [];
  const following: number[] = [];
  let peak = 0;
  for (let i = 0; i < count; i++) {
    const w = outer(i);
    if (w === 0) continue;
    const r = w * band(aboveTip(i), -Infinity, 0, fall);
    indices.push(i);
    rotating.push(r);
    following.push(w - r);
    if (w > peak) peak = w;
  }
  if (peak < MIN_PEAK) return null;
  const idx = Uint32Array.from(indices);
  const rotate = Float64Array.from(rotating, (w) => w / peak);
  const follow = Float64Array.from(following, (w) => w / peak);
  const [, sy, sz] = frame.anchors.subnasale;
  const ty = frame.anchors.pronasale[1] - sy;
  return {
    indices: idx,
    accumulate(value, source, out) {
      const angle = value * DEG;
      const fullC = Math.cos(angle);
      const fullS = Math.sin(angle);
      for (let k = 0; k < idx.length; k++) {
        const o = 3 * idx[k];
        const theta = angle * rotate[k];
        const c = Math.cos(theta);
        const s = Math.sin(theta);
        const y = source[o + 1] - sy;
        const z = source[o + 2] - sz;
        // Ayak: aynı derinlikte, uç hizasındaki nokta; tam dönmedeki yer değiştirmesi ağırlık kadar izlenir.
        const footDy = ty * fullC + z * fullS - ty;
        const footDz = z * fullC - ty * fullS - z;
        out[o + 1] += y * c + z * s - y + follow[k] * footDy;
        out[o + 2] += z * c - y * s - z + follow[k] * footDz;
      }
    },
  };
}

/**
 * Sırt kemeri.
 * − (azaltma): kemer, nasion–pronasale çizgisinin üstündeki kısmıyla orantılı küçülür. Değer kemer
 *   yüksekliğine ulaşınca sırt dümdüz olur ve daha aşağı inmez (PDF §6.3: kök–uç çizgisinin altına inmez).
 *   Bu yüzden azaltma sınırı = kemer yüksekliği; `limit` arayüze bildirilir.
 * + (artırma): sırtın ortasına (varsa mevcut kemerin tepesine) yumuşak bir tümsek eklenir.
 */
function humpField(
  coords: NoseCoords,
  frame: NoseFrame,
  envelope: (i: number) => number,
  mm: (value: number) => number,
): { field: ToolField | null; limit: ToolRange | null } {
  const { count, x, sd, hd } = coords;
  const nd = frame.dorsalNormal;
  const ax = (i: number) => Math.abs(x[i]);

  // Tam düzleşmede vertex başına yer değiştirme: maske × çizginin üstündeki yükseklik.
  const down = collect(count, (i, v) => {
    if (hd[i] <= 0) return;
    const d = band(sd[i], HUMP_SD_RANGE[0], HUMP_SD_RANGE[1], 0.12) * band(ax(i), 0, mm(6), mm(6)) * envelope(i) * hd[i];
    v[0] = -d * nd[0];
    v[1] = -d * nd[1];
    v[2] = -d * nd[2];
  });
  // Kemer yüksekliği (ölçekleyici ve sınır) ve tepe, ölçümün sırt şeridinde: geçiş bölgesindeki (sd 0,7-0,82, uç
  // üstü) daha yüksek bir yer ölçekleyiciyi büyütüp ölçülen farkı küçültmesin. Uç üstü dolgun burunda öyleydi: kemer
  // 1,05 mm ölçülürken sınır −1,5, −1,0 değer −0,66 mm fark veriyordu. Değer = kemer yüksekliğinde şerit dümdüz olur;
  // geçiş bölgesi en çok kendi (maskeli) yüksekliği kadar iner, çizginin altına inmez.
  let height = 0;
  let apex = -1;
  for (let i = 0; i < count; i++) {
    if (ax(i) > mm(HUMP_RIDGE_HALF_WIDTH_MM) || sd[i] < HUMP_SD_RANGE[0] || sd[i] > HUMP_SD_RANGE[1]) continue;
    const d = envelope(i) * hd[i];
    if (d > height) {
      height = d;
      apex = i;
    }
  }
  if (height < MIN_HUMP_M) apex = -1;

  const center = apex >= 0 ? Math.min(0.6, Math.max(0.3, sd[apex])) : 0.45;
  const up = collect(count, (i, v) => {
    const w =
      band(sd[i], center - 0.1, center + 0.1, 0.25) * band(ax(i), 0, mm(4), mm(7)) * band(hd[i], -mm(3), Infinity, mm(6)) * envelope(i);
    v[0] = w * nd[0];
    v[1] = w * nd[1];
    v[2] = w * nd[2];
  });
  const upOk = up.peak >= MIN_PEAK;
  const downOk = height >= MIN_HUMP_M;
  if (upOk) for (let k = 0; k < up.vectors.length; k++) up.vectors[k] *= MM / up.peak;
  if (!upOk && !downOk) return { field: null, limit: null };

  const tool = TOOLS.dorsal_hump;
  const heightMm = height / MM;
  const limit =
    heightMm < -tool.min || !upOk
      ? { min: downOk ? 0 - Math.floor(heightMm * 10) / 10 : 0, max: upOk ? tool.max : 0 } // 0 − x: −0 olmasın
      : null;
  return {
    limit,
    field: {
      indices: unionIndices(upOk ? up.indices : new Uint32Array(), downOk ? down.indices : new Uint32Array()),
      accumulate(value, _source, out) {
        if (value > 0 && upOk) addScaled(up, value, out);
        else if (value < 0 && downOk) addScaled(down, Math.min((-value * MM) / height, 1), out);
      },
    },
  };
}

/**
 * Eğrilik düzeltme (%): sırt çizgisinin (her seviyedeki en yüksek nokta) orta düzlemden sapması ölçülür;
 * vertex'ler bu sapmanın değer/100'ü kadar orta hatta çekilir. %100'de sırt orta düzleme oturur.
 * Kök ve dudak sabit; simetrik değildir (tek asimetrik araç).
 */
function deviationField(
  coords: NoseCoords,
  envelope: (i: number) => number,
  mm: (value: number) => number,
): ToolField | null {
  const { count, x, sd, hd, sb } = coords;
  const BINS = 20;
  const FROM = 0.05;
  const TO = 1;
  const binOf = (s: number) => Math.min(BINS - 1, Math.max(0, Math.floor(((s - FROM) / (TO - FROM)) * BINS)));
  const near = (i: number) => Math.abs(x[i]) <= mm(10) && sd[i] >= FROM && sd[i] <= TO && hd[i] >= -mm(8);

  const top = new Float64Array(BINS).fill(-Infinity);
  for (let i = 0; i < count; i++) if (near(i) && hd[i] > top[binOf(sd[i])]) top[binOf(sd[i])] = hd[i];
  const sum = new Float64Array(BINS);
  const hits = new Float64Array(BINS);
  for (let i = 0; i < count; i++) {
    if (!near(i)) continue;
    const b = binOf(sd[i]);
    if (hd[i] < top[b] - 0.5 * MM) continue;
    sum[b] += x[i];
    hits[b] += 1;
  }
  const known = Array.from(hits, (h, b) => (h > 0 ? b : -1)).filter((b) => b >= 0);
  if (known.length === 0) return null;
  const mean = (b: number) => sum[b] / hits[b];
  const raw = Array.from({ length: BINS }, (_, b) => {
    if (hits[b] > 0) return mean(b);
    // Boş dilim: en yakın dolu dilimlerin arasından doğrusal.
    const lower = known.filter((k) => k < b).pop();
    const upper = known.find((k) => k > b);
    if (lower !== undefined && upper !== undefined) {
      const t = (b - lower) / (upper - lower);
      return (1 - t) * mean(lower) + t * mean(upper);
    }
    return mean(lower ?? upper ?? known[0]);
  });
  const profile = raw.map((c, b) => (raw[Math.max(0, b - 1)] + 2 * c + raw[Math.min(BINS - 1, b + 1)]) / 4);
  const offsetAt = (s: number) => {
    const f = ((s - FROM) / (TO - FROM)) * BINS - 0.5;
    if (f <= 0) return profile[0];
    if (f >= BINS - 1) return profile[BINS - 1];
    const b = Math.floor(f);
    return profile[b] + (profile[b + 1] - profile[b]) * (f - b);
  };

  const sparse = collect(count, (i, v) => {
    const w =
      band(sd[i], 0.25, Infinity, 0.2) *
      band(Math.abs(x[i]), 0, mm(12), mm(8)) *
      band(sb[i], -Infinity, 0.7, 0.3) *
      band(hd[i], -mm(14), Infinity, mm(6)) *
      envelope(i);
    v[0] = -w * offsetAt(sd[i]);
  });
  if (sparse.peak < 0.05 * MM) return null; // sapma yok
  return { indices: sparse.indices, accumulate: (value, _source, out) => addScaled(sparse, value / 100, out) };
}
