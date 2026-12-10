"""Ayrıntı dengeleme: fotoğraflar arasındaki netlik farkı dokuda yan yana bir fark olarak kalmasın. Sahip: Eren.

Neden (10 Aralık, Faz 1 puan kartı): iki puanlayıcı da dokunun sağ ve sol yanı arasında fark gördü (A2 2,5). Ölçü:
dokunun sol yarısında ince ayrıntı sağdakinin ~0,6'sı. Sebep çekim: `left45` fotoğrafı `right45`'ten yumuşak ve her
yanağın ince ayrıntısı o yanın 45° fotoğrafından gelir (çok bantlı harmanlamada baskınlık). İyi çekim her zaman
yakalanamaz; dengeleme sıradan bir çekimde de çalışmalı.

Yöntem:
- Ön fotoğraf referanstır: iki yanı aynı açıdan görür. Her fotoğraf için ön fotoğrafla yüzeyi benzer açıdan
  gördükleri texel'ler seçilir: ikisinin de baskınlık öncesi ağırlığı > DETAIL_MIN_WEIGHT ve oranları
  DETAIL_MATCH_RATIO içinde (ağırlık ≈ (n·v)⁴: n·v farkı ~%9'dan az), ön kilit dışında. Aynı ten aynı açıdan
  görüldüğü için iki fotoğraf arasındaki bant enerjisi farkı netlik farkıdır.
- Görünümün parlaklık haritası (push-pull) Laplacian piramidine ayrılır. En ince DETAIL_LEVELS bantta |bant|
  medyanlarının oranı görünümün göreli netliğidir (ön = 1). Görünümün kapsama kenarına ya da UV adasının kenarına
  DETAIL_EDGE_TEXELS'ten yakın texel'ler ölçüye girmez: orada bant push-pull dolgusunu da görür.
- Her bantta hedef en net fotoğrafın düzeyi: yumuşak fotoğrafın o bandı en çok DETAIL_GAIN_MAX kat yükseltilir.
  Hiçbir görünüm zayıflatılmaz. DETAIL_MIN_GAIN'den küçük kazanç ölçü gürültüsü sayılır (1). Video kareleri ve
  eşleşik texel'i yetmeyen görünümler 1.
- Kaba bantlar dengelenmez: oradaki fark netlik değil ışık ve gölge. Set A'da (10 Aralık) 45° / ön oranı ince
  bantlarda sol 0,83 / 0,86, sağ 1,17 / 1,06; kaba bantlarda iki yanda da 0,77–0,94.

Set B bu adıma girmez. Hata olursa çağıran dengelemeden vazgeçer; harmanlama eskisi gibi sürer.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from app.pipeline.texture.projection import Camera

log = logging.getLogger(__name__)

DETAIL_LEVELS = 2  # dengelenen en ince bant sayısı (4096'lık atlasta yüzde ~0,1 ve ~0,2 mm)
DETAIL_GAIN_MAX = 1.5
# Bundan küçük kazanç ölçü gürültüsü sayılır: aynı netlik farklı ten bölgelerinde birkaç yüzde oynar
DETAIL_MIN_GAIN = 1.05
DETAIL_MIN_WEIGHT = 0.2  # eşleşik texel'de iki görünümün de ağırlığı (≈ (n·v)⁴; n·v ≳ 0,67)
DETAIL_MATCH_RATIO = 1.43  # ağırlık oranı 1/1,43–1,43
DETAIL_MIN_TEXELS = 2000
DETAIL_MIN_TEXEL_FRAC = 0.002  # eşleşik texel en az texel'lerin bu kadarı (4096'da ~20 bin)
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def edge_texels(levels: int) -> int:
    """En ince `levels` bandın piramitte etkilendiği yarıçap (texel): kenara bundan yakın texel ölçülmez."""
    return 3 * 2**levels


ColorsOf = Callable[[int, np.ndarray], np.ndarray]


def detail_gains(
    texel_index: np.ndarray,
    size: int,
    views: Sequence[tuple[Camera, np.ndarray]],
    weights: Sequence[np.ndarray],
    colors_of: ColorsOf,
    lock: np.ndarray | None,
    n_levels: int,
) -> list[np.ndarray] | None:
    """Görünüm başına (DETAIL_LEVELS,) bant kazancı; ön fotoğraf yoksa ya da hiçbir fotoğrafın eşleşik texel'i
    yetmiyorsa None. weights: baskınlık öncesi ağırlıklar (views ile aynı sırada); colors_of: blend_views'inki."""
    names = [cam.view for cam, _ in views]
    levels = min(DETAIL_LEVELS, n_levels)
    if "front" not in names or levels <= 0:
        return None
    front = names.index("front")
    m = len(texel_index)
    min_texels = max(DETAIL_MIN_TEXELS, int(DETAIL_MIN_TEXEL_FRAC * m))
    free = np.ones(m, bool) if lock is None else np.asarray(lock) < 0.01
    wf = weights[front]
    matched: dict[int, np.ndarray] = {}
    for i, name in enumerate(names):
        if i == front or name.startswith("video_"):
            continue
        wi = weights[i]
        sel = (
            free
            & (wf > DETAIL_MIN_WEIGHT)
            & (wi > DETAIL_MIN_WEIGHT)
            & (wi < wf * DETAIL_MATCH_RATIO)
            & (wf < wi * DETAIL_MATCH_RATIO)
        )
        if int(sel.sum()) >= min_texels:
            matched[i] = sel
    if not matched:
        return None
    radius = edge_texels(levels)
    interior = {i: _interior(texel_index, size, weights[i] > 0, radius) for i in (front, *matched)}
    matched = {i: sel & interior[i] & interior[front] for i, sel in matched.items()}
    matched = {i: sel for i, sel in matched.items() if int(sel.sum()) >= min_texels}
    if not matched:
        return None
    bands: dict[int, list[np.ndarray]] = {}
    for i in (front, *matched):
        seen = weights[i] > 0
        luma = np.zeros(m, np.float32)
        luma[seen] = np.asarray(colors_of(i, seen), np.float32) @ LUMA
        bands[i] = band_magnitudes(texel_index, size, luma, seen, levels)
    rel = {front: np.ones(levels)}
    for i, sel in matched.items():
        rel[i] = np.array(
            [
                float(np.median(bands[i][lvl][sel])) / max(float(np.median(bands[front][lvl][sel])), 1e-6)
                for lvl in range(levels)
            ]
        )
    target = np.max(np.stack(list(rel.values())), axis=0)
    gains = [np.ones(levels, np.float32) for _ in names]
    for i, r in rel.items():
        g = np.clip(target / np.maximum(r, 1e-6), 1.0, DETAIL_GAIN_MAX)
        gains[i] = np.where(g < DETAIL_MIN_GAIN, 1.0, g).astype(np.float32)
    log.info(
        "ayrıntı dengeleme (en ince %d bant, ön = 1): netlik %s → kazanç %s",
        levels,
        {names[i]: [round(float(x), 2) for x in r] for i, r in rel.items()},
        {names[i]: [round(float(x), 2) for x in gains[i]] for i in rel},
    )
    return gains


def _interior(texel_index: np.ndarray, size: int, seen: np.ndarray, radius: int) -> np.ndarray:
    """(M,) bool: texel'in UV'deki radius çevresinin tamamı görünümün gördüğü texel'lerden."""
    import cv2

    seen_map = np.zeros(size * size, np.uint8)
    seen_map[texel_index[seen]] = 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1, 2 * radius + 1))
    return cv2.erode(seen_map.reshape(size, size), kernel).reshape(-1)[texel_index] > 0


def band_magnitudes(
    texel_index: np.ndarray, size: int, luma: np.ndarray, known: np.ndarray, levels: int
) -> list[np.ndarray]:
    """Texel başına |Laplacian bandı| (parlaklık), en ince `levels` seviye. Bilinmeyen texel'ler push-pull ile
    dolar (piramit kapsama kenarında sıçrama görmesin). CUDA varsa GPU'da; olmazsa CPU'da."""
    from app.pipeline.texture.gpu import texture_device

    device = texture_device()
    if device is not None:
        try:
            from app.pipeline.texture.multiband_gpu import band_magnitudes_torch

            return band_magnitudes_torch(texel_index, size, luma, known, levels, device)
        except Exception:  # GPU belleği, sürücü: aynı ölçü CPU'da
            log.warning("ayrıntı ölçüsü GPU'da yapılamadı; CPU'da yeniden", exc_info=True)
    return _band_magnitudes_cpu(texel_index, size, luma, known, levels)


def _band_magnitudes_cpu(
    texel_index: np.ndarray, size: int, luma: np.ndarray, known: np.ndarray, levels: int
) -> list[np.ndarray]:
    import cv2

    from app.pipeline.texture.multiband import _push_pull

    vals = np.zeros(size * size, np.float32)
    vals[texel_index[known]] = luma[known]
    kn = np.zeros(size * size, bool)
    kn[texel_index[known]] = True
    g = _push_pull(vals.reshape(size, size), kn.reshape(size, size))
    r, c = texel_index // size, texel_index % size
    out = []
    for lvl in range(levels):
        g_next = cv2.pyrDown(g)
        band = g - cv2.pyrUp(g_next, dstsize=(g.shape[1], g.shape[0]))
        out.append(
            np.abs(band[np.minimum(r >> lvl, band.shape[0] - 1), np.minimum(c >> lvl, band.shape[1] - 1)])
        )
        g = g_next
    return out
