"""Mesh kusurları (§2.2 A5): ters üçgen, delik, sivri çıkıntı. Sahip: Eren.

Kusur, FLAME'in kendisinin üretemeyeceği yerel bozulmadır. Modelin vertex'lerine FLAME yeniden oturtulur
(300 şekil + 100 ifade, çene ve boyun pozu, benzerlik dönüşümü; torch LBFGS, CPU, tek iş parçacığı). Kusurlar
model ile bu referans arasındaki farkta aranır:

- ters üçgen: normali referanstaki aynı yüzün normaline ters bakan ve köşesinde yerel pürüz (> 0,5 mm) olan yüz
  (katlanma);
- sivri çıkıntı: yerel pürüzü 1 mm'yi aşan vertex (tek vertex'lik iğne ya da çukur);
- delik: FLAME topolojisine göre fazladan sınır döngüsü.

Yerel pürüz, vertex'in farkının komşularınınkinden doğrusal tahminden sapmasıdır (scan.hair.linear_deviation). Komşu
ortalamasından sapma (şemsiye Laplace'ı) düzgün gerilmeyi de pürüz sayıyordu: kulağın 2 mm'lik üçgenlerinden derinin
15 mm'lik üçgenlerine geçişte 0,65 mm'lik sapmayı 1,3 mm gösteriyordu.

Referans iki tanedir ve kusur ikisine göre de kusur olmalıdır: konumu en yakın FLAME kafası (flame_reference) ile yerel
biçimi en yakın FLAME kafası (local_reference). İlki tek başına yetmiyordu: kulak taramadan yerine getirilince (FLAME'in
şekil uzayı bunu veremez) kulağa uymak için bütün kafada dalgalanıyor, düzgün kaymış ensede sivri sayıyordu. Doğru cevabı
bilinen sınavda (gerçek FLAME kafası + düzgün kayma, kendi pürüzü en çok 0,8 mm) ilki kafa başına 8–14 sahte sivri verdi,
ikisi birlikte 0.

Şablonla doğrudan kıyas yetmiyordu: kulak, göz kapağı ve dudak kıvrımları meşru şekil değişiminde de dönüyor;
doğrusal şekil uzayı da çene pozunu (LBS) açıklayamıyor. Komşu normalleriyle yerel kıyas da kıvrımlarda 0,3 mm'lik
artıkla dönüyordu. Sentetik denetim (tests/test_eval_likeness.py): rastgele FLAME (σ = 2, ifade, çene) 0 kusur;
tek vertex'te 1,5 mm sapma 1 sivri çıkıntı, 0,7 mm 0; komşu halkasını aşan vertex katlanma verir.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from app.eval.metrics import boundary_loops, umeyama

SPIKE_M = 0.001  # yerel pürüz bundan büyükse sivri çıkıntı (m)
FLIP_ROUGH_M = 0.0005  # ters yüzün en az bir köşesinde yerel pürüz bundan büyük olmalı (m)
DEGENERATE_AREA_M2 = 1e-12
REFIT_ITERS = 400
LOCAL_ROUNDS = 6
LOCAL_ROBUST_MM = 0.3  # pürüzü bunu aşan yerin ağırlığı düşer: gerçek kusur referansı kendine çekmesin
LOCAL_PRIOR_MM2 = 0.04  # katsayılara (standart sapma biriminde) önsel: 0,2 mm'lik pürüz gürültüsünün karesi


@lru_cache(maxsize=1)
def _flame_layer() -> Any:  # FlameModel; torch fonksiyon içinde içe aktarılır
    from app.pipeline.flame.model import FlameModel

    return FlameModel(n_shape=300, n_expr=100, device="cpu")


@lru_cache(maxsize=1)
def _shape_basis() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(şablon (V, 3), şekil+ifade tabanı (3V, 400), sözde tersi, sütun başına RMS vertex etkisi (m))."""
    from app.pipeline.flame.model import load_flame_data

    data = load_flame_data()
    template = data.v_template.astype(np.float64)
    basis = data.shapedirs.reshape(-1, data.shapedirs.shape[2]).astype(np.float64)
    rms = np.linalg.norm(basis, axis=0) / np.sqrt(len(template))
    return template, basis, np.linalg.pinv(basis), np.maximum(rms, 1e-9)


def _linear_shape_init(vertices: np.ndarray, rounds: int = 3) -> np.ndarray:
    """Sıfır pozda şekil+ifade katsayıları: doğrusallaştırılmış benzerlik (ölçek, dönme, öteleme) ile ortak en
    küçük kareler. Şekil uzayı Schur tümleyeniyle dışarıda tutulur; her tur 7 sütunluk bir problemdir."""
    template, basis, pinv, _ = _shape_basis()
    a = vertices - vertices.mean(axis=0) + template.mean(axis=0)
    n = len(a)
    for _ in range(rounds):
        c = a - a.mean(axis=0)
        gens = [c.ravel()] + [np.cross(axis, c).ravel() for axis in np.eye(3)]
        gens += [np.tile(axis, n) for axis in np.eye(3)]
        e = np.stack(gens, axis=1)
        y = (a - template).ravel()
        e_perp, y_perp = e - basis @ (pinv @ e), y - basis @ (pinv @ y)
        a = a - (e @ np.linalg.lstsq(e_perp, y_perp, rcond=None)[0]).reshape(-1, 3)
    return pinv @ (a - template).ravel()


def flame_reference(
    vertices: np.ndarray, iters: int = REFIT_ITERS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Modelin vertex'lerine oturtulmuş FLAME (modelin çerçevesinde, (V, 3) float64), şekil ve ifade katsayıları ((400,),
    standart sapma biriminde) ve katsayı başına vertex kayması (V, 3, 400). Belirlenimci.

    Başlangıç sıfır pozda doğrusal çözümdür; LBFGS ardından çene/boyun pozunu ve benzerliği birlikte inceltir.
    Parametreler ön koşulludur: bir birim, vertex'leri RMS ~1 mm oynatır."""
    import torch

    layer = _flame_layer()
    template, basis, _, rms = _shape_basis()
    coef = _linear_shape_init(vertices)
    s0, r0, t0 = umeyama(template + (basis @ coef).reshape(-1, 3), vertices)

    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # toplama sırası sabit: iki çalıştırma aynı sayıyı verir
    try:
        f32 = torch.float32
        n_shape, n_expr = layer.n_shape, layer.n_expr
        pre = 1e-3 / rms
        pre_shape = torch.tensor(pre[:n_shape], dtype=f32)
        pre_expr = torch.tensor(pre[300 : 300 + n_expr], dtype=f32)
        shape = torch.tensor(coef[:n_shape] / pre[:n_shape], dtype=f32).reshape(1, -1).requires_grad_(True)
        expr = (
            torch.tensor(coef[300 : 300 + n_expr] / pre[300 : 300 + n_expr], dtype=f32)
            .reshape(1, -1)
            .requires_grad_(True)
        )
        jaw = torch.zeros((1, 3), dtype=f32, requires_grad=True)
        neck = torch.zeros((1, 3), dtype=f32, requires_grad=True)
        rot = torch.zeros(3, dtype=f32, requires_grad=True)
        shift_mm = torch.zeros(3, dtype=f32, requires_grad=True)
        log_s = torch.zeros(1, dtype=f32, requires_grad=True)
        base_r, base_t = torch.tensor(r0, dtype=f32), torch.tensor(t0, dtype=f32)
        target = torch.tensor(vertices, dtype=f32)

        def place(coef: torch.Tensor) -> torch.Tensor:  # (B, 400) katsayı → (B, V, 3), modelin çerçevesi
            pose = [p.expand(len(coef), 3) for p in (jaw, neck)]
            v, _ = layer(
                shape_params=coef[:, :n_shape], expr_params=coef[:, n_shape:], jaw_pose=pose[0], neck_pose=pose[1]
            )
            z = torch.zeros((), dtype=f32)
            skew = torch.stack(
                [
                    torch.stack([z, -rot[2], rot[1]]),
                    torch.stack([rot[2], z, -rot[0]]),
                    torch.stack([-rot[1], rot[0], z]),
                ]
            )
            r = torch.linalg.matrix_exp(skew) @ base_r
            return (s0 * torch.exp(log_s)) * v @ r.T + base_t + shift_mm * 1e-3

        def coefs() -> torch.Tensor:
            return torch.cat([shape * pre_shape, expr * pre_expr], dim=1)

        opt = torch.optim.LBFGS(
            [shape, expr, jaw, neck, rot, shift_mm, log_s], lr=1.0, max_iter=iters, history_size=50,
            line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-15,
        )  # fmt: skip

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = ((place(coefs())[0] - target) * 1000.0).pow(2).mean()  # mm²
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            c, delta = coefs(), 5.0  # poz sabitken katsayılarda doğrusal: adımın boyu yalnız yuvarlama için
            head = place(c)
            modes = ((place(c + delta * torch.eye(c.shape[1])) - head) / delta).permute(1, 2, 0)
            return tuple(x.numpy().astype(np.float64) for x in (head[0], c[0], modes))
    finally:
        torch.set_num_threads(threads)


def local_reference(
    vertices: np.ndarray, faces: np.ndarray, head: np.ndarray, coef: np.ndarray, modes: np.ndarray
) -> np.ndarray:
    """Yerel biçimi modele en yakın FLAME kafası (V, 3): farkın yerel pürüzü en küçük; konum farkı sayılmaz. head, coef,
    modes: flame_reference'in sonucu (poz ondan)."""
    from app.pipeline.scan.hair import linear_deviation

    rough = linear_deviation(head, faces)
    a = (rough @ modes.reshape(len(head), -1)).reshape(-1, len(coef)) * 1000.0
    b = (rough @ (vertices - head)).ravel() * 1000.0
    step = np.zeros(len(coef))
    for _ in range(LOCAL_ROUNDS):
        left = np.linalg.norm((b - a @ step).reshape(-1, 3), axis=1)
        w = np.repeat(1.0 / (1.0 + (left / LOCAL_ROBUST_MM) ** 2), 3)
        lhs = a.T @ (a * w[:, None]) + LOCAL_PRIOR_MM2 * np.eye(len(coef))
        step = np.linalg.solve(lhs, a.T @ (b * w) - LOCAL_PRIOR_MM2 * coef)
    return head + modes @ step


def mesh_defects(
    vertices: np.ndarray,
    faces: np.ndarray,
    flame_faces: np.ndarray,
    region_labels: np.ndarray | None = None,
    region_names: tuple[str, ...] = (),
) -> dict[str, Any]:
    """FLAME topolojili modelde kusur sayıları. faces: modelin yüzleri (FLAME vertex indeksleriyle),
    flame_faces: tam FLAME topolojisi (delik karşılaştırması için)."""
    from app.pipeline.scan.hair import linear_deviation

    faces = np.asarray(faces, np.int64)
    finite = np.isfinite(vertices).all(axis=1)
    used = np.unique(faces)
    non_finite = int((~finite[used]).sum())
    v = vertices.copy()
    if non_finite:  # bozuk vertex sayılır, ölçüm için komşu ortalamasıyla doldurulur
        v[~finite] = np.nanmean(vertices[finite], axis=0)
    n = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    degenerate = np.linalg.norm(n, axis=1) / 2 < DEGENERATE_AREA_M2
    flipped, spikes = ~degenerate, np.isin(np.arange(len(v)), used)
    ref, coef, modes = flame_reference(v)
    residual = float(np.abs(v - ref)[used].max())
    for local in (False, True):
        if local:
            if not (flipped.any() or spikes.any()):  # ilkinde kusur yok: ikisinde birden olamaz
                break
            ref = local_reference(v, faces, ref, coef, modes)
        n_ref = np.cross(ref[faces[:, 1]] - ref[faces[:, 0]], ref[faces[:, 2]] - ref[faces[:, 0]])
        rough = np.linalg.norm(linear_deviation(ref, faces) @ (v - ref), axis=1)
        # Gerçek katlanma yerel pürüz bırakır; referansın düzgün artığında dönen kıvrım yüzleri sayılmaz
        flipped &= (np.einsum("ij,ij->i", n, n_ref) < 0) & (rough[faces] > FLIP_ROUGH_M).any(axis=1)
        spikes &= rough > SPIKE_M
    holes = max(0, boundary_loops(faces) - boundary_loops(np.asarray(flame_faces, np.int64)))
    return {
        "flipped_faces": int(flipped.sum()),
        "holes": int(holes),
        "spikes": int(spikes.sum()),
        "degenerate_faces": int(degenerate.sum()),
        "non_finite_vertices": non_finite,
        "flame_residual_max_mm": round(residual * 1000.0, 2),
        **_by_region(spikes, region_labels, region_names),
    }


def _by_region(spikes: np.ndarray, labels: np.ndarray | None, names: tuple[str, ...]) -> dict[str, Any]:
    """Sivri çıkıntıların bölgelere dağılımı (yalnız sayım); bölge dışı "diger"."""
    if labels is None or not names:
        return {}
    counts = {name: int((spikes & (labels == i)).sum()) for i, name in enumerate(names)}
    counts["diger"] = int((spikes & (labels < 0)).sum())
    return {"spikes_by_region": {k: v for k, v in counts.items() if v}}
