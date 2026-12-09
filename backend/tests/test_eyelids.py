"""Göz kapağı açıklığı (fitting/eyelids.py, Faz 1.1). Yüz verisi KULLANMAZ: FLAME şablonu ve sentetik kameralar."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import get_settings
from app.pipeline.fitting import eyelids
from app.pipeline.flame.embedding import is_oblique_observation, load_mp_flame_embedding
from app.pipeline.flame.model import _find_flame_pkl, load_flame_data
from app.pipeline.landmarks import FaceObservation

HAS_FLAME = _find_flame_pkl(get_settings().assets_dir / "flame") is not None
needs_flame = pytest.mark.skipif(not HAS_FLAME, reason="FLAME .pkl yok (assets/flame/, kayıtlı indirme)")


def _camera(view: str, yaw_deg: float) -> dict:
    """Başa 0,5 m'den bakan kamera; yaw + = kamera kişinin sağında (−X)."""
    a = math.radians(yaw_deg)
    to_cam = np.array([[math.cos(a), 0.0, -math.sin(a)], [0.0, 1.0, 0.0], [math.sin(a), 0.0, math.cos(a)]])
    r = np.diag([1.0, -1.0, -1.0]) @ to_cam.T  # görüntüde y aşağı, kamera başa bakar
    k = [[3000.0, 0.0, 1000.0], [0.0, 3000.0, 1500.0], [0.0, 0.0, 1.0]]
    return {"view": view, "K": k, "R": r.tolist(), "t": [0.0, 0.0, 0.5], "width": 2000, "height": 3000}


def _pixels(cam: dict, pts: np.ndarray) -> np.ndarray:
    xc = pts @ np.asarray(cam["R"]).T + np.asarray(cam["t"])
    k = np.asarray(cam["K"])
    return np.stack(
        [k[0, 0] * xc[:, 0] / xc[:, 2] + k[0, 2], k[1, 1] * xc[:, 1] / xc[:, 2] + k[1, 2]], axis=1
    )


@needs_flame
def test_kapak_modlari_yalniz_kapagi_oynatir() -> None:
    data = load_flame_data()
    faces = np.asarray(data.faces)
    emb = load_mp_flame_embedding()
    pos = {int(m): i for i, m in enumerate(emb.mp_indices)}
    modes = eyelids.lid_modes()
    for e, eye in enumerate(eyelids.EYES):
        upper, lower, _, corners = eyelids.LID_MP[eye]
        other = [m for group in eyelids.LID_MP[eyelids.EYES[1 - e]] for m in group]
        mask = eyelids.lid_mask(data.v_template, data.j_regressor, eye)
        for kind, (moving, sign) in enumerate(((upper, -1.0), (lower, 1.0))):
            mode = modes[e, kind]
            shift = 1000.0 * emb.evaluate_numpy(mode, faces)  # mm / mm
            assert np.mean([shift[pos[m], 1] for m in moving]) == pytest.approx(
                sign
            )  # orta noktalar tam 1 mm
            # Köşeler kemiğe bağlı. Gömme v4'te köşeler kapakların birleştiği gerçek göz köşesinde (eskiden kapak
            # derisindeydi, < 0,1): kapak 1 mm oynayınca en çok ~0,25 mm kıpırdıyor. Köşe ağırlığını 30'a çıkarmak
            # bunu 0,06'ya indiriyor ama alt kapak modunda bir vertex 2,3 mm oynuyor (9 Aralık).
            assert max(np.linalg.norm(shift[pos[m]]) for m in corners) < 0.3
            assert max(np.linalg.norm(shift[pos[m]]) for m in other) < 0.01
            assert not mode[eyelids.EYEBALL_FIRST_VERTEX :].any()  # göz küresi oynamaz
            assert not mode[mask == 0].any()  # göz çevresinin dışı oynamaz
            assert 1000.0 * np.linalg.norm(mode, axis=1).max() < 1.6


@needs_flame
def test_kapak_inisi_sentetik_sahnede_geri_bulunur() -> None:
    data = load_flame_data()
    faces = np.asarray(data.faces)
    verts = data.v_template.astype(np.float64)
    modes = eyelids.lid_modes()
    truth = {"right": (2.0, 0.5), "left": (1.5, -0.3)}  # (üst iner, alt çıkar), mm
    shown = verts.copy()
    for e, eye in enumerate(eyelids.EYES):
        shown += truth[eye][0] * modes[e, 0] + truth[eye][1] * modes[e, 1]

    emb0 = load_mp_flame_embedding()
    cameras, observations = [], {}
    for slot, yaw in (("front", 0.0), ("right45", 35.0), ("left45", -35.0), ("right90", 80.0)):
        cam = _camera(slot, yaw)
        obs = FaceObservation(
            landmarks_px=np.full((478, 2), np.nan, dtype=np.float32),
            landmarks_3d=np.zeros((478, 3), dtype=np.float32),
            yaw=yaw,
        )
        emb = emb0.for_view(is_oblique_observation(obs))
        obs.landmarks_px[emb.mp_indices] = _pixels(cam, emb.evaluate_numpy(shown, faces))
        cameras.append(cam)
        observations[slot] = obs
    observations["left90"] = None  # gözlemsiz görünüm atlanır
    fit = SimpleNamespace(
        vertices=verts.astype(np.float32),
        faces=faces,
        cameras=cameras,
        scale_factor=1.0,
        frame_rotation=np.eye(3),
        used_template=False,
    )

    result = eyelids.fit_eyelids(fit, observations)

    assert result is not None
    assert result.views == ["front", "right45", "left45"]  # 80°'de kapak noktaları kullanılmaz
    for eye in eyelids.EYES:
        assert result.amounts_mm[eye] == pytest.approx(truth[eye], abs=0.1)
    assert result.residual_before_mm > 0.5 and result.residual_after_mm < 0.05
    expected = shown.copy()
    eyelids.keep_outside_eyeballs(verts, expected)
    head = slice(0, eyelids.EYEBALL_FIRST_VERTEX)
    assert np.abs(result.vertices[head] - expected[head]).max() < 2e-4  # ±0,1 mm genlik hatası


@needs_flame
def test_kureye_giren_kapak_vertexi_disari_itilir() -> None:
    before = load_flame_data().v_template.astype(np.float64)
    center, radius = eyelids.eyeball_sphere(before, "right")
    gap = np.linalg.norm(before[: eyelids.EYEBALL_FIRST_VERTEX] - center, axis=1) - radius
    outside = int(np.argmin(np.abs(gap - 0.0005)))  # küreden ~0,5 mm dışarıda
    inside = int(np.argmin(np.abs(gap + 0.0005)))  # ~0,5 mm içeride (kapak iç kenarı)
    after = before.copy()
    for j in (outside, inside):  # ikisi de 1 mm daha içeri iner
        rel = before[j] - center
        after[j] = center + rel * (np.linalg.norm(rel) - 0.001) / np.linalg.norm(rel)
    after[0] += 0.001  # gözden uzak bir vertex oynar ama küreye girmez

    assert eyelids.keep_outside_eyeballs(before, after) == 2
    assert np.linalg.norm(after[outside] - center) == pytest.approx(radius, abs=1e-6)  # yüzeye
    assert np.linalg.norm(after[inside] - center) == pytest.approx(
        radius + gap[inside], abs=1e-6
    )  # eski derinliğe
    assert after[0] == pytest.approx(before[0] + 0.001)


def test_kapak_oturtmasi_sablonda_ya_da_gozlemsiz_calismaz() -> None:
    fit = SimpleNamespace(frame_rotation=np.eye(3), used_template=False)
    assert (
        eyelids.fit_eyelids(SimpleNamespace(frame_rotation=None, used_template=False), {"front": object()})
        is None
    )
    assert (
        eyelids.fit_eyelids(
            SimpleNamespace(frame_rotation=np.eye(3), used_template=True), {"front": object()}
        )
        is None
    )
    assert eyelids.fit_eyelids(fit, {}) is None
    assert eyelids.fit_eyelids(fit, None) is None


@needs_flame
def test_goz_bolgesi_agirligi_kureyi_tasir_orta_hatti_tutar() -> None:
    data = load_flame_data()
    verts = data.v_template.astype(np.float64)
    modes = eyelids.eye_shift_modes(verts, np.asarray(data.faces), data.j_regressor)
    joints = np.asarray(data.j_regressor) @ verts
    mid_x = 0.5 * (joints[3, 0] + joints[4, 0])
    head = np.arange(len(verts)) < eyelids.EYEBALL_FIRST_VERTEX
    midline = head & (np.abs(verts[:, 0] - mid_x) < 5e-4)
    for e, eye in enumerate(eyelids.EYES):
        other = eyelids.EYEBALL_VERTICES[eyelids.EYES[1 - e]]
        x_mode = 1000.0 * modes[e, 0, :, 0]  # mm / mm
        assert np.allclose(x_mode[eyelids.EYEBALL_VERTICES[eye]], 1.0)  # küre katı taşınır
        assert np.allclose(x_mode[other], 0.0)
        assert np.abs(x_mode[midline]).max() < 1e-3  # burun sırtı orta hattı yerinde
        assert np.allclose(modes[e, :, :, 2], 0.0)  # yalnız yüz düzleminde


@needs_flame
def test_goz_bolgesi_kaymasi_sentetik_sahnede_geri_bulunur() -> None:
    data = load_flame_data()
    faces = np.asarray(data.faces)
    verts = data.v_template.astype(np.float64)
    lid = eyelids.lid_modes()
    shift = eyelids.eye_shift_modes(verts, faces, data.j_regressor)
    # sağ göz (−X) içe = +x, sol göz içe = −x; aşağı ve zıt dönme (kantal eğim); kapaklar biraz oynar
    truth = {"right": (1.0, 0.2, 1.5, -0.8, -2.0), "left": (0.5, -0.2, -1.5, -0.8, 2.0)}
    shown = verts.copy()
    for e, eye in enumerate(eyelids.EYES):
        t = truth[eye]
        shown += t[0] * lid[e, 0] + t[1] * lid[e, 1]
        shown += t[2] * shift[e, 0] + t[3] * shift[e, 1] + t[4] * shift[e, 2]

    emb0 = load_mp_flame_embedding()
    cameras, observations = [], {}
    for slot, yaw in (("front", 0.0), ("right45", 35.0), ("left45", -35.0)):
        cam = _camera(slot, yaw)
        obs = FaceObservation(
            landmarks_px=np.full((478, 2), np.nan, dtype=np.float32),
            landmarks_3d=np.zeros((478, 3), dtype=np.float32),
            yaw=yaw,
        )
        emb = emb0.for_view(is_oblique_observation(obs))
        obs.landmarks_px[emb.mp_indices] = _pixels(cam, emb.evaluate_numpy(shown, faces))
        cameras.append(cam)
        observations[slot] = obs
    fit = SimpleNamespace(
        vertices=verts.astype(np.float32),
        faces=faces,
        cameras=cameras,
        scale_factor=1.0,
        frame_rotation=np.eye(3),
        used_template=False,
    )

    result = eyelids.fit_eyelids(fit, observations)

    assert result is not None
    for eye in eyelids.EYES:
        t = truth[eye]
        x, y, rot = result.shifts[eye]
        # Ortak kayma geometriyle görünüm kaymaları arasında öncüllere göre paylaşılır (~%88'i geometriye);
        # dönmeyi görünüm kayması taklit edemez, tam bulunur.
        assert 0.75 * abs(t[2]) < abs(x) <= abs(t[2]) + 0.05 and np.sign(x) == np.sign(t[2])
        assert 0.75 * abs(t[3]) < abs(y) <= abs(t[3]) + 0.05 and np.sign(y) == np.sign(t[3])
        assert rot == pytest.approx(t[4], abs=0.2)
        assert result.amounts_mm[eye] == pytest.approx(t[:2], abs=0.15)
    assert result.residual_after_mm < 0.1


@needs_flame
def test_goz_bolgesi_kaymasi_sinirlarda_kusursuz() -> None:
    """Sınırların köşesinde (±3 mm içe, 1 mm aşağı, ±4° zıt dönme) şablonda sivri çıkıntı ya da ters üçgen yok."""
    from app.eval.defects import mesh_defects
    from app.eval.likeness import REGIONS, flame_region_labels

    data = load_flame_data()
    faces = np.asarray(data.faces, dtype=np.int64)
    verts = data.v_template.astype(np.float64)
    m = eyelids.eye_shift_modes(verts, faces, data.j_regressor)
    tx, rot = eyelids.TRANSLATE_RANGE_MM[1], eyelids.ROTATE_RANGE_DEG[1]
    out = verts + tx * m[0, 0] - 1.0 * m[0, 1] - rot * m[0, 2] - tx * m[1, 0] - 1.0 * m[1, 1] + rot * m[1, 2]
    defects = mesh_defects(out, faces, faces, flame_region_labels(), REGIONS)
    assert defects["spikes"] == 0 and defects["flipped_faces"] == 0
