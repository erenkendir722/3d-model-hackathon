"""Göz çevresi gömme hedefleri (gömme v4): FLAME şablonunun gerçek göz açıklığında mı? Kişi verisi yok.

9 Aralık'a kadar kalibre göz hedefleri kapak derisine düşüyordu (alt kapak noktaları kenarın 4,3–4,6 mm altında,
dış köşe 3 mm içeride). Bu test hedeflerin açıklığın kenarında, simetrik ve deri yüzeyinde olduğunu denetler.
"""

import numpy as np
import pytest

pytest.importorskip("open3d")

from app.config import get_settings
from app.pipeline.flame import embedding
from app.pipeline.flame.model import _find_flame_pkl

HAS_FLAME = _find_flame_pkl(get_settings().assets_dir / "flame") is not None
needs_flame = pytest.mark.skipif(not HAS_FLAME, reason="FLAME .pkl yok (assets/flame/, kayıtlı indirme)")


@needs_flame
def test_goz_hedefleri_gercek_aciklikta() -> None:
    t = embedding.flame_eye_contour_targets()
    assert set(t) == embedding.EYE_MP_SET
    for right, left in embedding.EYE_MIRROR_MP.items():
        assert abs(abs(t[right][0]) - abs(t[left][0])) < 2e-4  # ayna (şablon z'de tam simetrik değil)
        assert t[right][0] < 0 < t[left][0]  # kişinin sağı −X
    for upper, lower, inner, outer in ((159, 145, 133, 33), (386, 374, 362, 263)):
        # açıklık: üst ve alt kapak ortası arası şablonun kenarları kadar (~8,8 mm), köşeler arası ~26 mm
        assert 0.0075 < t[upper][1] - t[lower][1] < 0.0105
        assert 0.022 < abs(t[outer][0] - t[inner][0]) < 0.030
        # köşeler göz ekseninde: iki köşenin yüksekliği kapak ortalarının arasında
        for corner in (inner, outer):
            assert t[lower][1] < t[corner][1] < t[upper][1]
    # kapak noktaları iç köşeden dış köşeye sırayla
    for order in ((133, 173, 158, 159, 246, 33), (133, 153, 145, 33)):
        xs = [abs(t[m][0]) for m in order]
        assert xs == sorted(xs)


@needs_flame
def test_goz_hedefleri_deri_yuzeyinde() -> None:
    t = embedding.flame_eye_contour_targets()
    keys = sorted(t)
    targets = np.stack([t[k] for k in keys])
    face_idx, bary = embedding.project_targets_to_template_surface(targets)
    from app.pipeline.flame.model import load_flame_data

    data = load_flame_data()
    v = np.asarray(data.v_template, np.float64)
    on_surface = np.einsum("ki,kij->kj", bary.astype(np.float64), v[np.asarray(data.faces)[face_idx]])
    assert np.linalg.norm(on_surface - targets, axis=1).max() < 2e-4
