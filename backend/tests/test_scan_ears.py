"""Kulağın biçimi, taramadan (scan/ears.py, Faz 2). Yapay kulak: FLAME kafasının kulağı benzerlik ve yumuşak bir bozulmayla
değiştirilir, taramanın göreceği noktalar üretilir. Yüz verisi KULLANMAZ."""

import numpy as np
import pytest

from app.config import get_settings
from app.pipeline.flame.model import _find_flame_pkl
from app.pipeline.scan import ears as E
from app.pipeline.scan import hair as H

cv2 = pytest.importorskip("cv2")
o3d = pytest.importorskip("open3d")

HAS_FLAME = _find_flame_pkl(get_settings().assets_dir / "flame") is not None
needs_flame = pytest.mark.skipif(not HAS_FLAME, reason="FLAME .pkl yok (assets/flame/, kayıtlı indirme)")
HEAD = 3931  # göz küreleri bundan sonra


def _head() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Şablon kafa: vertex'ler, bütün yüzler, göz küresiz yüzler, kepçe maskesi."""
    from app.pipeline.flame.model import load_flame_data

    data = load_flame_data()
    v, f = data.v_template.astype(np.float64), data.faces.astype(np.int64)
    head_f = f[(f < HEAD).all(axis=1)]
    return v, f, head_f, H._pinna(v, head_f)


def _changed_ears(v: np.ndarray, pinna: np.ndarray) -> np.ndarray:
    """İki kulağı da değişmiş kafa: %5 büyük, 5° dönük, 3 mm önde ve 5 mm yukarıda, biçimi ~1 mm bozuk; çevresi
    yumuşakça uyar."""
    from scipy.spatial import cKDTree

    out = v.copy()
    for sign in (1.0, -1.0):
        ear = pinna & (sign * v[:, 0] > 0)
        center = v[ear].mean(axis=0)
        rot = cv2.Rodrigues(np.radians([5.0, 0.0, 2.0 * sign]))[0]
        warp = 0.0012 * np.stack([np.sin(v[:, 1] / 0.006), np.cos(v[:, 2] / 0.007), np.sin(v[:, 1] / 0.008)], axis=1)
        moved = 1.05 * (v + warp - center) @ rot.T + center + [0.001 * sign, 0.005, 0.003]
        fade = 1.0 - H._smoothstep((cKDTree(v[ear]).query(v)[0] - 0.004) / 0.03)
        fade[HEAD:] = 0.0
        out += (fade * (sign * v[:, 0] > 0))[:, None] * (moved - v)
    return out


def _scan(v: np.ndarray, head_f: np.ndarray, pinna: np.ndarray, top: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
    """Taramanın kulakta ve çevresinde gördüğü deri: yanda dolaşan kameralardan en az ikisine görünen, gürültülü noktalar.
    top: kulağın ortasından bu kadar yukarısı (metre) saçın altında."""
    rng = np.random.default_rng(0)
    scene = H._scene(v, head_f)
    points, normals = [], []
    for sign in (1.0, -1.0):
        center = v[pinna & (sign * v[:, 0] > 0)].mean(axis=0)
        fn = np.cross(v[head_f[:, 1]] - v[head_f[:, 0]], v[head_f[:, 2]] - v[head_f[:, 0]])
        area = np.linalg.norm(fn, axis=1)
        near = np.flatnonzero((np.linalg.norm(v[head_f].mean(axis=1) - center, axis=1) < 0.05) & (area > 1e-12))
        tri = rng.choice(near, 20000, p=area[near] / area[near].sum())
        x = np.einsum("ij,ijk->ik", rng.dirichlet(np.ones(3), len(tri)), v[head_f[tri]])
        n = fn[tri] / area[tri][:, None]
        seen = np.zeros(len(x), int)
        for az in np.radians([30, 55, 80, 105, 130]):
            to = center + 0.45 * np.array([sign * np.sin(az), 0.2, np.cos(az)]) - x
            far = np.linalg.norm(to, axis=1)
            to /= far[:, None]
            rays = o3d.core.Tensor(np.concatenate([x + 2e-4 * n, to], axis=1).astype(np.float32))
            hit = scene.cast_rays(rays)["t_hit"].numpy()
            seen += (np.einsum("ij,ij->i", to, n) > 0.2) & (hit > far)
        keep = (seen >= 2) & (x[:, 1] < center[1] + top)
        points.append(x[keep] + rng.normal(0.0, 3e-4, (int(keep.sum()), 3)))
        normals.append(n[keep])
    return np.concatenate(points), np.concatenate(normals)


def _surface(points: np.ndarray, normals: np.ndarray) -> H.HairSurface:
    """Kafanın çok üstünde tek üçgenlik saç: yalnız kulaklar kayar."""
    far = np.array([[0.0, 0.5, 0.0], [0.01, 0.5, 0.0], [0.0, 0.5, 0.01]])
    return H.HairSurface(
        far, np.array([[0, 1, 2]]), np.zeros((3, 3), np.uint8), skin_points=points, skin_normals=normals
    )


@needs_flame
def test_kulak_taramadaki_yerine_ve_bicimine_gelir() -> None:
    from app.eval.likeness import REGIONS, flame_region_labels

    v, f, head_f, pinna = _head()
    truth = _changed_ears(v, pinna)
    assert np.linalg.norm(truth - v, axis=1)[pinna].max() > 0.005

    offset, info = H.tuck_scalp(_surface(*_scan(truth, head_f, pinna)), v, f)

    assert info["ear_from_scan"] == [True, True]
    new = v + offset
    for sign, report in zip((1.0, -1.0), info["ears"], strict=True):
        ear = pinna & (sign * v[:, 0] > 0)
        outside = ear & (sign * H._vertex_normals(truth, head_f)[:, 0] > 0.2)

        def gap(head: np.ndarray, at: np.ndarray = outside) -> np.ndarray:
            x = o3d.core.Tensor(truth[at].astype(np.float32))
            return H._scene(head, head_f).compute_distance(x).numpy() * 1000.0

        assert np.median(gap(v)) > 1.0 and np.median(gap(new)) < 0.3 and np.percentile(gap(new), 90) < 0.8
        assert np.median(np.linalg.norm(new - truth, axis=1)[ear]) < 0.0012  # kıvrımlar da yerinde (kayma ~6 mm)
        assert report["scale"] == pytest.approx(1.05, abs=0.03) and "skipped" not in report
    # yüz tam yerinde; çevredeki deri pürüzsüz, hiçbir üçgen ters dönmez
    face = np.isin(flame_region_labels(), [REGIONS.index(r) for r in ("alin", "yanak", "burun", "dudak")])
    assert not offset[face].any() and not offset[HEAD:].any()
    around = np.zeros(len(v), bool)
    around[head_f] = True
    rough = np.linalg.norm(H.linear_deviation(v, head_f) @ offset, axis=1)
    assert rough[around & ~pinna].max() < 0.001
    assert (np.einsum("ij,ij->i", E._face_normals(v, head_f), E._face_normals(new, head_f)) > 0).all()


@needs_flame
def test_kulagin_cogunu_sac_ortuyorsa_bicimi_kalir() -> None:
    """Taramada yalnız kulak memesi görünüyor: kepçenin yeri ve biçimi buradan bilinemez."""
    v, f, head_f, pinna = _head()
    points, normals = _scan(_changed_ears(v, pinna), head_f, pinna, top=-0.018)
    fits = E.fit_ears(v, head_f, points, normals)
    assert [fit.move for fit in fits] == [None, None]
    assert all(fit.info["skipped"] for fit in fits)

    offset, info = H.tuck_scalp(_surface(points, normals), v, f)
    assert info["ear_from_scan"] == [False, False] and not offset.any()  # saç da yok: hiçbir şey kaymaz


@needs_flame
def test_kulakta_nokta_yoksa_ya_da_hata_cikarsa_oturmaz(monkeypatch) -> None:
    v, _, head_f, pinna = _head()
    for points, normals in ((None, None), (np.zeros((0, 3)), np.zeros((0, 3))), (v[:10], v[:10])):
        fits = E.fit_ears(v, head_f, points, normals)
        assert [fit.move for fit in fits] == [None, None] and fits[0].info["skipped"] == "nokta az"
        assert pinna[fits[0].ids].sum() > 350 and (v[fits[0].ids, 0] > 0).all() and (v[fits[1].ids, 0] < 0).all()

    monkeypatch.setattr(E, "_fit_ear", lambda *a: 1 / 0)
    assert [fit.info["skipped"] for fit in E.fit_ears(v, head_f, v[:10], v[:10])] == ["hata", "hata"]


def test_dogrusal_sapma_duzgun_gerilmede_sifir_ignede_boyu_kadar() -> None:
    """Kulağın ince üçgenlerinden derinin iri üçgenlerine geçişte düz Laplace düzgün gerilmeyi pürüz sanıyordu."""
    x = np.concatenate([np.linspace(0.0, 0.01, 6), np.linspace(0.025, 0.1, 6)])  # aralık 2 mm'den 15 mm'ye çıkar
    y = np.linspace(0.0, 0.05, 6)
    v = np.stack([*np.meshgrid(x, y, indexing="ij"), np.zeros((12, 6))], axis=-1).reshape(-1, 3)
    i = (np.arange(11)[:, None] * 6 + np.arange(5)).ravel()
    f = np.concatenate([np.stack([i, i + 6, i + 7], axis=1), np.stack([i, i + 7, i + 1], axis=1)])
    inner = np.setdiff1d(np.arange(len(v)), H._boundary_vertices(f))
    deviation = H.linear_deviation(v, f)
    stretch = 0.3 * v[:, 0]
    laplace = H._graph_laplacian(f, np.ones(len(v), bool), len(v))
    umbrella = (laplace @ stretch) / np.asarray(laplace.diagonal())
    assert np.abs(deviation @ stretch)[inner].max() < 2e-4
    assert np.abs(umbrella)[inner].max() > 1e-3

    needle = np.zeros(len(v))
    needle[inner[7]] = 0.0015
    found = np.abs(deviation @ needle)
    assert found.argmax() == inner[7] and found.max() == pytest.approx(0.0015)
