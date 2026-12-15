"""FLAME'i taramaya kayıt (scan/register.py), sentetik mesh ve sahte kamerayla. Yüz verisi ya da FLAME dosyası
KULLANMAZ: kaydın çekirdeği (register_surface) her mesh ve tabanla çalışır."""

import numpy as np
import pytest

from app.pipeline.orchestrator import _ellipsoid_head
from app.pipeline.scan import register
from app.pipeline.scan.dense import ScanCamera, read_visibility

o3d = pytest.importorskip("open3d")
pytest.importorskip("scipy")


def _mesh(n_lat: int = 24, n_lon: int = 32) -> tuple[np.ndarray, np.ndarray]:
    v, f = _ellipsoid_head(n_lat, n_lon)
    return np.asarray(v, np.float64), np.asarray(f, np.int64)


def _basis(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """(V, 3, 4) normal boyunca düzgün yer değiştirmeler, katsayı başına ~2 mm."""
    n = register._vertex_normals(v, f)
    fields = np.stack([np.ones(len(v)), v[:, 0] / 0.075, v[:, 1] / 0.11, v[:, 2] / 0.095], axis=1)
    return 0.002 * n[:, :, None] * fields[:, None, :]


def _surface_samples(v: np.ndarray, f: np.ndarray, per_face: int = 12) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    w = rng.dirichlet(np.ones(3), size=(len(f), per_face))  # (F, S, 3)
    pts = np.einsum("fsk,fkc->fsc", w, v[f]).reshape(-1, 3)
    nrm = np.repeat(register._face_normals(v, f), per_face, axis=0)
    return pts, nrm


def _terms(v: np.ndarray, f: np.ndarray, basis: np.ndarray) -> register.SurfaceTerms:
    return register.SurfaceTerms(
        basis=basis,
        coef0=np.zeros(basis.shape[2]),
        data_weight=np.ones(len(v)),
        face_ok=np.ones(len(f), bool),
    )


def test_sekil_katsayilari_geri_bulunur() -> None:
    # Örnekler parçalı düz yüzeyden: FLAME'den taramaya yerel düzlem iri üçgende köşenin içinde kalır (kenar 14 mm'de
    # ~0,1 mm). Yer tutucu kafanın varsayılan çözünürlüğünde (kenar ~7 mm) ihmal edilir.
    v, f = _mesh(48, 64)
    basis = _basis(v, f)
    true = np.array([0.5, -0.3, 0.4, 0.2])
    target = v + basis @ true
    pts, nrm = _surface_samples(target, f, per_face=6)
    params = register.RegistrationParams(shape_iters=8, offset_iters=3)

    res = register.register_surface(v, f, _terms(v, f, basis), pts, nrm, params)

    assert np.allclose(res.coef, true, atol=0.05)
    err = np.linalg.norm(res.vertices - target, axis=1) * 1000.0
    # Burun çıkıntısının sivri tepesinde (seyrek örnek, ~2 mm aralık) yerel düzlem kapağın içinde kalır: ofset
    # tepeyi ~0,6 mm içeri çeker (knn 4'te 0,34, 16'da 0,77). Tarama 1 mm vokselde: burun ucunda ~0,1 mm.
    assert np.median(err) < 0.1 and np.percentile(err, 99) < 0.15 and err.max() < 1.0  # mm
    assert res.report["flipped_vs_base"] == 0
    assert res.report["stage_b"][-1]["residual_mm"] < 0.1


def test_yuz_noktasi_kamera_isini_boyunca_serbest() -> None:
    v, f = _mesh()
    face = 10
    bary = np.array([[0.2, 0.3, 0.5]])
    point = (bary @ v[f[face]]).reshape(1, 3)
    R = register._rodrigues(np.radians([10.0, 25.0, 5.0]))  # eğik kamera, ~0,5 m uzakta
    t = np.array([0.01, -0.02, 0.5])
    terms = _terms(v, f, _basis(v, f))
    terms.lm_faces, terms.lm_bary, terms.lm_targets = np.array([face]), bary, point
    terms.lm_dirs = register.camera_plane_dirs(point, R, t)

    ray = point[0] + R.T @ t  # kamera merkezinden (−Rᵀt) noktaya
    ray /= np.linalg.norm(ray)
    rows = register._feature_rows(v + 0.004 * ray, f, terms, 1.0)  # bütün mesh ışın boyunca
    assert rows is not None and np.allclose(rows.r, 0.0, atol=1e-12)

    def image(x: np.ndarray) -> np.ndarray:
        xc = x @ R.T + t
        return xc[:2] / xc[2]

    side = np.cross(ray, [0.0, 1.0, 0.0])
    d = 1e-5 * side / np.linalg.norm(side)
    rows = register._feature_rows(v + d, f, terms, 1.0)
    depth = (point[0] @ R.T + t)[2]
    assert rows is not None  # görüntüdeki kayma × derinlik (izdüşümün türevi)
    assert np.allclose(rows.r, (image(point[0] + d) - image(point[0])) * depth, rtol=1e-3, atol=1e-12)
    x = np.tile(d, len(v))  # doğrusal satırlar aynı kaymayı verir
    assert np.allclose(rows.A @ x, rows.r)


def test_on_kamera_pnp_burun_seklini_kullanmaz() -> None:
    from types import SimpleNamespace

    rng = np.random.default_rng(3)
    mp = np.array([33, 133, 263, 362, 61, 291, 0, 17, 13, 14, 152, 9, 168, 2, 4, 1])  # 4 ve 1 burun şekli
    pts = rng.normal(0.0, 0.03, (len(mp), 3)) + np.array([0.0, 0.0, 0.05])
    K = np.array([[2000.0, 0.0, 450.0], [0.0, 2000.0, 800.0], [0.0, 0.0, 1.0]])
    R = register._rodrigues(np.radians([-20.0, 4.0, 1.0]))
    t = np.array([0.005, -0.01, 0.7])
    xc = pts @ R.T + t
    obs_px = np.full((478, 2), np.nan)
    obs_px[mp] = (xc @ K.T)[:, :2] / xc[:, 2:3]
    obs_px[[4, 1]] += 40.0  # burun şekli noktaları kameraya girmemeli
    obs = SimpleNamespace(landmarks_px=obs_px, valid=None, source="mediapipe")
    start = {"K": K, "R": register._rodrigues(np.radians([3.0, -2.0, 1.0])) @ R, "t": t + 0.02}

    solved = register.front_camera_pnp(pts, mp, obs, start)

    assert solved is not None
    R_s, t_s, info = solved
    assert np.allclose(R_s, R, atol=1e-6) and np.allclose(t_s, t, atol=1e-6)
    assert info["points"] == len(mp) - 2 and info["residual_px"] < 1e-3
    assert (
        register.front_camera_pnp(pts, mp, SimpleNamespace(**{**obs.__dict__, "source": "yolo_pose"}), start)
        is None
    )


FRONT_R = np.diag([1.0, -1.0, -1.0])  # +z'den bakan kamera (x sağa, y aşağı), 0,6 m uzakta
FRONT_T = np.array([0.0, 0.0, 0.6])
FRONT_K = np.array([[2000.0, 0.0, 450.0], [0.0, 2000.0, 800.0], [0.0, 0.0, 1.0]])


def _project(x: np.ndarray) -> np.ndarray:
    xc = x @ FRONT_R.T + FRONT_T
    return (xc @ FRONT_K.T)[:, :2] / xc[:, 2:3]


def test_fotograf_hedefi_isinda_ve_ayni_derinlikte() -> None:
    rng = np.random.default_rng(4)
    pts = rng.normal(0.0, 0.02, (6, 3)) + np.array([0.0, 0.0, 0.08])
    px = _project(pts + rng.normal(0.0, 0.002, pts.shape))
    px[2] = np.nan

    tg = register.photo_targets(pts, FRONT_R, FRONT_T, FRONT_K, px)

    ok = np.arange(6) != 2
    assert np.allclose(_project(tg[ok]), px[ok], atol=1e-9)
    assert np.allclose((tg @ FRONT_R.T)[:, 2], (pts @ FRONT_R.T)[:, 2])  # aynı kamera derinliği
    assert np.array_equal(tg[2], pts[2])  # pikseli olmayan nokta yerinde


def test_alt_yuz_maskesi_goz_ve_alni_disarida_birakir() -> None:
    from types import SimpleNamespace

    v, f = _mesh()
    cen = v[f].mean(axis=1)
    spots = {2: [0.0, -0.03, 0.09], 133: [-0.015, 0.03, 0.09], 362: [0.015, 0.03, 0.09]}
    face_idx = [int(np.argmin(np.linalg.norm(cen - np.array(p), axis=1))) for p in spots.values()]
    emb = SimpleNamespace(mp_indices=np.array(list(spots)), face_indices=np.array(face_idx),
                          bary_coords=np.full((3, 3), 1.0 / 3.0))  # fmt: skip
    y_sub, y_eye = cen[face_idx[0], 1], cen[face_idx[1:], 1].mean()
    top = y_sub + register.LIP_MASK_EYE_SHARE * (y_eye - y_sub)

    mask = register.lower_face_mask(v, f, emb)

    assert np.all(mask[v[:, 1] <= y_sub] == 1.0) and np.all(mask[v[:, 1] >= top] == 0.0)
    mid = (v[:, 1] > y_sub) & (v[:, 1] < top)
    order = np.argsort(v[mid, 1])
    assert mid.any() and np.all(np.diff(mask[mid][order]) <= 1e-12)  # yukarı doğru azalır


def test_dudak_asamasi_ifadeyle_on_fotografa_oturur() -> None:
    from types import SimpleNamespace

    v, f = _mesh(36, 48)
    basis = _basis(v, f)
    # "ifade": alt yüzün önünde yüzey boyunca (teğet) 2 mm yukarı kayma, dudağın sınırı fotoğrafta yukarıda gibi.
    # Teğet: tarama yüzeyi değişmez, kaymayı yalnız yüz noktaları görür (şekil aşaması soğuramaz).
    w = register._smoothstep((-v[:, 1] - 0.01) / 0.03) * register._smoothstep(v[:, 2] / 0.04)
    n_v = register._vertex_normals(v, f)
    up = np.array([0.0, 1.0, 0.0]) - n_v[:, 1:2] * n_v
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-12)
    expr = (0.002 * w[:, None] * up)[:, :, None]
    true = v + expr[:, :, 0]
    pts, nrm = _surface_samples(true, f, per_face=8)
    cen = v[f].mean(axis=1)
    spots = ([0.0, -0.06, 0.08], [-0.015, -0.055, 0.08], [0.015, -0.055, 0.08])
    lm_faces = np.array([int(np.argmin(np.linalg.norm(cen - np.array(p), axis=1))) for p in spots])
    bary = np.full((3, 3), 1.0 / 3.0)
    vn = register._vertex_normals(v, f)
    normals = np.einsum("lk,lkc->lc", bary, vn[f[lm_faces]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    terms = _terms(v, f, basis)
    terms.lm_faces, terms.lm_bary = lm_faces, bary
    terms.lm_targets = np.einsum("lk,lkc->lc", bary, v[f[lm_faces]])
    terms.lm_dirs = register._tangent_frames(normals)
    mp = np.array([17, 84, 314])
    px = np.full((478, 2), np.nan)
    px[mp] = _project(np.einsum("lk,lkc->lc", bary, true[f[lm_faces]]))
    obs = SimpleNamespace(landmarks_px=px, valid=None, source="mediapipe")
    p = register.RegistrationParams(shape_iters=6, offset_iters=4)

    lips = register.lip_stage(terms, mp, normals, obs, (FRONT_R, FRONT_T, FRONT_K), expr, p)
    prep = register.Prepared(v, f, terms, pts, nrm, {}, None, lips)
    res = register.register_stages(prep, p)
    without = register.register_stages(register.Prepared(v, f, terms, pts, nrm), p)

    assert lips.info["landmarks"] == 3 and lips.info["oblique"] == 0
    assert abs(res.report["lip_expression_change"] - 1.0) < 0.15  # ifade geri bulunur
    assert register.lip_residual(prep, res.vertices)[0] < 0.1  # mm, ön fotoğrafa oturur
    assert register.lip_residual(prep, without.vertices)[0] > 1.5  # aşamasız noktalar Yol 1'de kalır
    upper = v[:, 1] > 0.02  # ifadenin dışı: A'daki gibi
    assert np.abs(res.vertices[upper] - without.vertices[upper]).max() * 1000.0 < 0.05


def test_dudak_noktalari_olcumle_ayni() -> None:
    from app.eval.likeness import LIP_MP
    from app.pipeline.flame.embedding import LIP_MP_SET

    assert set(LIP_MP) == LIP_MP_SET


def test_sac_alti_flamei_sacin_icine_ceker() -> None:
    from app.pipeline.scan.hair import signed_distance

    v, f = _mesh(32, 48)
    top = v[:, 1] > 0.0
    pts, nrm = _surface_samples(v, f)
    skin = pts[:, 1] < -0.01  # tarama yalnız alt yarıda deri görüyor; tepe saç: veri yok
    cap = f[top[f].all(axis=1)]
    used = np.unique(cap)
    remap = np.full(len(v), -1)
    remap[used] = np.arange(len(used))
    hair_v, hair_f = v[used] * 0.97, remap[cap]  # saç yüzeyi FLAME'in ~3 mm içinde (kayıttan önceki giriş)
    terms = _terms(v, f, _basis(v, f))
    terms.data_weight = (~top).astype(np.float64)
    terms.hair_vertices, terms.hair_faces = hair_v, hair_f
    terms.scalp_weight = top.astype(np.float64)
    strong = register.RegistrationParams(shape_iters=3, offset_iters=8, scalp_shape=0.0, scalp=100.0)
    default = register.RegistrationParams(shape_iters=3, offset_iters=8)

    res = register.register_surface(v, f, terms, pts[skin], nrm[skin], strong)

    sd = signed_distance(hair_v, res.vertices.astype(np.float64), f) * 1000.0  # + = saç FLAME'in dışında
    assert np.percentile(sd, 1) > 0.9 and sd.min() > 0.8  # mm: FLAME saçın en az ~1 mm içinde
    assert res.report["scalp_before"]["scalp_violations"] > 0
    assert res.report["scalp_after"]["scalp_max_mm"] < 0.2
    low = v[:, 1] < -0.03  # veri alan alt yarı yerinde
    assert np.median(np.linalg.norm(res.vertices[low] - v[low], axis=1)) * 1000.0 < 0.1
    # Varsayılan ağırlıklar (aşama A ağırlıklı, B hafif): giriş kalmaz, kalan pay sınırı saç itmesi kapatır
    res = register.register_surface(v, f, terms, pts[skin], nrm[skin], default)
    sd = signed_distance(hair_v, res.vertices.astype(np.float64), f) * 1000.0
    assert sd.min() > 0.0 and np.median(sd) > 0.9
    assert res.report["scalp_after"]["scalp_max_mm"] < 0.25 * res.report["scalp_before"]["scalp_max_mm"]


def test_kulak_bolgesi_benzerlikle_tasinir() -> None:
    rng = np.random.default_rng(2)
    v = rng.normal(size=(50, 3)) * 10.0
    zone = np.linspace(0.0, 1.0, 50)
    zn = register._ear_zone(v, zone, 100.0, 1.0)
    s, w, t = 0.02, np.array([0.01, -0.02, 0.005]), np.array([0.3, -0.1, 0.2])
    moved = np.einsum("nck,k->nc", zn.G, np.concatenate([[s], w, t]))
    r = v[zn.idx] - (zn.zone[:, None] * v[zn.idx]).sum(0) / zn.zone.sum()
    assert np.allclose(moved, s * r + np.cross(w, r) + t)
    assert 0 not in zn.idx  # ağırlığı 0 olan vertex bölgede değil


def test_kamera_gorunurlugu_arka_yuzu_saymaz() -> None:
    v, f = _mesh()
    count = register.camera_visibility(v, f, np.array([[0.0, 0.0, 0.6]]))
    front, back = v[:, 2] > 0.02, v[:, 2] < -0.02
    assert count[front].mean() > 0.95 and count[back].max() == 0


def test_sac_payi_vertex_cevresinde() -> None:
    v = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
    rng = np.random.default_rng(3)
    pts = np.concatenate([v[0] + rng.normal(size=(20, 3)) * 0.001, v[1] + rng.normal(size=(20, 3)) * 0.001])
    hair = np.concatenate([np.ones(20), np.r_[np.ones(5), np.zeros(15)]])
    share = register._hair_share(v, pts, hair)
    assert share[0] == 1.0 and 0.1 < share[1] < 0.4 and share[2] == 0.0


def test_sac_oyu_yalniz_goren_karelerde(tmp_path) -> None:
    cv2 = pytest.importorskip("cv2")
    k = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])
    cams = [ScanCamera(name, np.eye(3), np.zeros(3), k, np.zeros(4), 100, 100) for name in ("a", "b")]
    hair = np.zeros((100, 100), np.uint8)
    hair[45:56, 45:56] = 255
    cv2.imwrite(str(tmp_path / "a.png"), hair)
    cv2.imwrite(str(tmp_path / "b.png"), np.zeros((100, 100), np.uint8))
    points = np.array([[0.0, 0.0, 1.0], [0.3, 0.0, 1.0], [0.0, 0.0, 1.0]])
    offsets = np.array([0, 2, 3, 3])  # 0: a ve b görür, 1: yalnız a (saç dışı), 2: hiçbiri
    indices = np.array([0, 1, 0])

    vote, views = register.hair_votes(points, offsets, indices, cams, tmp_path)

    assert views.tolist() == [2.0, 1.0, 0.0]
    assert vote[0] == 0.5 and vote[1] == 0.0 and np.isnan(vote[2])


def test_gorunurluk_dosyasi_okunur(tmp_path) -> None:
    lists = [[3, 1], [], [0, 2, 5]]
    body = [np.array([len(x), *x], "<u4") for x in lists]
    path = tmp_path / "fused.ply.vis"
    path.write_bytes(np.array([len(lists)], "<u8").tobytes() + b"".join(b.tobytes() for b in body))

    offsets, indices = read_visibility(path)

    assert offsets.tolist() == [0, 2, 2, 5] and indices.tolist() == [3, 1, 0, 2, 5]
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError):
        read_visibility(path)


def test_laplace_ve_ters_ucgen() -> None:
    v, f = _mesh()
    lap = register.uniform_laplacian(f, len(v))
    assert np.allclose(lap @ np.ones(len(v)), 0.0)
    mirrored = v * np.array([1.0, 1.0, -1.0])  # aynalama bütün yüzlerin yönünü çevirir
    assert register.flipped_faces(v, v, f) == 0
    assert register.flipped_faces(v, mirrored, f) > 0.4 * len(f)
