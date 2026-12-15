"""Saç mesh'i (scan/hair.py, Faz 2.8) ve GLB'nin `hair` düğümü, sentetik geometriyle. Yüz verisi KULLANMAZ; FLAME
dosyası yalnız build_hair testinde (yoksa atlanır)."""

import io
import json
import struct
import zipfile

import numpy as np
import pytest

from app.config import get_settings
from app.eval import glb as glb_mod
from app.pipeline import export
from app.pipeline.flame.model import _find_flame_pkl
from app.pipeline.scan import hair as H

o3d = pytest.importorskip("open3d")
pytest.importorskip("scipy")

HAS_FLAME = _find_flame_pkl(get_settings().assets_dir / "flame") is not None
needs_flame = pytest.mark.skipif(not HAS_FLAME, reason="FLAME .pkl yok (assets/flame/, kayıtlı indirme)")


def _sphere(radius: float, resolution: int = 40) -> tuple[np.ndarray, np.ndarray]:
    m = o3d.geometry.TriangleMesh.create_sphere(radius, resolution)
    return np.asarray(m.vertices, np.float64), np.asarray(m.triangles, np.int64)


def _grid(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
    v = np.stack([xs.ravel(), ys.ravel(), np.zeros(nx * ny)], axis=1)
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    return v, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def test_isaretli_uzaklik_disari_arti() -> None:
    v, f = _sphere(0.1)
    pts = np.array([[0.0, 0.0, 0.08], [0.0, 0.12, 0.0], [0.0, 0.0, 0.0]])
    sd = H.signed_distance(pts, v, f)
    assert (
        sd[0] == pytest.approx(-0.02, abs=1e-3) and sd[1] == pytest.approx(0.02, abs=1e-3) and sd[2] < -0.09
    )


def test_sac_alti_isin_kalinligi_ve_girisi_bulur() -> None:
    hv, hf = _sphere(0.1)
    scene = H._scene(hv, hf)
    v, f = _sphere(0.09, 12)
    n = H._vertex_normals(v, f)
    hits = H.hair_under(v, n, scene, H.REACH_OUT_M, H.REACH_IN_M)
    assert hits.has.all() and np.allclose(hits.s, -0.01, atol=5e-4)  # 10 mm saçın altında
    assert np.allclose(np.linalg.norm(hits.q, axis=1), 0.1, atol=5e-4)
    assert (np.einsum("ij,ij->i", hits.n_h, n) > 0.9).all()
    q_bary = np.einsum("ij,ijc->ic", hits.bary, hv[hf[hits.tri]])  # çarpma üçgeni ve barisentrik tutarlı
    assert np.allclose(q_bary, hits.q, atol=1e-5)
    out = v / 0.09 * 0.105  # saç yüzeyinin 5 mm dışında: giriş
    hits = H.hair_under(out, n, scene, H.REACH_OUT_M, H.REACH_IN_M)
    assert hits.has.all() and np.allclose(hits.s, 0.005, atol=5e-4)
    far = v / 0.09 * 0.05  # saç 50 mm dışarıda: erişim dışı
    assert not H.hair_under(far, n, scene, H.REACH_OUT_M, H.REACH_IN_M).has.any()


def test_harmonik_doldurma_sinirlar_arasinda_tasir() -> None:
    v, f = _grid(11, 5)
    x = v[:, 0]
    known = (x == 0) | (x == 10)
    values = np.where(x == 10, 1.0, 0.0)[:, None]
    unknown = ~known
    out = H.harmonic_fill(f, known, values, unknown, np.array([0.5]))[:, 0]
    assert np.allclose(out[known], values[known, 0])
    col = np.array([out[x == k].mean() for k in range(11)])
    assert (np.diff(col) > 0).all() and col[5] == pytest.approx(0.5, abs=0.05)
    # bilinenle bağı olmayan parça yedeğe gider
    only = np.zeros(len(v), bool)
    out2 = H.harmonic_fill(f, only, np.zeros((len(v), 1)), ~only, np.array([0.3]))[:, 0]
    assert np.allclose(out2, 0.3, atol=1e-6)


def _poisson_file(tmp_path, radius: float = 0.1):
    v, f = _sphere(radius, 60)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.full((len(v), 3), 0.5))
    path = tmp_path / "head_poisson.ply"
    o3d.io.write_triangle_mesh(str(path), mesh)
    return path


def test_gozlenen_sac_ust_yariyi_keser_kasi_ve_kirintiyi_atar(tmp_path) -> None:
    path = _poisson_file(tmp_path)
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(40000, 3))
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * 0.1
    eye = np.array([0.03, 0.02, 0.09])
    eye = eye / np.linalg.norm(eye) * 0.08  # göz küresi merkezi yüzeyin 20 mm içinde
    above = eye + [0.0, 0.012, 0.0]
    brow_center = above / np.linalg.norm(above) * 0.1  # gözün üstü, yüzeyde
    brow = np.abs(pts - brow_center).max(axis=1) < 0.008  # kaş: saç maskesinde (kaş da saç sayılır)
    crumb = np.linalg.norm(pts - [0.0, -0.1, 0.0], axis=1) < 0.004  # alt kutupta küçük saç kırıntısı
    vote = np.where((pts[:, 1] > 0.06) | brow | crumb, 1.0, 0.0)
    colors = np.where(vote[:, None] > 0.5, 30, 200).astype(np.uint8).repeat(3, axis=1)
    glare = (pts[:, 1] > 0.085) & (pts[:, 0] > 0.02)  # tepede silüet kenarı: saç oyu var, rengi beyaz
    colors[glare] = 250

    surf = H.observed_hair(
        path,
        lambda x: x,
        pts,
        vote,
        colors,
        eye_centers=eye[None],
        head_center=np.zeros(3),
        target_faces=2000,
    )

    sv, sf = surf.vertices, surf.faces
    assert 0 < len(sf) <= 2000 and sv[:, 1].min() > 0.05  # yalnız tepedeki saç: kaş ve kırıntı atıldı
    assert not H.brow_zone(sv, eye[None]).any() and surf.info["brow_faces_dropped"] > 0
    fn = np.cross(sv[sf[:, 1]] - sv[sf[:, 0]], sv[sf[:, 2]] - sv[sf[:, 0]])
    assert (np.einsum("ij,ij->i", fn, sv[sf].mean(axis=1)) > 0).mean() > 0.99  # dışa bakar
    # beyaz noktalar renge girmez: yüzey ve saç noktaları saçın rengini taşır
    assert surf.info["light_points_dropped"] > 0 and surf.colors.max() < 60 and surf.point_colors.max() < 60
    assert np.median(surf.colors) == pytest.approx(30, abs=2)
    assert len(surf.points) > 0 and len(surf.points) == len(surf.point_colors)
    # noktalar yüzeyde, Poisson kapalı (budanmış kenar yok), kamera verilmedi: güven yüksek
    assert surf.confidence.shape == (len(sv),) and np.median(surf.confidence) > 0.9


def test_acik_aykiri_ve_deri_kaniti() -> None:
    rng = np.random.default_rng(1)
    lightness = np.concatenate([rng.normal(25.0, 5.0, 1000), np.full(50, 85.0)])
    assert (H.light_outliers(lightness) == (lightness > 80)).all()
    # saçsız noktalar: deri renginde 500 ve renksiz beyaz (silüet kenarında duvar) 100; saç 100. Aralık > 1 mm voksel.
    grid = np.stack(np.meshgrid(np.arange(30), np.arange(30), [0]), -1).reshape(-1, 3)[:700] * 0.002
    vote = np.r_[np.zeros(600), np.ones(100)]
    colors = np.r_[
        np.tile([200, 150, 120], (500, 1)),
        np.tile([240, 240, 240], (100, 1)),
        np.tile([30, 25, 20], (100, 1)),
    ]
    skin = H.skin_evidence(grid, vote, colors.astype(np.uint8))
    assert len(skin) == 500 and np.allclose(np.sort(skin, axis=0), np.sort(grid[:500], axis=0))


def test_kalinlik_zari_guvensiz_sirti_duzler_guvenliyi_izler() -> None:
    v, f = _grid(41, 21)
    x = v[:, 0]
    target = np.where(np.abs(x - 20) <= 1, 11.0, 6.0) + 0.05 * (x - 20)  # ortada 5 birimlik sırt, hafif eğim
    weight = np.where(np.abs(x - 20) <= 8, 0.03, 0.7)  # sırt bölgesinde güven düşük
    t = H.smooth_thickness(f, len(v), weight, target, H.SMOOTHING, 6.0)
    col = np.array([t[x == k].mean() for k in range(41)])
    assert col[20] - 0.5 * (col[12] + col[28]) < 1.0  # sırt düzleşti (veride 5)
    far = (np.abs(x - 20) >= 14) & (np.abs(x - 20) <= 18)
    assert np.abs(t[far] - target[far]).max() < 0.3  # güvenli veri izlenir


def test_ton_egrisi_yoksa_renk_aynen() -> None:
    c = np.array([[10, 20, 30]], np.uint8)
    assert H.tone_colors(c, None) is c


def _head_mesh() -> export.MeshData:
    v, f = _sphere(0.1, 10)
    return export.MeshData(
        vertices=v, faces=f, uvs=np.zeros((len(v), 2)), vertex_map=np.arange(len(v)), normals=None
    )


def _jpeg() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, format="JPEG")
    return buf.getvalue()


def _json(glb: bytes) -> dict:
    length, _ = struct.unpack_from("<II", glb, 12)
    return json.loads(glb[20 : 20 + length])


def test_glb_sac_dugumu_kafayi_degistirmez(tmp_path) -> None:
    mesh = _head_mesh()
    jpeg = _jpeg()
    hv, hf = _sphere(0.11, 8)
    hair = export.HairData(hv, hf, np.full((len(hv), 3), [255, 128, 0], np.uint8))

    plain = export.glb_bytes(mesh, jpeg)
    glb = export.glb_bytes(mesh, jpeg, hair)

    g = _json(glb)
    assert [n["name"] for n in g["nodes"]] == ["head", "hair"] and g["scenes"][0]["nodes"] == [0, 1]
    prim = g["meshes"][1]["primitives"][0]
    assert set(prim["attributes"]) == {"POSITION", "NORMAL", "COLOR_0"} and g["materials"][1]["doubleSided"]
    assert g["bufferViews"][:5] == _json(plain)["bufferViews"][:5]  # kafanın tamponları yerinde
    head = glb_mod.read_glb(glb)  # ölçüm kafayı adıyla okur
    assert np.allclose(head.vertices, mesh.vertices, atol=1e-6) and len(head.faces) == len(mesh.faces)
    # COLOR_0 doğrusal: sRGB 128 → ~0,216
    acc = g["accessors"][prim["attributes"]["COLOR_0"]]
    view = g["bufferViews"][acc["bufferView"]]
    bin_start = 20 + struct.unpack_from("<I", glb, 12)[0] + 8
    col = np.frombuffer(glb, np.float32, acc["count"] * 3, bin_start + view["byteOffset"]).reshape(-1, 3)
    assert np.allclose(col[0], [1.0, 0.2159, 0.0], atol=1e-3)
    assert _json(export.glb_bytes(mesh, jpeg, export.HairData(hv[:0], hf[:0], np.zeros((0, 3))))) == _json(
        plain
    )


def test_zip_sac_ply_icerir(tmp_path) -> None:
    jpeg = _jpeg()
    mesh = _head_mesh()
    hv, hf = _sphere(0.11, 8)
    hair = export.HairData(hv, hf, np.full((len(hv), 3), 40, np.uint8))
    path = tmp_path / "export.zip"
    export.write_zip(path, mesh, jpeg, export.glb_bytes(mesh, jpeg, hair), hair)
    with zipfile.ZipFile(path) as zf:
        (tmp_path / "hair.ply").write_bytes(zf.read("hair.ply"))
    m = o3d.io.read_triangle_mesh(str(tmp_path / "hair.ply"))
    assert len(m.vertices) == len(hv) and len(m.triangles) == len(hf)
    assert np.allclose(np.asarray(m.vertex_colors), 40 / 255.0, atol=1e-6)


@needs_flame
def test_sac_katmani_flamein_disinda_sirti_duzler_arkayi_orter() -> None:
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.scan.register import _vertex_normals

    data = load_flame_data()
    v = data.v_template.astype(np.float64)
    f = data.faces.astype(np.int64)
    head_f = f[(f < 3931).all(axis=1)]
    n = _vertex_normals(v, f)
    center = v[:3931].mean(axis=0)
    rel = v - center
    az = np.degrees(np.arctan2(rel[:, 0], rel[:, 2]))
    el = np.degrees(np.arctan2(rel[:, 1], np.hypot(rel[:, 0], rel[:, 2])))
    # Saç: kafa derisinin 6 mm dışı, kulak hizasının üstünde ve ön yarıda gözlenmiş (arka görülmedi). Tepede orta çizgide
    # güvensiz 5 mm'lik sırt (iki yarının buluştuğu yer); sağ yanda bir bant FLAME'in 2 mm içinde (kayıttan kalan giriş).
    scalp = (el > 25) & (np.abs(az) < 100)
    ridge = (np.abs(rel[:, 0]) < 0.008) & (el > 40)
    sunk = (az > -100) & (az < -70)
    thick = np.where(sunk, -0.002, np.where(ridge, 0.011, 0.006))
    surf_v, surf_f, used = H._compact(v + thick[:, None] * n, head_f[scalp[head_f].all(axis=1)])
    conf = np.where(np.abs(rel[used, 0]) < 0.02, 0.03, 0.8)
    rng = np.random.default_rng(0)
    bary = rng.dirichlet(np.ones(3), size=(len(surf_f), 40))
    points = np.einsum("fkj,fjc->fkc", bary, surf_v[surf_f]).reshape(-1, 3)  # yüzeyde sık saç noktaları
    surface = H.HairSurface(
        surf_v,
        surf_f,
        np.full((len(surf_v), 3), 35, np.uint8),
        {"vertices": len(surf_v)},
        confidence=conf,
        points=points,
        point_colors=np.full((len(points), 3), 35, np.uint8),
        skin_points=v[(el < 10) & (np.abs(az) < 60)],  # yüz derisi
    )

    hair = H.build_hair(surface, v, f)

    hv = hair.vertices.astype(np.float64)
    sd = H.signed_distance(hv, v, head_f)
    assert sd.min() > H.SCALP_MARGIN_M - 2e-4  # kafa derisinin içine girmez
    hrel = hv - center
    h_az = np.degrees(np.arctan2(hrel[:, 0], hrel[:, 2]))
    h_el = np.degrees(np.arctan2(hrel[:, 1], np.hypot(hrel[:, 0], hrel[:, 2])))
    assert np.abs(h_az).max() > 150  # görülmeyen kafa arkası örtüldü
    top = h_el > 45
    mid = top & (np.abs(hrel[:, 0]) < 0.004)
    side = top & (np.abs(hrel[:, 0]) > 0.03) & (np.abs(hrel[:, 0]) < 0.045)
    assert np.median(sd[mid]) - np.median(sd[side]) < 0.0015  # sırt düzleşti (veride 5 mm)
    seen = (h_el > 30) & (h_el < 55) & (np.abs(hrel[:, 0]) > 0.035) & (h_az > -60) & (h_az < 60)
    assert np.median(sd[seen]) == pytest.approx(0.006, abs=0.001)  # güvenli veri izlenir
    sunk_h = (h_az > -95) & (h_az < -75) & (h_el > 35)
    assert np.median(sd[sunk_h]) < 0.002  # giriş bandında katman kafa derisine yakın
    assert hair.info["edge_thickness_mm"][1] == pytest.approx(1.0, abs=0.1)  # kenar kafa derisine iner
    assert (hair.colors == 35).all()  # gözlenen ve dolan renk saçın rengi
