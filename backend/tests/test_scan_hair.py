"""Saç katmanı (scan/hair.py, Faz 2.8) ve GLB'nin `hair` düğümü, sentetik geometriyle. Yüz verisi KULLANMAZ; FLAME
dosyası yalnız build_hair ve scan_hair testlerinde (yoksa atlanır)."""

import io
import json
import struct
import zipfile
from pathlib import Path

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


def test_kulaklar_sac_yuzeyiyle_yan_yana_oturur(tmp_path) -> None:
    """fit_ears deri noktalarını alır, sonucu yüzeyle birlikte döner; hatası da çağırana gelir."""
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(40000, 3))
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * 0.1
    vote = np.where(pts[:, 1] > 0.06, 1.0, 0.0)
    colors = np.where(vote[:, None] > 0.5, 30, 200).astype(np.uint8).repeat(3, axis=1)
    fixed = {"eye_centers": np.array([[0.03, 0.0, 0.08]]), "head_center": np.zeros(3), "target_faces": 500}
    args = (_poisson_file(tmp_path), lambda x: x, pts, vote, colors)

    surf = H.observed_hair(*args, **fixed, normals=pts, fit_ears=lambda p, n: [p, n])
    assert np.array_equal(surf.ears[0], surf.skin_points) and np.array_equal(surf.ears[1], surf.skin_normals)
    assert len(surf.skin_points) > 0 and H.observed_hair(*args, **fixed).ears is None

    def broken(*_: np.ndarray) -> list:
        raise RuntimeError("kulak (sahte)")

    with pytest.raises(RuntimeError, match="sahte"):
        H.observed_hair(*args, **fixed, fit_ears=broken)


@pytest.mark.parametrize("trouble", ["", "acilmaz", "olur"])
def test_sadelestirme_ayri_surecte_ayni_sonucu_verir(monkeypatch, trouble) -> None:
    """Ayrı süreç açılamazsa ya da ölürse iş aynı süreçte yapılır; sonuç bayt bayt aynıdır."""
    from app.pipeline.scan import simplify

    v, f = _sphere(0.1, 60)
    if trouble == "acilmaz":
        monkeypatch.setattr(simplify.sys, "executable", "/yok/python")
    run = simplify.Simplifier()
    assert (run._process is None) == (trouble == "acilmaz")
    if trouble == "olur":
        run._process.kill()
    here = simplify._simplify
    monkeypatch.setattr(simplify, "_simplify", here if trouble else None)  # sorunsuzken bu süreçte iş yapılmaz
    sv, sf = run(v, f, 1500)
    want_v, want_f = here(v, f, 1500)
    assert sv.tobytes() == want_v.tobytes() and sf.tobytes() == want_f.tobytes() and 0 < len(sf) <= 1500
    run.close()  # iki kez kapatmak sorun değil


def test_satir_basina_yuzdelik_numpy_ile_ayni() -> None:
    rng = np.random.default_rng(0)
    rows = np.sort(rng.integers(0, 40, 700))
    rows = rows[rows != 7]  # değeri olmayan satır
    x = rng.normal(size=len(rows))
    for q in (0.0, 33.0, 50.0, 90.0, 100.0):
        got = H._row_quantile(rows, x, 41, q)
        assert np.isnan(got[[7, 40]]).all()
        want = [np.percentile(x[rows == i], q) for i in range(40) if i != 7]
        assert np.array_equal(np.delete(got, [7, 40]), want)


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
    assert np.array_equal(skin, np.arange(500))  # satır numaraları: normaller de bununla seçilir


def test_sutun_iki_katmanda_renk_nan_olmaz() -> None:
    """Noktaların üçü 1 mm'de, biri 13 mm'de: %75'lik yükseklik (4 mm) aradaki boşlukta, renk bandı boş. Renk en yakın
    noktalardan gelir; NaN olsaydı harmonik dolguyla görülmeyen saçın hepsine yayılırdı."""
    normal = np.array([[0.0, 0.0, 1.0]])
    z = np.array([0.001, 0.001, 0.001, 0.013])
    pts = np.stack([np.array([0.0, 5e-4, 0.0, 5e-4]), np.zeros(4), z], axis=1)
    colors = np.array([[40, 30, 20]] * 4, np.uint8)
    height, col, ok = H.column_data(np.zeros((1, 3)), normal, np.zeros((1, 3)), pts, colors)
    assert ok.all() and height[0] == pytest.approx(0.004)
    assert np.allclose(col, [[40, 30, 20]])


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


def test_kenar_bolunce_yuzey_kapali_kalir_yalniz_gecis_incelir() -> None:
    v, f = _grid(12, 7)
    alpha = np.clip((v[:, 0] - 3.0) / 4.0, 0.0, 1.0)  # x = 3 … 7 arasında geçiş
    border = len(H._boundary_vertices(f))

    f2, parents = H._split_fading_edges(f, alpha)

    v2 = np.concatenate([v, v[parents].mean(axis=1)])
    n2 = np.cross(v2[f2[:, 1]] - v2[f2[:, 0]], v2[f2[:, 2]] - v2[f2[:, 0]])[:, 2]
    assert (n2 > 0).all() and n2.sum() == pytest.approx(2.0 * 11 * 6)  # yön ve alan aynı
    edges = np.sort(np.concatenate([f2[:, [0, 1]], f2[:, [1, 2]], f2[:, [2, 0]]]), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    assert count.max() == 2 and len(H._boundary_vertices(f2)) == (count == 1).sum() > border  # açık iç kenar yok
    assert (v[parents][:, :, 0].min(axis=1) < 7).all() and (v[parents][:, :, 0].max(axis=1) > 3).all()


def test_sac_cizgisi_ornek_araliginin_altinda_dogru() -> None:
    """0,5 eğrisine uzaklık vertex'lerin değil eğrinin kenarları kestiği yere göredir."""
    v, f = _grid(21, 9)
    v *= 0.001
    d = H._signed_line_distance(v, f, 0.5 + (0.0084 - v[:, 0]) / 0.02, 0.05)
    middle = np.abs(v[:, 1] - 0.004) < 1e-9
    assert np.allclose(d[middle], v[middle, 0] - 0.0084, atol=1e-9)
    assert (H._signed_line_distance(v, f, np.ones(len(v)), 0.05) == -0.05).all()  # eğri yok: hep saç


def test_kafadaki_nokta_sac_cizgisine_uzakligini_bilir() -> None:
    """Uzaklık katmandan okunur; katmanın bittiği yerin ötesinde büyümeyi sürdürür (deri saç sayılmaz)."""
    m = o3d.geometry.TriangleMesh.create_sphere(0.1, 60)
    v, f = np.asarray(m.vertices, np.float64), np.asarray(m.triangles, np.int64)
    n = v / 0.1
    line = 0.1 * np.arccos(np.clip(n[:, 1], -1, 1)) - 0.1 * np.pi / 3  # tepeden 60°'ye kadar saç
    keep = (line[f] < 0.006).all(axis=1)
    used, inverse = np.unique(f[keep], return_inverse=True)
    layer = H.HairMesh(
        v[used] + 0.005 * n[used],  # katman kafanın 5 mm üstünde
        inverse.reshape(-1, 3),
        np.zeros((len(used), 3), np.uint8),
        line_distance=line[used],
    )

    out = layer.distance_to_line(v, n)

    on = line < 0.003
    assert np.abs(out[on] - line[on]).max() < 5e-4
    rings = [np.median(out[(line > a) & (line <= a + 0.005)]) for a in np.arange(0.01, 0.08, 0.005)]
    assert out[line > 0.02].min() > 0.012 and (np.diff(rings) > 0).all()


def test_kalinlik_taramanin_derisinden_olculur() -> None:
    """Taramanın alnı modelinkinin 3 mm dışında: fark saç çizgisinin dışında ölçülür, saçın altında söner."""
    m = o3d.geometry.TriangleMesh.create_sphere(0.1, 60)
    v, f = np.asarray(m.vertices, np.float64), np.asarray(m.triangles, np.int64)
    n = v / 0.1
    line = 0.1 * np.arccos(np.clip(n[:, 1], -1, 1)) - 0.1 * np.pi / 3  # tepeden 60°'ye kadar saç
    rng = np.random.default_rng(0)
    d = rng.normal(size=(60000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d = d[np.arccos(np.clip(d[:, 1], -1, 1)) > np.pi / 3 + 0.005]
    points, normals = 0.103 * d, d.copy()
    normals[::7] *= -1.0  # ters bakan nokta (arka yüz) sayılmaz
    points[::7] = 0.095 * d[::7]
    surface = H.HairSurface(v[:0], f[:0], np.zeros((0, 3), np.uint8), skin_points=points, skin_normals=normals)

    gap = H._skin_gap(v, f, n, line, surface)

    assert np.abs(gap[(line > 0.006) & (line < 0.05)] - 0.003).max() < 2e-4
    assert gap[np.abs(line) < 0.002].min() > 2e-3  # çizgide farkın çoğu
    under = line < -0.04
    assert under.sum() > 50 and np.abs(gap[under]).max() < 1e-3
    middle = (line < -0.008) & (line > -0.014)
    assert (gap[middle] > 8e-4).all() and (gap[middle] < 2.7e-3).all()
    surface.skin_normals = None
    assert not H._skin_gap(v, f, n, line, surface).any()  # derinin yönü bilinmiyorsa düzeltme yok


def test_dokusuz_yedekte_saydam_serit_kesilir() -> None:
    v, f = _grid(5, 3)
    alpha = np.where(v[:, 0] < 2.5, 1.0, 0.0).astype(np.float32)
    hair = H.HairMesh(v, f, np.arange(3 * len(v), dtype=np.uint8).reshape(-1, 3), alpha=alpha, head_offset=v)
    solid = hair.opaque()
    assert solid.vertices[:, 0].max() == 2 and len(solid.faces) == 8 and solid.alpha is None
    assert np.array_equal(solid.colors, hair.colors[v[:, 0] < 2.5]) and solid.head_offset is v
    assert solid.opaque() is solid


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


def _textured_hair() -> export.HairData:
    """Üst yarısı opak, altına doğru saydamlaşan küre."""
    v, f = _sphere(0.11, 12)
    alpha = np.clip(v[:, 2] / 0.05 + 0.5, 0.0, 1.0)
    uvs = np.stack([v[:, 0], v[:, 1]], axis=1) / 0.3 + 0.5
    return export.HairData(v, f, np.zeros((len(v), 3), np.uint8), uvs, alpha, _jpeg())


def _accessor(glb: bytes, index: int) -> np.ndarray:
    g = _json(glb)
    acc = g["accessors"][index]
    view = g["bufferViews"][acc["bufferView"]]
    kind = {5126: np.float32, 5125: np.uint32, 5121: np.uint8}[acc["componentType"]]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    start = 20 + struct.unpack_from("<I", glb, 12)[0] + 8 + view["byteOffset"]
    assert acc["count"] * width * np.dtype(kind).itemsize == view["byteLength"]
    return np.frombuffer(glb, kind, acc["count"] * width, start).reshape(-1, width)


def test_glb_dokulu_sacin_yalniz_kenari_saydam() -> None:
    mesh, jpeg, hair = _head_mesh(), _jpeg(), _textured_hair()

    glb = export.glb_bytes(mesh, jpeg, hair)

    g = _json(glb)
    assert g["bufferViews"][:5] == _json(export.glb_bytes(mesh, jpeg))["bufferViews"][:5]
    assert np.allclose(glb_mod.read_glb(glb).vertices, mesh.vertices, atol=1e-6)
    solid, edge = g["meshes"][1]["primitives"]
    assert set(solid["attributes"]) == {"POSITION", "NORMAL", "TEXCOORD_0"}
    assert set(edge["attributes"]) == {"POSITION", "NORMAL", "TEXCOORD_0", "COLOR_0"}
    looks = [g["materials"][p["material"]] for p in (solid, edge)]
    assert [m.get("alphaMode") for m in looks] == [None, "BLEND"] and all(m["doubleSided"] for m in looks)
    for m in looks:  # saçın kendi görüntüsü, kafanınki değil
        texture = g["textures"][m["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
        view = g["bufferViews"][g["images"][texture["source"]]["bufferView"]]
        start = 20 + struct.unpack_from("<I", glb, 12)[0] + 8 + view["byteOffset"]
        assert texture["source"] == 1 and glb[start : start + view["byteLength"]] == hair.texture_jpeg
    parts = [_accessor(glb, p["indices"]).reshape(-1, 3) for p in (solid, edge)]
    assert (hair.alpha[parts[0]] == 1).all() and (hair.alpha[parts[1]] < 1).any(axis=1).all()
    assert len(parts[0]) + len(parts[1]) == len(hair.faces)
    rgba = _accessor(glb, edge["attributes"]["COLOR_0"])
    assert g["accessors"][edge["attributes"]["COLOR_0"]]["normalized"] is True
    assert (rgba[:, :3] == 255).all() and np.allclose(rgba[:, 3] / 255.0, hair.alpha, atol=0.002)
    assert np.allclose(_accessor(glb, solid["attributes"]["TEXCOORD_0"]), hair.uvs, atol=1e-6)


def test_glb_tamamen_opak_dokulu_sac_tek_parca() -> None:
    hair = _textured_hair()
    hair.alpha = None
    g = _json(export.glb_bytes(_head_mesh(), _jpeg(), hair))
    assert len(g["meshes"][1]["primitives"]) == 1 and len(g["materials"]) == 2


def test_zip_dokulu_sac_obj_icerir(tmp_path) -> None:
    jpeg, mesh, hair = _jpeg(), _head_mesh(), _textured_hair()
    path = tmp_path / "export.zip"
    export.write_zip(path, mesh, jpeg, export.glb_bytes(mesh, jpeg, hair), hair)
    with zipfile.ZipFile(path) as zf:
        assert "hair.ply" not in zf.namelist() and zf.read("hair_texture.jpg") == hair.texture_jpeg
        assert b"map_Kd hair_texture.jpg" in zf.read("hair.mtl")
        lines = zf.read("hair.obj").decode().splitlines()
    assert "mtllib hair.mtl" in lines and "usemtl hair" in lines
    v = np.array([ln.split()[1:] for ln in lines if ln.startswith("v ")], float)
    vt = np.array([ln.split()[1:] for ln in lines if ln.startswith("vt ")], float)
    assert v[:, 2].min() > -1e-6 and v[:, 2].max() == pytest.approx(0.11)  # alfa ≥ 0,5 olan üst yarı
    assert np.allclose(vt, np.stack([v[:, 0], -v[:, 1]], 1) / 0.3 + 0.5, atol=1e-5)  # OBJ'de v aşağıdan
    assert sum(ln.startswith("f ") for ln in lines) == (hair.vertices[hair.faces][..., 2] > -1e-9).all(1).sum()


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

    data = load_flame_data()
    v = data.v_template.astype(np.float64)
    f = data.faces.astype(np.int64)
    head_f = f[(f < 3931).all(axis=1)]
    n = H._vertex_normals(v, f)
    center = v[:3931].mean(axis=0)
    rel = v - center
    az = np.degrees(np.arctan2(rel[:, 0], rel[:, 2]))
    el = np.degrees(np.arctan2(rel[:, 1], np.hypot(rel[:, 0], rel[:, 2])))
    # Saç: kafa derisinin 6 mm dışı, kulak hizasının üstünde ve ön yarıda gözlenmiş (arka görülmedi). Tepede orta çizgide
    # güvensiz 5 mm'lik sırt (iki yarının buluştuğu yer); sağ yanda bir bant FLAME'in 2 mm içinde (Yol 1'in kafası taramadan büyük).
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

    line = hair.line_distance
    everywhere = H.signed_distance(hair.vertices.astype(np.float64), v, head_f)
    assert everywhere.min() > H.EDGE_MARGIN_M - 5e-5  # kafa derisinin içine girmez
    assert everywhere[line < -H.EDGE_BAND_M].min() > H.SCALP_MARGIN_M - 1e-4
    # Saç çizgisinin dışındaki şerit kafa derisine iner ve saydamlaşır; açık sınır tam saydamdır
    assert 0.0 < line.max() < H.EDGE_BAND_M and np.median(everywhere[line > 0.004]) < 5e-4
    assert (hair.alpha[line > H.EDGE_FADE_M] < 1e-6).all() and (hair.alpha[H._boundary_vertices(hair.faces)] < 1e-6).all()
    assert (hair.alpha[line < -0.012] == 1).mean() > 0.95  # kulak ve göz kesikleri dışında opak
    keep = line < -H.EDGE_BAND_M
    hv, sd = hair.vertices[keep].astype(np.float64), everywhere[keep]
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
    assert 0.02 < hair.info["observed_inside_share"] < 0.4  # yalnız o bant içeride
    assert (hair.colors == 35).all()  # gözlenen ve dolan renk saçın rengi


@needs_flame
def test_arka_koseler_sacin_altina_iner_yuz_kimildamaz() -> None:
    """Gerçek kafanın arka köşeleri (yön ~135°) şablondan 8 mm içeride, saç onun 2 mm dışında; arkanın ortası ve kulaklar
    taranmadı. Köşeler saçın altına iner, orta onları izler, kulaklar tek parça kayar, yüz ve ön yarı tam yerinde kalır."""
    from app.eval.likeness import REGIONS, flame_region_labels
    from app.pipeline.flame.model import load_flame_data

    data = load_flame_data()
    v, f = data.v_template.astype(np.float64), data.faces.astype(np.int64)
    head_f = f[(f < 3931).all(axis=1)]
    n = H._vertex_normals(v, head_f)
    ears = H._pinna(v, head_f)
    rel = v - v[:3931].mean(axis=0)
    az = np.abs(np.degrees(np.arctan2(rel[:, 0], rel[:, 2])))
    el = np.degrees(np.arctan2(rel[:, 1], np.hypot(rel[:, 0], rel[:, 2])))
    dent = 0.008 * np.exp(-(((az - 135) / 30) ** 2) - ((el - 20) / 45) ** 2)  # Set A'daki gibi geniş
    seen = (el > 0) & (az > 95) & (az < 160) & ~ears
    surf_v, surf_f, _ = H._compact(v + (0.002 - dent)[:, None] * n, head_f[seen[head_f].all(axis=1)])
    bary = np.random.default_rng(0).dirichlet(np.ones(3), size=(len(surf_f), 40))
    points = np.einsum("fkj,fjc->fkc", bary, surf_v[surf_f]).reshape(-1, 3)
    surface = H.HairSurface(
        surf_v,
        surf_f,
        np.full((len(surf_v), 3), 35, np.uint8),
        confidence=np.full(len(surf_v), 0.8),
        points=points,
        point_colors=np.full((len(points), 3), 35, np.uint8),
    )

    offset, info = H.tuck_scalp(surface, v, f)

    size = np.linalg.norm(offset, axis=1)
    face_ids = [REGIONS.index(r) for r in ("alin", "yanak", "burun", "dudak", "goz_cevresi")]
    face = np.isin(flame_region_labels(), face_ids)
    assert not offset[face].any() and not offset[(az < 80) & ~ears].any() and not offset[3931:].any()
    corner = seen & (np.abs(az - 135) < 8) & (np.abs(el - 20) < 12)
    inward = -np.einsum("ij,ij->i", offset, n)[corner]
    wanted = (dent - 0.002 + H.TUCK_CLEARANCE_M)[corner]  # köşede ~7 mm
    assert corner.sum() > 5 and np.median(inward) > 0.6 * np.median(wanted)  # yumuşatma bir kısmını bırakır
    assert (inward < wanted + 5e-4).all()  # gereğinden fazla içeri almaz
    middle = (az > 170) & (el > 0) & (np.arange(len(v)) < 3931)
    # taranmamış orta köşelerin kaymasını sürdürür, aşmaz
    follow = np.median(size[middle]) / np.median(inward)
    assert 0.4 < follow < 1.3 and size[middle].max() < 1.3 * inward.max()
    for side in (v[:, 0] > 0, v[:, 0] <= 0):  # kulak tek parça: her vertex'i aynı kadar
        ear = offset[ears & side]
        assert np.ptp(ear, axis=0).max() < 1e-12 and 0 < np.linalg.norm(ear[0]) < np.median(wanted)
    assert info["tuck_max_mm"] == pytest.approx(size.max() * 1000, abs=0.06)

    def sticks_out(hair: H.HairMesh) -> float:  # katman, köşede gözlenen saçın ne kadar dışında (medyan, m)
        r = surf_v - v[:3931].mean(axis=0)
        at = np.abs(np.abs(np.degrees(np.arctan2(r[:, 0], r[:, 2]))) - 135) < 12
        return -float(np.median(H.signed_distance(surf_v[at], hair.vertices.astype(np.float64), hair.faces)))

    assert sticks_out(H.build_hair(surface, v, f)) > 0.0035
    assert abs(sticks_out(H.build_hair(surface, v + offset, f))) < 0.001


@needs_flame
def test_akla_yatkin_olmayan_kayma_reddedilir(monkeypatch) -> None:
    from app.pipeline.flame.model import load_flame_data

    data = load_flame_data()
    v, f = data.v_template.astype(np.float64), data.faces.astype(np.int64)
    head_f = f[(f < 3931).all(axis=1)]
    rel = v - v[:3931].mean(axis=0)
    back = (np.abs(np.degrees(np.arctan2(rel[:, 0], rel[:, 2]))) > 130) & (rel[:, 1] > 0)
    surf_v, surf_f, _ = H._compact(v - 0.012 * H._vertex_normals(v, head_f), head_f[back[head_f].all(axis=1)])
    surface = H.HairSurface(surf_v, surf_f, np.zeros((len(surf_v), 3), np.uint8))
    assert H.tuck_scalp(surface, v, f)[1]["tuck_max_mm"] > 5  # saç 12 mm içeride: sınırın altında kalır
    monkeypatch.setattr(H, "TUCK_MAX_M", 0.005)
    with pytest.raises(ValueError, match="akla yatkın değil"):
        H.tuck_scalp(surface, v, f)


def _quaternion(rot: np.ndarray) -> np.ndarray:
    """Dönme matrisi → (x, y, z, w)."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(rot).as_quat()


def _scan_folder(work: Path, v: np.ndarray, f: np.ndarray, landmark_noise_m: float = 0.0) -> None:
    """Verilen kafadan sahte tarama iş klasörü: kafa derisinin 6 mm dışında koyu saç, yüzde deri; kendi çerçevesinde
    (başka ölçek, dönme ve öteleme), önünde yarım daire boyunca 9 kamera."""
    import cv2

    from app.pipeline.flame.embedding import load_mp_flame_embedding
    from app.pipeline.scan import align, dense
    from app.pipeline.texture.projection import flame_ear_region

    rng = np.random.default_rng(0)
    turn = cv2.Rodrigues(np.array([0.3, -0.8, 0.2]))[0]
    scale, shift = 0.12, np.array([0.02, -0.05, 0.4])  # kanonik = ölçek · turn · tarama + shift

    def to_scan(x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, np.float64) - shift) @ turn / scale

    head_f = f[(f < 3931).all(axis=1)]
    center = v[:3931].mean(axis=0)
    rel = v - center
    el = np.degrees(np.arctan2(rel[:, 1], np.hypot(rel[:, 0], rel[:, 2])))
    az = np.degrees(np.arctan2(rel[:, 0], rel[:, 2]))
    # kulakta saç yok: kepçenin kıvrımında normal boyunca ötelenen yüzey kafanın içine girer
    is_hair = ((el > 40) | ((el > 0) & (np.abs(az) > 100))) & (np.asarray(flame_ear_region(v)) <= 0.0)
    surf = v + np.where(is_hair, 0.006, 0.0)[:, None] * H._vertex_normals(v, f)
    pts = np.einsum("fkj,fjc->fkc", rng.dirichlet(np.ones(3), size=(len(head_f), 12)), surf[head_f])
    hair_pt = np.repeat(is_hair[head_f].all(axis=1), 12)
    fn = np.cross(surf[head_f[:, 1]] - surf[head_f[:, 0]], surf[head_f[:, 2]] - surf[head_f[:, 0]])
    normal = np.repeat(fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-18), 12, axis=0)
    pts = pts.reshape(-1, 3)
    rgb = np.where(hair_pt[:, None], [40, 30, 25], [205, 150, 125]) / 255.0

    for name in ("sparse_txt", "images", "masks_hair", "dense"):
        (work / name).mkdir()
    (work / "sparse_txt" / "cameras.txt").write_text("1 PINHOLE 400 400 500 500 200 200\n", encoding="utf-8")
    lines, seen_by = [], []
    k = np.array([[500.0, 0, 200], [0, 500.0, 200], [0, 0, 1]])
    for i, yaw in enumerate(np.radians(np.linspace(-90, 90, 9))):
        eye = center + 0.6 * np.array([np.sin(yaw), 0.35, np.cos(yaw)])
        z = (center - eye) / np.linalg.norm(center - eye)
        x = np.cross(z, [0.0, 1.0, 0.0])
        x /= np.linalg.norm(x)
        rot = np.stack([x, np.cross(z, x), z]) @ turn  # tarama → kamera
        t = -rot @ to_scan(eye[None])[0]
        qx, qy, qz, qw = _quaternion(rot)
        lines.append(f"{i + 1} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} 1 f{i}.jpg\n\n")
        cam = dense.ScanCamera(f"f{i}.jpg", rot, t, k, np.zeros(4), 400, 400)
        towards = eye - pts
        seen = np.einsum("ij,ij->i", normal, towards) > 0.2 * np.linalg.norm(towards, axis=1)
        seen_by.append(seen)
        mask = np.zeros((400, 400), np.uint8)
        px, ok = dense.frame_projection(to_scan(pts[seen & hair_pt]), cam)
        for u, w in np.round(px[ok]).astype(int):
            cv2.circle(mask, (int(u), int(w)), 3, 255, -1)
        cv2.imwrite(str(work / "masks_hair" / f"f{i}.jpg.png"), mask)
    (work / "sparse_txt" / "images.txt").write_text("".join(lines), encoding="utf-8")

    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(to_scan(pts)))
    cloud.colors = o3d.utility.Vector3dVector(rgb)
    for name in ("head.ply", "fused.ply"):
        o3d.io.write_point_cloud(str(work / "dense" / name), cloud)
    lists = [np.flatnonzero(row) for row in np.stack(seen_by, axis=1)]
    body = b"".join(np.array([len(x), *x], "<u4").tobytes() for x in lists)
    (work / "dense" / "fused.ply.vis").write_bytes(np.array([len(lists)], "<u8").tobytes() + body)
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(to_scan(surf)), o3d.utility.Vector3iVector(head_f)
    )
    o3d.io.write_triangle_mesh(str(work / "dense" / H.POISSON_FILE), mesh)

    emb = load_mp_flame_embedding()
    lm = np.full((478, 3), np.nan)
    at = emb.evaluate_numpy(v, f)
    lm[emb.mp_indices] = to_scan(at + rng.normal(scale=landmark_noise_m, size=at.shape))
    align.ScanLandmarks(lm, np.zeros(478), np.full(478, 9), 9).save(work / align.LANDMARKS_FILE)


@needs_flame
def test_tarama_klasorunden_sac_kafanin_cercevesinde(tmp_path) -> None:
    from app.pipeline.flame.model import load_flame_data

    data = load_flame_data()
    v, f = data.v_template.astype(np.float64), data.faces.astype(np.int64)
    before = v.copy()
    _scan_folder(tmp_path, v, f)

    hair = H.scan_hair(tmp_path, v, f)

    assert np.array_equal(v, before)  # verilen kafa değişmez
    # saç her yerde dışarıda: arka köşeler yerinde (saç çizgisinde en çok TUCK_CLEARANCE_M)
    assert hair.head_offset.shape == v.shape and np.abs(hair.head_offset).max() <= H.TUCK_CLEARANCE_M
    assert hair.info["align_residual_mm"] < 0.1 and hair.info["observed_inside_share"] < 0.01
    hv = hair.vertices.astype(np.float64)
    sd = H.signed_distance(hv, v, f[(f < 3931).all(axis=1)])
    assert sd.min() > H.EDGE_MARGIN_M - 5e-5
    assert hair.alpha.max() == 1 and hair.scan is not None and hair.scan[0] == tmp_path
    assert [view.name for view in hair.scan[1]] == [f"f{i}.jpg" for i in range(9)]
    rel = hv - v[:3931].mean(axis=0)
    top = np.degrees(np.arctan2(rel[:, 1], np.hypot(rel[:, 0], rel[:, 2]))) > 60
    assert top.sum() > 50 and np.median(sd[top]) == pytest.approx(0.006, abs=0.001)  # taramanın saçı
    assert np.abs(hair.colors.astype(int) - [40, 30, 25]).max() <= 3


@needs_flame
def test_baska_kisinin_taramasi_kullanilmaz(tmp_path) -> None:
    from app.pipeline.flame.model import load_flame_data

    data = load_flame_data()
    f = data.faces.astype(np.int64)
    shapes = data.shapedirs[:, :, :300].astype(np.float64)
    person, other = (  # FLAME'in şekil uzayından iki ayrı kişi
        data.v_template.astype(np.float64) + shapes @ np.random.default_rng(k).normal(size=300)
        for k in (0, 1)
    )
    _scan_folder(
        tmp_path, person, f, landmark_noise_m=0.0013
    )  # MediaPipe gibi: noktalar yüzeyden ~2 mm sapar
    assert 1.5 < H.scan_hair(tmp_path, person, f).info["align_residual_mm"] < 2.5  # kendi kafası geçer
    with pytest.raises(ValueError, match="hizalanamadı"):
        H.scan_hair(tmp_path, other, f)
