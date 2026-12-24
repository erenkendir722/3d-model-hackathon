"""Saç katmanının dokusu (scan/hair_texture.py, Faz 2.8), sentetik geometri ve karelerle. Yüz verisi KULLANMAZ."""

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.pipeline.scan import hair as H
from app.pipeline.scan import hair_texture as T
from app.pipeline.scan.views import ScanView, sample_map
from app.pipeline.texture.projection import Camera, Visibility

cv2 = pytest.importorskip("cv2")
o3d = pytest.importorskip("open3d")

RADIUS = 0.1
WIDTH, HEIGHT = 600, 800
K = np.array([[1500.0, 0.0, 300.0], [0.0, 1500.0, 400.0], [0.0, 0.0, 1.0]])
DIST = np.array([0.08, -0.05, 0.001, -0.001])


def _cap(resolution: int = 60, below: float = -0.03) -> tuple[np.ndarray, np.ndarray]:
    """Başın üstünü ve arkasını saran küre parçası (saç katmanı gibi tek açık yüzey)."""
    m = o3d.geometry.TriangleMesh.create_sphere(RADIUS, resolution)
    v, f = np.asarray(m.vertices, np.float64), np.asarray(m.triangles, np.int64)
    keep = (v[:, 1] > below) & ~((v[:, 2] > 0.05) & (v[:, 1] < 0.05))
    v, f, _ = H._compact(v, f[keep[f].all(axis=1)])
    return v, f


def _view(yaw_deg: float, pitch_deg: float, name: str, dist: np.ndarray = DIST) -> ScanView:
    yaw, pitch = np.radians([yaw_deg, pitch_deg])
    eye = 0.6 * np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
    z = -eye / np.linalg.norm(eye)
    x = np.cross([0.0, -1.0, 0.0], z)
    x /= np.linalg.norm(x)
    rot = np.stack([x, np.cross(z, x), z])
    return ScanView(Camera(name, K, rot, -rot @ eye, WIDTH, HEIGHT), dist)


def _pattern(p: np.ndarray) -> np.ndarray:
    """Konumun rengi (0–255): 9 mm'lik çizgiler ve yavaş değişen ton."""
    stripe = 30.0 * np.sin(2 * np.pi * p[..., 0] / 0.009)
    base = np.stack([90 + 400 * p[..., 0], 80 + 300 * p[..., 1], 70 + 300 * p[..., 2]], axis=-1)
    return np.clip(base + stripe[..., None], 0, 255)


def _render(view: ScanView) -> tuple[np.ndarray, np.ndarray]:
    """Kürenin bozulmalı karesi (RGB) ve baş maskesi."""
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    px = np.stack([xs.ravel(), ys.ravel()], axis=1)[:, None]
    ray = cv2.undistortPoints(px, K, view.dist, None, None)[:, 0]
    d = np.concatenate([ray, np.ones((len(ray), 1))], axis=1) @ view.cam.R
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    c = view.cam.center
    b = d @ c
    disc = b**2 - (c @ c - RADIUS**2)
    hit = disc > 0
    p = c + (-b - np.sqrt(np.maximum(disc, 0.0)))[:, None] * d
    rgb = np.where(hit[:, None], _pattern(p), 255.0)
    return rgb.reshape(HEIGHT, WIDTH, 3).astype(np.uint8), hit.reshape(HEIGHT, WIDTH)


def _scan_folder(work: Path, views: list[ScanView]) -> None:
    for name in ("images", "masks"):
        (work / name).mkdir()
    for view in views:
        rgb, hit = _render(view)
        cv2.imwrite(str(work / "images" / view.name), rgb[..., ::-1])
        cv2.imwrite(str(work / "masks" / f"{view.name}.png"), hit.astype(np.uint8) * 255)


def _hair(v: np.ndarray, f: np.ndarray, **kw) -> H.HairMesh:
    return H.HairMesh(v.astype(np.float32), f, np.zeros((len(v), 3), np.uint8), **kw)


def _rgb(jpeg: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))


def test_acilim_tek_parca_ters_ucgensiz() -> None:
    v, f = _cap()
    atlas = T.polar_atlas(v, f)
    area = T._signed_uv_area(atlas.uvs.astype(np.float64), f)
    assert (area * np.sign(area.sum()) > 0).all()
    assert atlas.uvs.min() >= 0.0 and atlas.uvs.max() <= 1.0 and np.array_equal(atlas.vmapping, np.arange(len(v)))
    # texel yoğunluğu yüzeyin her yerinde yakın: en seyrek ve en sık %5 arasında en çok 4 kat
    density = np.abs(area) / (2.0 * H.face_areas(v, f))
    low, high = np.percentile(density, [5, 95])
    assert high / low < 4.0


def test_kareler_yuzeyi_birlikte_goren_ve_net_olanlar(tmp_path) -> None:
    v, f = _cap()
    n = (v / RADIUS).astype(np.float64)
    vis = Visibility(v.astype(np.float32), f)
    around = [_view(yaw, 25.0, f"k{i:02d}.jpg") for i, yaw in enumerate(range(0, 360, 15))]
    twin = [_view(yaw, 25.0, f"bulanik{i}.jpg") for i, yaw in enumerate(range(0, 360, 15))]
    chosen = T.choose_frames(v, f, n, twin + around, vis, {t.name: 0.4 for t in twin})
    assert 3 <= len(chosen) <= 12 and all(c.name.startswith("k") for c in chosen)

    assert T.frame_sharpness(tmp_path) == {}
    frames = ",".join(f'{{"file": "k{i}.jpg", "sharpness": {1 if i == 9 else 10}}}' for i in range(20))
    (tmp_path / "frames.json").write_text(f'{{"frames": [{frames}]}}', encoding="utf-8")
    sharp = T.frame_sharpness(tmp_path)
    assert sharp["k9.jpg"] == T.SHARPNESS_RANGE[0] and sharp["k3.jpg"] == 1.0


def test_doku_karelerdeki_deseni_yerine_koyar(tmp_path) -> None:
    v, f = _cap()
    views = [_view(yaw, 30.0, f"k{i}.png") for i, yaw in enumerate(range(0, 360, 40))]
    _scan_folder(tmp_path, views)
    hair = _hair(v, f, scan=(tmp_path, views), line_distance=np.full(len(v), -0.02))
    head = o3d.geometry.TriangleMesh.create_sphere(0.95 * RADIUS, 40)

    uvs, jpeg, info = T.texture_hair(hair, np.asarray(head.vertices), np.asarray(head.triangles), 2048)

    texture = _rgb(jpeg).astype(np.float32)
    size = round(2048 * T.SIZE_SHARE)
    assert texture.shape == (size, size, 3) and uvs.shape == (len(v), 2)
    got = sample_map(texture, uvs * size - 0.5)
    inner = np.ones(len(v), bool)
    inner[H._boundary_vertices(f)] = False
    # Yavaş değişen ton ışık sayılıp kaldırılır (hair_target); aranan, 9 mm'lik çizgilerin yeridir. Başın her
    # yanında ayrı bakılır: 1 mm kayma benzerliği 0,77'ye düşürür
    assert np.abs(np.median(got - _pattern(v), axis=0)).max() < 10.0
    x, y, z = v.T / RADIUS
    slow = np.stack([np.ones(len(v)), x, y, z, x * x, y * y, x * y, y * z, x * z], axis=1)
    stripe = np.sin(2.0 * np.pi * v[:, 0] / 0.009)
    around = np.degrees(np.arctan2(x, z))
    for start in range(-180, 180, 60):
        part = inner & (around >= start) & (around < start + 60)
        rest = got[part].mean(axis=1)
        rest = rest - slow[part] @ np.linalg.lstsq(slow[part], rest, rcond=None)[0]
        assert part.sum() > 150 and np.corrcoef(rest, stripe[part])[0, 1] > 0.9, start
    assert info["seen_share"] > 0.98 and 4 <= info["frames"] <= 9


def test_taramasiz_ya_da_karesiz_doku_istisna(tmp_path) -> None:
    v, f = _cap(20)
    with pytest.raises(ValueError, match="kareleri yok"):
        T.texture_hair(_hair(v, f), v[:0], f[:0], 256)
    below = _view(0.0, -80.0, "alt.png")  # başın altından: katmanı görmez
    with pytest.raises(RuntimeError, match="gören tarama karesi yok"):
        T.texture_hair(_hair(v, f, scan=(tmp_path, [below])), v * 0.9, f, 256)
    front = _view(20.0, 40.0, "yok.png")
    with pytest.raises(RuntimeError, match="okunamadı"):
        T.texture_hair(_hair(v, f, scan=(tmp_path, [front])), v * 0.9, f, 256)


def _stripes(size: int) -> np.ndarray:
    """Halka boyunca çizgili (saç gibi ortadan çevreye uzanan) gri doku."""
    ys, xs = np.mgrid[0:size, 0:size]
    a = np.arctan2(0.5 - (ys + 0.5) / size, (xs + 0.5) / size - 0.5)
    gray = 60.0 + 20.0 * np.sin(180 * a)
    return np.repeat(gray[..., None], 3, axis=2).astype(np.uint8)


def test_gorulmeyen_yer_ayni_halkanin_ayrintisiyla_dolar(monkeypatch) -> None:
    monkeypatch.setattr(T, "WORK_SIZE", 512)
    size = 1024
    ys, xs = np.mgrid[0:size, 0:size]
    r = np.hypot((xs + 0.5) / size - 0.5, (ys + 0.5) / size - 0.5)
    unseen = xs > 0.65 * size
    texture = _stripes(size)
    texture[unseen] = 0  # görülmeyen yerin kendi rengi yanlış
    quality = np.where(unseen, 0.0, 0.9).astype(np.float32)
    inside = cv2.resize((r < T.ATLAS_RADIUS).astype(np.uint8), (512, 512)) > 0

    out = T.mirror_fill(texture, quality, inside, None, 1e-4)

    deep = unseen & (r > 0.25) & (r < 0.45) & (xs > 0.72 * size)
    assert np.median(out[deep]) == pytest.approx(60, abs=6)  # kaba renk çevreninki
    seen = ~unseen & (r > 0.25) & (r < 0.45) & (xs < 0.55 * size)
    assert out[deep].std() > 0.6 * texture[seen].std()  # çizgiler sürüyor
    assert np.array_equal(out[xs < 0.55 * size], texture[xs < 0.55 * size])  # görülen yer aynen
    # kaba renk verilirse görülmeyen yer onu, görülen yerin çizgileriyle alır
    low = np.full((512, 512, 3), 60.0, np.float32)
    low[:, int(0.65 * 512) :] = 90.0
    given = T.mirror_fill(texture, quality, inside, low, 1e-4)
    assert np.median(given[deep]) == pytest.approx(90, abs=6) and given[deep].std() > 0.6 * texture[seen].std()
    # tepesi hiç görülmemişse (halkada kaynak yok) ayrıntı komşu halkalardan gelir, düz kalmaz
    crown = r < 0.12
    even = np.full((512, 512, 3), 60.0, np.float32)
    bald = T.mirror_fill(_stripes(size), np.where(crown, 0.0, 0.9).astype(np.float32), inside, even, 1e-4)
    middle = (r > 0.03) & (r < 0.08) & (xs < 0.6 * size)
    assert np.median(bald[middle]) == pytest.approx(60, abs=6) and bald[middle].std() > 0.5 * texture[seen].std()
    # her yer görülmüşse ya da hiçbir yer görülmemişse dokunulmaz
    assert T.mirror_fill(texture, np.ones_like(quality), inside, low, 1e-4) is texture
    assert T.mirror_fill(texture, np.zeros_like(quality), inside, low, 1e-4) is texture


def _lab(rgb: list[int]) -> np.ndarray:
    return cv2.cvtColor(np.array([[rgb]], np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0, 0].astype(np.float64)


def _write_frames(work: Path, views: list[ScanView], color) -> None:
    """Küreyi gösteren kareler; color: (noktalar, bakış kosinüsü) → sRGB 0–255."""
    for name in ("images", "masks"):
        (work / name).mkdir()
    for view in views:
        ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
        d = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], axis=1) @ np.linalg.inv(K).T @ view.cam.R
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        b = d @ view.cam.center
        disc = b**2 - (view.cam.center @ view.cam.center - RADIUS**2)
        hit = disc > 0
        p = view.cam.center + (-b - np.sqrt(np.maximum(disc, 0.0)))[:, None] * d
        rgb = np.where(hit[:, None], color(p, -np.einsum("ij,ij->i", p / RADIUS, d)), 255.0)
        image = np.clip(rgb, 0, 255).reshape(HEIGHT, WIDTH, 3).astype(np.uint8)
        cv2.imwrite(str(work / "images" / view.name), image[..., ::-1])
        cv2.imwrite(str(work / "masks" / f"{view.name}.png"), hit.reshape(HEIGHT, WIDTH).astype(np.uint8) * 255)


def test_kaba_renk_dik_bakistan_siyrilan_yer_parlamaz(tmp_path, monkeypatch) -> None:
    """Saç yandan bakınca parlar. Kaba renk dik bakanlarınkidir; hep sıyrılarak görülen tepe veri sayılmaz."""
    monkeypatch.setattr(T, "COARSE_BIAS_MIN", 50)
    v, f = _cap(60)
    n = v / RADIUS
    views = [_view(yaw, 10.0, f"k{i}.png", np.zeros(4)) for i, yaw in enumerate(range(0, 360, 20))]

    def shiny(p: np.ndarray, cos: np.ndarray) -> np.ndarray:
        return np.array([60.0, 50.0, 45.0]) + 130.0 * np.clip(1.0 - cos, 0.0, 1.0)[:, None]

    _write_frames(tmp_path, views, shiny)
    vis = Visibility(v.astype(np.float32), f)
    color, trust = T.coarse_color(v, n, tmp_path, views, vis, None)

    side = (np.abs(v[:, 1]) < 0.03) & (v[:, 2] < 0.0)
    top = n[:, 1] > 0.97  # yükseklik 10°: tepeye bakış en çok 0,4
    want = _lab([60, 50, 45])
    assert (trust[side] > T.COARSE_MIN_FRAMES).all() and (trust[top] < T.COARSE_MIN_FRAMES).all()
    # kayma düzeltmesi olmasa 0,4–0,8 kosinüslü kareler rengi ~10 L* açardı
    assert np.median(color[side, 0]) == pytest.approx(want[0], abs=6.0)
    slanted = (n[:, 1] > 0.6) & (n[:, 1] < 0.75) & (trust > T.COARSE_MIN_FRAMES)
    assert slanted.sum() > 20
    assert abs(np.median(color[slanted, 0]) - np.median(color[side, 0])) < 5.0


def test_fotograf_dogrusu_aykiriya_dayanir_egimi_sinirli() -> None:
    rng = np.random.default_rng(0)
    x = np.stack([rng.uniform(5, 60, 2000), rng.uniform(-2, 8, 2000), rng.uniform(0, 15, 2000)], axis=1)
    y = np.stack([8.0 + 0.8 * x[:, 0], 1.0 + 0.7 * x[:, 1], 0.2 * x[:, 2]], axis=1) + rng.normal(0, 0.3, x.shape)
    shine = rng.random(2000) < 0.15
    y[shine, 0] += 35.0  # fotoğraftaki parlama
    line = T.photo_line(x, y, np.ones(2000))
    assert line[0] == pytest.approx([8.0, 0.8], abs=0.4) and line[1] == pytest.approx([1.0, 0.7], abs=0.1)
    assert line[2, 1] == T.TONE_SLOPE[0]  # eğim 0,2: sınırda durur, ortalama yine tutar
    middle = np.median(x[:, 2])
    assert line[2, 0] + line[2, 1] * middle == pytest.approx(0.2 * middle, abs=0.5)


def _target_scene(root: list[float], skin: list[float]):
    """Yukarısı saç olan kubbe: çizgiye uzaklık (+ dışarıda), derinin gerçek payı (çizgide 0,6, 30 mm içeride 0) ve
    ışıksız gerçek renk."""
    v, f = _cap(60)
    line = -v[:, 1]
    inside = 1.0 - H._smoothstep(0.5 * line / T.TONE_LINE_M + 0.5)
    bare = 0.6 * np.clip(1.0 + line / 0.03, 0.0, 1.0)
    truth = np.array(root) + bare[:, None] * (np.array(skin) - np.array(root))
    under = np.tile(np.array(skin, np.float64), (len(v), 1))
    return v, f, line, inside, bare, truth, under


@pytest.mark.parametrize(
    ("root", "skin"),
    [([18.0, 1.5, 2.0], [58.0, 10.0, 19.0]), ([35.0, 7.0, 14.0], [66.0, 12.0, 20.0]), ([58.0, 4.0, 21.0], [64.0, 12.0, 18.0])],
    ids=["siyah", "kahverengi", "sari"],
)
def test_sac_hedefinde_isik_kalmaz_gorunen_deri_kalir(root, skin) -> None:
    """Saçın bir yanı parlak, öbür yanı gölgede: hedefte kök rengi her yerde aynıdır, çizgiye yakın seyrek saçın deri
    rengi kalır."""
    v, f, line, inside, bare, truth, under = _target_scene(root, skin)
    light = 11.0 * v[:, 0] / np.abs(v[:, 0]).max()
    noise = np.random.default_rng(0).normal(0.0, 0.5, (len(v), 3))
    color = truth + noise + light[:, None] * [1.0, 0.05, 0.05]

    target, share, info = T.hair_target(v, f, inside, line, color, np.full(len(v), 10.0), under)

    deep = line < -0.045
    assert np.ptp(color[deep, 0]) > 18 and np.ptp(target[deep, 0]) < 8  # deriye yakın açıklığın bir payı kalabilir
    assert (np.abs(target[deep] - truth[deep]).max(axis=0) < [8.0, 2.0, 2.0]).all()
    near = (line < -0.004) & (line > -0.010)
    gap = float(np.linalg.norm(np.array(skin) - np.array(root)))
    assert np.linalg.norm(np.median(target[near] - truth[near], axis=0)) < 0.2 * gap + 1.0
    assert abs(np.median(share[near]) - np.median(bare[near])) < 0.2 and np.median(share[deep]) < 0.1
    assert np.abs(np.array(info["root_lab"]) - root).max() < 4.0


def test_sac_cizgisinin_gecisi_yayilmaz() -> None:
    """Alnın çizgisi: saç son 10 mm'ye kadar koyu, ama derinin rengi (a*, b*) 20 mm'den başlayarak karışıyor. Deri payı
    renkten fazla çıkar; hedef yine de karelerin gördüğü parlaklıktır (alın soluk görünmez)."""
    v, f, line, inside, *_ = _target_scene([20.0, 1.0, 1.0], [65.0, 12.0, 20.0])
    under = np.tile([65.0, 12.0, 20.0], (len(v), 1))
    dark = np.clip(1.0 + line / 0.010, 0.0, 1.0)[:, None]
    warm = np.clip(1.0 + line / 0.020, 0.0, 1.0)[:, None]
    truth = np.array([20.0, 1.0, 1.0]) + np.hstack([dark, warm, warm]) * [32.0, 8.0, 13.0]
    dim = np.array([5.0, 0.0, 0.0])  # bütün saç aynı gölgede
    target, _, _ = T.hair_target(v, f, inside, line, truth - dim, np.full(len(v), 10.0), under)
    for depth in (0.005, 0.008, 0.012, 0.016):
        here = np.abs(line + depth) < 0.0015
        assert here.sum() > 10 and np.median(target[here, 0] - truth[here, 0] + dim[0]) == pytest.approx(0, abs=3.0)


def test_sac_hedefi_kir_saci_silmez() -> None:
    """Işığın açıklayamayacağı kadar açık bölge (kır şakak) açık kalır."""
    v, f, line, inside, _, truth, under = _target_scene([18.0, 1.5, 2.0], [58.0, 10.0, 19.0])
    grey = v[:, 0] > 0.06
    color = np.where(grey[:, None], [58.0, 0.0, 2.0], truth)
    target, _, _ = T.hair_target(v, f, inside, line, color, np.full(len(v), 10.0), under)
    middle = (v[:, 0] > 0.075) & (line < -0.02)
    assert np.median(target[middle, 0]) > 50 and np.abs(np.median(target[middle, 1:], axis=0) - [0.0, 2.0]).max() < 3
    assert np.abs(np.median(target[(v[:, 0] < 0.02) & (line < -0.045), 0]) - 18.0) < 3


def test_sac_hedefi_fotograf_tonunda_gorulmeyende_sac_rengi() -> None:
    """Video fotoğraftan koyu ve soluksa hedef fotoğrafın tonundadır. Hiçbir karenin dik görmediği yerde saçın rengi
    ve çizgiye doğru görülen yerdeki geçiş kalır; derinin rengi bilinmiyorsa pay 0'dır."""
    v, f, line, inside, _, truth, under = _target_scene([22.0, 2.0, 4.0], [60.0, 10.0, 19.0])
    video = (truth - [8.0, 1.0, 1.0]) / [1.2, 1.1, 1.1]
    unseen = v[:, 2] < -0.03
    color, trust = np.where(unseen[:, None], 0.0, video), np.where(unseen, 0.0, 10.0)
    at = np.flatnonzero(~unseen & (inside > 0.5))
    photos = [("front", at, truth[at], np.ones(len(at)))]

    target, share, info = T.hair_target(v, f, inside, line, color, trust, under, photos)

    assert info["coarse_share"] < 0.95 and len(info["photo_line"]) == 3
    deep = ~unseen & (line < -0.045)
    assert np.abs(np.median(target[deep] - truth[deep], axis=0)).max() < 1.5
    away = (v[:, 2] < -0.075) & (line < -0.045)
    assert away.any() and np.abs(target[away] - np.array(info["root_lab"])).max() < 3.0 and share[away].max() < 0.1
    edge = (v[:, 2] < -0.075) & (np.abs(line + 0.008) < 0.003)  # görülmeyen saçın kenarı kök renginde kesilmez
    assert edge.any() and np.abs(np.median(target[edge] - truth[edge], axis=0)).max() < 5.0
    plain, none, info = T.hair_target(v, f, inside, line, color, trust)
    assert "photo_line" not in info and not none.any()
    assert np.abs(np.median(plain[deep] - video[deep], axis=0)).max() < 1.5
    with pytest.raises(RuntimeError, match="dik gören"):
        T.hair_target(v, f, inside, line, color, np.zeros(len(v)))


def test_kisa_sacta_renk_en_derin_paydan() -> None:
    """Hiçbir yeri çizgiden ROOT_DEEP_M içeride olmayan saçta kök rengi en içerideki payın medyanıdır."""
    v, f, line, inside, _, truth, _ = _target_scene([20.0, 2.0, 3.0], [60.0, 10.0, 19.0])
    short = 0.2 * line  # en derin yeri ~2 cm
    _, _, info = T.hair_target(v, f, inside, short, truth, np.full(len(v), 10.0))
    assert np.abs(np.array(info["root_lab"]) - [20.0, 2.0, 3.0]).max() < 2.0


def test_tel_karsitligi_her_yerde_ayni_duzeye_gelir(monkeypatch) -> None:
    """Dokunun yarısı soluk, yarısı canlı: ikisi ortak düzeye gelir, kaba renk değişmez, deri görünen yer daha
    karşıt kalır; saçın dışı aynen kalır."""
    monkeypatch.setattr(T, "WORK_SIZE", 256)
    size, texel_m = 1024, 1.2e-4
    noise = cv2.GaussianBlur(np.random.default_rng(0).normal(0.0, 1.0, (size, size)).astype(np.float32), (0, 0), 1.5)
    noise /= noise.std()
    strength = np.where(np.arange(size) < size // 2, 3.0, 14.0)[None]
    texture = np.clip(80.0 + strength * noise, 0, 255)[..., None].repeat(3, axis=2).round().astype(np.uint8)
    hair_map = np.ones((256, 256), np.float32)
    hair_map[:40] = 0.0
    bare = np.zeros((256, 256), np.float32)
    bare[200:] = 1.0

    low = np.full((256, 256, 3), 80.0, np.float32)
    out = T.even_detail(texture, hair_map, bare, texel_m, low)

    np.testing.assert_array_equal(out[:100], texture[:100])
    row, thin = slice(330, 640), slice(880, 1000)
    left, right = slice(60, 420), slice(600, 960)
    before = texture[row, right].std() / texture[row, left].std()
    after = out[row, right].std() / out[row, left].std()
    assert before > 4.0 and 0.8 < after < 1.25
    assert abs(out[row, left].mean() - 80.0) < 2.0 and abs(out[row, right].mean() - 80.0) < 2.0
    assert 1.5 < out[thin, right].std() / out[row, right].std() < 2.5
    empty = T.even_detail(texture, np.zeros((256, 256), np.float32), bare, texel_m, low)
    np.testing.assert_array_equal(empty, texture)
    # koyudan açığa 3 mm'lik geçiş (saç çizgisi) tel sayılmaz, dik kalır
    ramp = 60.0 + 110.0 * H._smoothstep((np.arange(size) - 500) / 25.0)
    edged = np.clip(ramp[None, :, None] + 4.0 * noise[..., None], 0, 255).repeat(3, axis=2).round().astype(np.uint8)
    coarse = cv2.resize(ramp[None].astype(np.float32), (256, 1), interpolation=cv2.INTER_AREA)
    coarse = np.broadcast_to(coarse[..., None], (256, 256, 3)).astype(np.float32)
    kept = T.even_detail(edged, np.ones_like(hair_map), np.zeros_like(bare), texel_m, coarse).astype(float)
    assert np.abs(kept.mean(axis=(0, 2)) - edged.astype(float).mean(axis=(0, 2))).max() < 3.0


def test_kaba_ton_sacta_hedefe_disarida_kafanin_rengine_gider(monkeypatch) -> None:
    """Saçta kaba renk hedefinkidir, ayrıntı kalır; çizginin dışındaki şerit altındaki kafanın dokusuna uyar."""
    monkeypatch.setattr(T, "WORK_SIZE", 512)
    v, f = _cap(80)
    atlas = T.polar_atlas(v, f)
    line = -v[:, 1]  # yukarısı saç
    share = 1.0 - H._smoothstep(0.5 * line / T.TONE_LINE_M + 0.5)
    size = 1024
    raster = atlas.raster(size)
    at = np.einsum("mk,mkc->mc", raster.bary, v[f[raster.tri_id]])
    texture = np.zeros((size * size, 3), np.uint8)
    hair_side = at[:, 1:2] > 0.0
    base = np.where(hair_side, [70.0, 60.0, 55.0], [190.0, 150.0, 130.0])
    base = np.where(hair_side & (at[:, 2:3] < -0.05), [140.0, 135.0, 130.0], base)  # tek karenin parlaması
    texture[raster.texel_index] = np.clip(base + 12.0 * np.sin(at[:, :1] / 2e-4), 0, 255)
    texture = texture.reshape(size, size, 3)
    quality = np.zeros(size * size, np.float32)
    quality[raster.texel_index] = 0.9
    texel_m = float(np.sqrt(H.face_areas(v, f).sum() / len(raster.texel_index)))
    want_hair, want_skin = _lab([45, 38, 34]), [170.0, 120.0, 100.0]
    target = np.tile(want_hair, (len(v), 1))
    skin = np.broadcast_to(np.array(want_skin, np.float32), (512, 512, 3))
    hair = _hair(v, f, line_distance=line)

    out, low = T.level_tone(texture, quality.reshape(size, size), hair, atlas, share, texel_m, target, skin)

    lab = cv2.cvtColor(out.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab).reshape(-1, 3)[raster.texel_index]
    inner, outer = at[:, 1] > 0.015, (at[:, 1] < -0.008) & (at[:, 1] > -0.02)
    shiny = inner & (at[:, 2] < -0.07)
    for here in (inner & (at[:, 2] > 0.0), shiny):  # parlama da hedefe iner
        assert np.abs(np.median(lab[here], axis=0) - want_hair).max() < 2.0
    assert np.abs(np.median(lab[outer], axis=0) - _lab(want_skin)).max() < 2.0
    before = cv2.cvtColor(texture.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab).reshape(-1, 3)[raster.texel_index]
    front = inner & (at[:, 2] > 0.0)
    ratio = (want_hair[0] + 16.0) / (_lab([70, 60, 55])[0] + 16.0)
    assert lab[front, 0].std() == pytest.approx(ratio * before[front, 0].std(), rel=0.2)  # karşıtlık tonla ölçeklenir
    assert low.shape == (512, 512, 3) and np.isfinite(low).all()
    # kafanın dokusu yoksa şeridin rengi değişmez
    kept, _ = T.level_tone(texture, quality.reshape(size, size), hair, atlas, share, texel_m, target, None)
    diff = np.abs(kept.astype(int) - texture).reshape(-1, 3)[raster.texel_index]
    assert diff[at[:, 1] < -0.01].max() <= 2


def test_kafanin_dokusu_en_yakin_yerinden_okunur() -> None:
    v, f = _cap(40)
    atlas = T.polar_atlas(v, f)
    size = 512
    raster = atlas.raster(size)
    at = np.einsum("mk,mkc->mc", raster.bary, v[f[raster.tri_id]])
    texture = np.zeros((size * size, 3), np.uint8)
    texture[raster.texel_index] = np.clip(128.0 + 1000.0 * at, 0, 255)
    inner = np.setdiff1d(np.arange(len(v)), H._boundary_vertices(f))
    got = T.head_colors(1.05 * v[inner], v, f, texture.reshape(size, size, 3), atlas)
    assert np.abs(got - np.clip(128.0 + 1000.0 * v[inner], 0, 255)).max() < 4.0


def test_fotograf_rengi_sinifina_gore_ve_dik_bakandan() -> None:
    v, f = _cap(60)
    n = v / RADIUS
    vis = Visibility(v.astype(np.float32), f)
    front, side = _view(10.0, 20.0, "front", np.zeros(4)).cam, _view(90.0, 20.0, "left90", np.zeros(4)).cam
    images, masks = [], {}
    for cam, hair_rgb in ((front, [70, 60, 50]), (side, [30, 25, 20])):
        ys = np.mgrid[0:HEIGHT, 0:WIDTH][0]
        hair = ys < HEIGHT // 2 - 40
        images.append((cam, np.where(hair[..., None], hair_rgb, [200, 160, 140]).astype(np.uint8)))
        masks[cam.view] = SimpleNamespace(hair=hair, person=np.ones_like(hair), face_skin=~hair, body_skin=None)
    video = Camera("video_1", front.K, front.R, front.t, WIDTH, HEIGHT)
    masks["video_1"] = masks["front"]
    images.append((video, np.zeros((HEIGHT, WIDTH, 3), np.uint8)))  # video karesi sayılmaz

    color, weight = T.photo_colors(v, n, images, masks, vis, "hair")

    # bakış kosinüsü birine > 0,75, öbürüne < 0,17 (sayılmaz)
    from_front = (n @ front.center > 0.45) & (n @ side.center < 0.1) & (v[:, 1] > 0.06)
    from_side = (n @ side.center > 0.45) & (n @ front.center < 0.1) & (v[:, 1] > 0.06)
    assert from_front.sum() > 5 and from_side.sum() > 5
    assert np.abs(color[from_front] - _lab([70, 60, 50])).max() < 2.0
    assert np.abs(color[from_side] - _lab([30, 25, 20])).max() < 2.0
    samples = T.photo_samples(v, n, images, masks, vis, "hair", 1.0)
    assert [name for name, *_ in samples] == ["front", "left90"]
    at_front = np.isin(samples[0][1], np.flatnonzero(from_front))
    cos = np.einsum("ij,ij->i", front.center - v, n) / np.linalg.norm(front.center - v, axis=1)
    assert np.allclose(samples[0][3][at_front], cos[samples[0][1][at_front]], atol=1e-6)  # ağırlık bakış^1
    behind = n[:, 2] < -0.5
    assert (weight[behind & (n[:, 0] < -0.3)] == 0).all()
    assert T.photo_colors(v, n, images, masks, vis, "skin")[1][v[:, 1] > 0.08].max() == 0
