"""FLAME yükleyici, gömme önbelleği, pivot ve video kare seçimi için duman testleri.

FLAME .pkl kayıtlı indirmedir ve repoda yoktur: ona ihtiyaç duyan testler dosya yoksa atlanır.
Yüz görüntüsü kullanılmaz.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import get_settings
from app.pipeline.flame import embedding, model
from app.pipeline.flame.model import FLAME_FACE_COUNT, FLAME_VERTEX_COUNT, _find_flame_pkl

HAS_FLAME = _find_flame_pkl(get_settings().assets_dir / "flame") is not None
needs_flame = pytest.mark.skipif(not HAS_FLAME, reason="FLAME .pkl yok (assets/flame/, kayıtlı indirme)")


def _fake_pkl(path: Path, size: int = 200_000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)
    return path


# ------------------------------------------------------------------ .pkl seçimi


def test_flame_pkl_onceligi(tmp_path):
    _fake_pkl(tmp_path / "generic_model.pkl")
    _fake_pkl(tmp_path / "flame2023.pkl")
    _fake_pkl(tmp_path / "flame2023_no_jaw.pkl")  # çenesiz: LBS 5 eklem bekler, atlanır
    assert _find_flame_pkl(tmp_path).name == "flame2023.pkl"
    # zip alt klasöre açılmış, ad büyük harfli: yine bulunur ve önceliklidir
    _fake_pkl(tmp_path / "FLAME2023" / "FLAME2023_Open.pkl")
    assert _find_flame_pkl(tmp_path).name == "FLAME2023_Open.pkl"


def test_flame_pkl_yok_ya_da_yarim(tmp_path):
    assert _find_flame_pkl(tmp_path / "yok") is None
    _fake_pkl(tmp_path / "flame2023_Open.pkl", size=10)  # yarım inmiş dosya
    _fake_pkl(tmp_path / "flame2023_no_jaw.pkl")
    _fake_pkl(tmp_path / "baska_model.pkl")
    assert _find_flame_pkl(tmp_path) is None


# ------------------------------------------------------------------ gömme önbelleği


def _write_embedding(path: Path, source: str | None, tag: str | None = "guncel") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "mp_indices": np.array([4], dtype=np.int64),
        "face_indices": np.array([0], dtype=np.int64),
        "bary_coords": np.full((1, 3), 1.0 / 3.0, dtype=np.float32),
        "weights": np.ones(1, dtype=np.float32),
    }
    if source is not None:
        arrays["flame_source"] = np.array(source)
    if tag is not None:
        arrays["embedding_tag"] = np.array(embedding.embedding_tag() if tag == "guncel" else tag)
    np.savez(path, **arrays)


@pytest.fixture
def emb_env(tmp_path, monkeypatch):
    """Gömme üretimini sahteyle değiştirir; hangi FLAME kaynağıyla kaç kez üretildiğini kaydeder."""
    state = {"source": "flame2023_Open.pkl"}
    builds: list[str] = []

    def fake_build(out_npz: Path) -> None:
        builds.append(state["source"])
        _write_embedding(out_npz, state["source"])

    monkeypatch.setattr(embedding, "get_settings", lambda: SimpleNamespace(assets_dir=tmp_path))
    monkeypatch.setattr(embedding, "load_flame_data", lambda: SimpleNamespace(source_name=state["source"]))
    monkeypatch.setattr(embedding, "_build_and_save_embedding", fake_build)

    def load():
        embedding.load_mp_flame_embedding.cache_clear()
        return embedding.load_mp_flame_embedding()

    yield SimpleNamespace(
        npz=tmp_path / "precomputed" / "mp_to_flame_embedding.npz", state=state, builds=builds, load=load
    )
    embedding.load_mp_flame_embedding.cache_clear()


def test_gomme_flame_kaynagi_degisince_yeniden_uretilir(emb_env):
    emb_env.load()  # dosya yok: üretilir
    emb_env.load()  # aynı kaynak: önbellekten
    assert emb_env.builds == ["flame2023_Open.pkl"]
    emb_env.state["source"] = "generic_model.pkl"
    emb = emb_env.load()  # FLAME kaynağı değişti: yeniden üretilir
    assert emb_env.builds == ["flame2023_Open.pkl", "generic_model.pkl"]
    assert emb.mp_indices.tolist() == [4]


def test_etiketsiz_eski_gomme_generic_model_sayilir(emb_env):
    _write_embedding(emb_env.npz, source=None)
    emb_env.state["source"] = "generic_model.pkl"
    emb_env.load()
    assert emb_env.builds == []  # etiketsiz dosya generic_model.pkl'den üretilmişti
    emb_env.state["source"] = "flame2023_Open.pkl"
    emb_env.load()
    assert emb_env.builds == ["flame2023_Open.pkl"]


@pytest.mark.parametrize("tag", [None, "v1-eskiozet", "v2-baskaozet"])
def test_eski_surum_ya_da_kalibrasyon_gomme_yeniden_uretilir(emb_env, tag):
    """Etiketsiz (kalibrasyon öncesi), eski sürüm ya da farklı kalibrasyon özetli önbellek yeniden üretilir."""
    _write_embedding(emb_env.npz, source="flame2023_Open.pkl", tag=tag)
    emb_env.load()
    assert emb_env.builds == ["flame2023_Open.pkl"]
    emb_env.load()  # artık güncel etiket: önbellekten
    assert emb_env.builds == ["flame2023_Open.pkl"]


def test_gomme_etiketi_kalibrasyonla_degisir(monkeypatch):
    before = embedding.embedding_tag()
    monkeypatch.setattr(embedding, "CALIBRATED_TEMPLATE_TARGETS", {4: (0.0, 0.0, 0.1)})
    assert embedding.embedding_tag() != before
    assert embedding.embedding_tag().startswith(f"v{embedding.EMBEDDING_VERSION}-")
    obl_before = embedding.embedding_tag()
    monkeypatch.setattr(embedding, "CALIBRATED_OBLIQUE_TARGETS", {19: (0.0, -0.021, 0.069)})
    assert embedding.embedding_tag() != obl_before


def test_capraz_gozlem_secimi_yalniz_mediapipe_ve_acili():
    assert not embedding.is_oblique_observation(None)
    assert not embedding.is_oblique_observation(SimpleNamespace(source="mediapipe", yaw=12.0))
    assert embedding.is_oblique_observation(SimpleNamespace(source="mediapipe", yaw=35.0))
    assert embedding.is_oblique_observation(SimpleNamespace(source="mediapipe", yaw=-55.0))
    # YOLO-pose kendi 18 noktasını kullanır: çapraz MP kolumella hedefine girmez
    assert not embedding.is_oblique_observation(SimpleNamespace(source="yolo_pose", yaw=80.0))


# ------------------------------------------------------------------ pivot


def test_flame_pivot_yanlis_topoloji():
    with pytest.raises(ValueError):
        embedding.flame_pivot(np.zeros((100, 3), dtype=np.float32))


@needs_flame
def test_flame_sablonu_topolojisi():
    data = model.load_flame_data()
    assert data.v_template.shape == (FLAME_VERTEX_COUNT, 3)
    assert data.faces.shape == (FLAME_FACE_COUNT, 3)
    assert data.shapedirs.shape[:2] == (FLAME_VERTEX_COUNT, 3)


@needs_flame
def test_flame_pivot_sablonda_anatomik():
    piv = embedding.flame_pivot(model.load_flame_data().v_template)
    assert list(piv) == ["nasion", "pronasale", "subnasale"]  # docs/api.md metadata.pivot
    nas, prn, sub = (np.asarray(piv[k]) for k in piv)
    assert all(abs(p[0]) < 0.002 for p in (nas, prn, sub))  # orta hat (+X kişinin solu)
    assert nas[1] > prn[1] > sub[1]  # +Y yukarı
    assert prn[2] > nas[2] and prn[2] > sub[2]  # +Z ileri: burun ucu en önde
    assert 0.025 < float(np.linalg.norm(nas - prn)) < 0.065  # nasion-pronasale, metre


@needs_flame
def test_flame_pivot_mesh_ile_birlikte_hareket_eder():
    v = model.load_flame_data().v_template.astype(np.float64)
    shift = np.array([0.01, -0.02, 0.03])
    before, after = embedding.flame_pivot(v), embedding.flame_pivot(v + shift)
    for k in before:
        assert np.allclose(np.subtract(after[k], before[k]), shift, atol=2e-5)


@needs_flame
def test_flame_katmani_sekilleri():
    torch = pytest.importorskip("torch")
    layer = model.load_flame_model("cpu")
    betas = torch.zeros((2, layer.n_shape))
    betas[1, 0] = 2.0
    verts, joints = layer(shape_params=betas)
    assert verts.shape == (2, FLAME_VERTEX_COUNT, 3)
    assert joints.shape == (2, 5, 3)
    assert torch.allclose(verts[0], layer.v_template, atol=1e-5)  # sıfır parametre = şablon
    assert not torch.allclose(verts[1], verts[0])


# ------------------------------------------------------------------ video kare seçimi


def test_video_kameralari_video_i_adini_tasir(monkeypatch):
    """Orkestratör sözleşmesi: video kamerası "video_<i>", i = video_frames sırası (doku kareyi bundan bulur)."""
    pytest.importorskip("cv2")
    from app.pipeline.fitting import multiview_fit
    from app.pipeline.landmarks import FaceObservation

    yaws = [0.0, 2.0, 45.0, 90.0, -45.0]  # 90°: hiçbir kutuya girmez
    sharpness = [10.0, 50.0, 5.0, 99.0, 7.0]
    frames = [
        SimpleNamespace(rgb=np.full((8, 8, 3), i, dtype=np.uint8), sharpness=s)
        for i, s in enumerate(sharpness)
    ]

    def fake_detect(rgb):
        return FaceObservation(
            landmarks_px=np.zeros((478, 2), np.float32),
            landmarks_3d=np.zeros((478, 3), np.float32),
            yaw=yaws[int(rgb[0, 0, 0])],
        )

    monkeypatch.setattr(multiview_fit.landmarks, "detect", fake_detect)
    names = sorted(name for name, _, _ in multiview_fit.select_video_observations(frames))
    assert names == ["video_1", "video_2", "video_4"]  # önde en net kare 1; ±45 tek aday


@needs_flame
def test_hicbir_gorunum_oturmazsa_ortalama_flame_ve_on_kamera(monkeypatch):
    """Yedek yol: ortalama FLAME + varsayılan ön kamera. Doku kameraları all_cameras'tan aldığı için o da dolu."""
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from app.pipeline.fitting import multiview_fit
    from app.pipeline.io import LoadedImage

    monkeypatch.setattr(multiview_fit.landmarks, "detect", lambda rgb: None)
    gray = np.full((160, 120, 3), 128, dtype=np.uint8)
    images = {
        s: LoadedImage(rgb=gray, focal_35mm=None, original_size=(120, 160)) for s in ("front", "right45")
    }
    fit = multiview_fit.fit_multiview(images, observations={"front": None, "right45": None})
    assert fit.vertices.shape == (FLAME_VERTEX_COUNT, 3)
    assert [c["view"] for c in fit.cameras] == ["front"]
    assert fit.estimated_views == ["front"]  # varsayılan kamera: doku buna güvenmemeli
    assert list(fit.all_cameras) == ["front"]
    assert set(fit.pivot) == {"nasion", "pronasale", "subnasale"}


def test_none_gelen_alan_yeniden_aranmaz_hata_akisi_durdurmaz(monkeypatch):
    """Orkestratör hata alan alanı None gönderir: ön/45° yeniden aranmaz, profilde yalnız YOLO-pose denenir.
    Hiç verilmeyen alan aranır; arama hata atarsa görünüm atlanır, oturtma çökmez."""
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from app.pipeline.fitting import multiview_fit
    from app.pipeline.io import LoadedImage

    searched: list[tuple[str, int]] = []

    def boom(kind):
        def run(rgb, *_):
            searched.append((kind, int(rgb[0, 0, 0])))
            raise RuntimeError("model yüklenemedi")

        return run

    monkeypatch.setattr(multiview_fit.landmarks, "detect_with_fallback", boom("tam"))
    monkeypatch.setattr(multiview_fit.landmarks, "detect_pose_fallback", boom("yolo"))
    images = {
        s: LoadedImage(rgb=np.full((160, 120, 3), v, dtype=np.uint8), focal_35mm=None, original_size=(120, 160))
        for s, v in (("front", 10), ("right45", 20), ("right90", 30))
    }
    if not HAS_FLAME:
        pytest.skip("FLAME .pkl yok")
    fit = multiview_fit.fit_multiview(images, observations={"front": None, "right90": None})
    # front (None) aranmaz; right45 (verilmedi) tam aranır; right90 (None profil) yalnız YOLO-pose ile
    assert searched == [("tam", 20), ("yolo", 30)]
    assert fit.vertices.shape == (FLAME_VERTEX_COUNT, 3)


@needs_flame
@pytest.mark.parametrize("mirror", [False, True])
def test_kanonik_hizada_burun_onde_ve_donme(mirror):
    """Kafa nasıl dönmüş (ya da göz sırası ters) gelirse gelsin: burun ucu +Z'de, hizalama bir dönme (det=+1)."""
    pytest.importorskip("cv2")
    from app.pipeline.fitting import multiview_fit

    data = model.load_flame_data()
    lms = embedding.find_anatomical_flame_vertices()
    v = data.v_template.astype(np.float64)
    if mirror:  # eklem 3/4'ün yer değiştirdiği duruma denk: göz sırası ters
        v = v * np.array([-1.0, 1.0, 1.0])
    ang = np.radians(35.0)
    rot = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    v = v @ rot.T + np.array([0.01, -0.02, 0.4])
    cam = {"view": "front", "K": np.eye(3).tolist(), "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0],
           "width": 10, "height": 10}
    v_c, cams, _ = multiview_fit._canonicalize_mesh_and_cameras(v.astype(np.float32), data.j_regressor, lms, {"front": cam})
    joints = data.j_regressor @ v_c.astype(np.float64)
    mid = 0.5 * (joints[3] + joints[4])
    assert v_c[lms["pronasale"], 2] > mid[2] + 0.03  # burun önde
    assert np.isclose(np.linalg.det(np.asarray(cams["front"]["R"])), 1.0, atol=1e-6)
    # Kamera değişmezliği: R_yeni @ V_yeni + t_yeni == R_eski @ V_eski + t_eski
    r_n, t_n = np.asarray(cams["front"]["R"]), np.asarray(cams["front"]["t"])
    assert np.allclose(v_c.astype(np.float64) @ r_n.T + t_n, v, atol=1e-5)


@needs_flame
def test_ust_dudak_agirligi_ls_de_tam_stomionda_sifir():
    from app.pipeline.fitting import nose_refine as nr

    v = model.load_flame_data().v_template
    lms = embedding.find_anatomical_flame_vertices()
    w = nr._upper_lip_weights(v, lms)
    assert w.dtype == np.float32 and w.shape == (FLAME_VERTEX_COUNT,)
    assert w[lms["labrale_superius"]] == pytest.approx(1.0)  # ls subnasale'yi tam izler
    ls_y = v[lms["labrale_superius"], 1]
    assert np.all(w[v[:, 1] < ls_y - nr.UPPER_LIP_FADE_M] == 0.0)  # alt dudak / stomion altı
    assert np.all(w[np.abs(v[:, 0]) >= nr.UPPER_LIP_HALF_WIDTH_M[1]] == 0.0)  # ağız köşesine varmaz
    assert np.all(w[v[:, 1] > v[lms["subnasale"], 1]] == 0.0)  # burun bölgesine taşmaz


@needs_flame
def test_capraz_gomme_kolumellada_onde_sirtta_ayni():
    data = model.load_flame_data()
    embedding.load_mp_flame_embedding.cache_clear()
    emb = embedding.load_mp_flame_embedding()
    pts_f = emb.evaluate_numpy(data.v_template, data.faces, oblique=False)
    pts_o = emb.evaluate_numpy(data.v_template, data.faces, oblique=True)
    row_of = {int(m): i for i, m in enumerate(emb.mp_indices)}
    # Orta kolumella (19, 94) çapraz gömmede subnasale dibinden öne (+Z) taşınır
    assert pts_o[row_of[19], 2] > pts_f[row_of[19], 2] + 0.004
    assert pts_o[row_of[94], 2] > pts_f[row_of[94], 2] + 0.003
    # Burun sırtı (6, 197, 195) ön ve çaprazda aynı kalır
    for m in (6, 197, 195):
        assert np.allclose(pts_o[row_of[m]], pts_f[row_of[m]], atol=1e-6)


def test_profil_kamerasi_burunsuz_kontura_donmeli_hizalanir(monkeypatch: pytest.MonkeyPatch) -> None:
    """İnce ayarın profil kamerası register_profile ile (dönme + ölçek + öteleme) hizalanır; tutmazsa None."""
    from app.pipeline.fitting import nose_refine as nr
    from app.pipeline.texture import profile_align
    from app.pipeline.texture.projection import Camera

    cam = {
        "view": "right90",
        "K": [[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]],
        "R": np.eye(3).tolist(),
        "t": [0.0, 0.0, 1.0],
        "width": 100,
        "height": 100,
    }
    verts, faces, mask = np.zeros((3, 3)), np.zeros((1, 3), int), np.zeros((100, 100), bool)
    assert nr._register_profile_camera(verts, faces, cam, mask, None) is None  # hiza noktası yok

    moved = Camera("right90", np.diag([110.0, 110.0, 1.0]), np.eye(3), np.array([0.0, 0.0, 1.1]), 100, 100)
    reg = profile_align.ProfileRegistration(moved, 9.0, 2.0, 1.1, 3.0)
    monkeypatch.setattr(profile_align, "register_profile", lambda *a, **k: reg)
    out = nr._register_profile_camera(verts, faces, cam, mask, {"nasion": np.zeros(3)})
    assert out is not None
    assert out["K"][0][0] == pytest.approx(110.0) and out["t"][2] == pytest.approx(1.1)
    assert (out["view"], out["width"], out["height"]) == ("right90", 100, 100)

    monkeypatch.setattr(profile_align, "register_profile", lambda *a, **k: None)  # hiza tutmadı
    assert nr._register_profile_camera(verts, faces, cam, mask, {"nasion": np.zeros(3)}) is None


def test_ofset_duzlestirme_igneyi_sondurur_sekli_korur() -> None:
    """İnce ayar ofseti zarf içinde düzleşir: sabit alan kalır, tek vertex'lik iğne söner, simetri korunur."""
    from app.pipeline.fitting import nose_refine as nr

    n = 7  # x = -3..3, y = 0..6 ızgara; ayna: (i, j) <-> (6 - i, j)
    idx = np.arange(n * n).reshape(n, n)  # [i, j]: i = x indeksi
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i, j + 1], idx[i + 1, j + 1]
            faces += [[a, b, c], [b, d, c]]
    faces = np.array(faces)
    mirror = [int(idx[n - 1 - i, j]) for i in range(n) for j in range(n)]
    envelope = np.zeros(n * n)
    envelope[idx[1:-1, 1:-1].ravel()] = 1.0  # kenar halkası sabit

    constant = np.tile([0.0, 0.0, 1e-3], (n * n, 1))
    np.testing.assert_allclose(nr._smooth_offsets(constant, faces, envelope, mirror), constant, atol=1e-12)

    spike = np.zeros((n * n, 3))
    spike[idx[3, 3], 2] = 2e-3
    out = nr._smooth_offsets(spike, faces, envelope, mirror)
    assert out[idx[3, 3], 2] < 0.5 * 2e-3  # iğne en az yarıya iner
    assert np.allclose(out[envelope == 0], 0.0)  # zarf dışı değişmez

    lopsided = np.zeros((n * n, 3))
    lopsided[idx[2, 3]] = [1e-3, 0.0, 5e-4]
    out = nr._smooth_offsets(lopsided, faces, envelope, mirror)
    assert out[idx[2, 3], 0] == pytest.approx(-out[idx[4, 3], 0])  # X aynalı
    assert out[idx[2, 3], 2] == pytest.approx(out[idx[4, 3], 2])


def test_capraz_orta_hat_secimi_kanat_olugunu_haric_tutar():
    """Çapraz MP gözleminde kanat/delik noktaları çıkıntıyı ezmesin diye yalnız orta hat sırt/uç/kolumella seçilir."""
    from app.pipeline.fitting import nose_refine as nr

    assert nr._NOSE_MIDLINE_MP.issubset(embedding.NOSE_MP_SET)
    for mid_pt in (6, 197, 195, 4, 1, 19, 94, 2, 98, 327):
        assert mid_pt in nr._NOSE_MIDLINE_MP
    for lat_pt in (129, 358, 49, 279, 79, 309):
        assert lat_pt not in nr._NOSE_MIDLINE_MP


def test_ters_ucgen_onarimi_katlanmayi_acar_kenari_korur():
    """İnce ayar sonrası katlanan (ters dönen) üçgenler yerel yumuşatmayla açılır; zarf dışı ve uzak vertex'ler sabit."""
    pytest.importorskip("scipy")
    from app.pipeline.fitting import nose_refine as nr

    n = 9
    xs, ys = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32))
    v = np.stack([xs.ravel(), ys.ravel(), np.zeros(n * n, np.float32)], axis=1) * 0.002
    faces = []
    for r in range(n - 1):
        for c in range(n - 1):
            a, b, d, e = r * n + c, r * n + c + 1, (r + 1) * n + c, (r + 1) * n + c + 1
            faces += [(a, b, e), (a, e, d)]
    faces = np.asarray(faces, np.int64)
    env = np.zeros(n * n, np.float32)
    env[[r * n + c for r in range(1, n - 1) for c in range(1, n - 1)]] = 1.0
    moved = v.copy()
    center = 4 * n + 4
    moved[center, :2] += 0.0035  # komşularının ötesine: çevresindeki üçgenler ters döner
    assert nr.flipped_face_count(v, moved, faces) > 0
    fixed, left, it = nr._unfold_flipped(v, moved, faces, env, max_iter=60)
    assert left == 0 and it > 0
    assert nr.flipped_face_count(v, fixed, faces) == 0
    assert np.allclose(fixed[env == 0], v[env == 0])  # zarf dışı kıpırdamaz
    far = 1 * n + 1  # katlanmadan uzak köşe vertex'i
    assert np.allclose(fixed[far], moved[far])
    # Katlanma yoksa dokunmaz
    same, _, it0 = nr._unfold_flipped(v, v + 0.0001, faces, env, max_iter=60)
    assert it0 == 0 and np.allclose(same, v + 0.0001)

# ------------------------------------------------------------------ çekim halkası


def _look_at(yaw_deg: float, elevation_deg: float, up: np.ndarray, roll_deg: float = 0.0) -> np.ndarray:
    """Başın çevresindeki kameranın dünya → kamera dönmesi (OpenCV). Yaw + = kamera kişinin sağında (−X)."""
    up = up / np.linalg.norm(up)
    ahead = np.array([0.0, 0.0, 1.0]) - up[2] * up
    ahead /= np.linalg.norm(ahead)
    left = np.cross(up, ahead)
    a, e, r = np.radians([yaw_deg, elevation_deg, roll_deg])
    toward = np.cos(e) * (np.cos(a) * ahead - np.sin(a) * left) + np.sin(e) * up
    right = np.cross(-toward, up)
    right /= np.linalg.norm(right)
    rot = np.stack([right, np.cross(-toward, right), -toward])
    return np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]]) @ rot


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1))))


def test_cekim_halkasi_dikey_yonu_ve_yuksekligi_bulur():
    from app.pipeline.fitting.multiview_fit import capture_ring

    up = np.array([0.05, 1.0, 0.3])  # baş 17° öne eğik, biraz yana yatık
    ring = capture_ring([_look_at(y, 6.0, up) for y in (0.0, 45.0, -45.0)])
    assert ring is not None
    assert np.linalg.norm(ring.up - up / np.linalg.norm(up)) < 2e-3
    assert np.degrees(np.arcsin(ring.sin_elevation)) == pytest.approx(6.0, abs=0.1)
    for sign in (1.0, -1.0):  # +1: kamera kişinin sağında
        assert _angle_deg(ring.profile_rotation(sign), _look_at(sign * 90.0, 6.0, up)) < 0.2


def test_cekim_halkasi_kurula_uymayan_cekimde_kurulmaz():
    from app.pipeline.fitting.multiview_fit import capture_ring

    up = np.array([0.0, 1.0, 0.0])
    assert capture_ring([_look_at(0.0, 0.0, up)]) is None  # tek kamera
    assert capture_ring([_look_at(0.0, 0.0, up), _look_at(1.0, 0.0, up)]) is None  # aynı yönden iki kare
    tilted = [_look_at(0.0, 0.0, up), _look_at(45.0, 0.0, up), _look_at(-45.0, 35.0, up)]
    assert capture_ring(tilted) is not None  # sınır verilmezse kurulur
    assert capture_ring(tilted, max_residual_deg=15.0) is None  # biri çok yukarıdan
    rolled = [_look_at(y, 0.0, up, roll_deg=90.0) for y in (0.0, 45.0, -45.0)]
    assert capture_ring(rolled) is None  # görüntüler yan yatık


@needs_flame
def test_profil_kamerasi_halkayla_yerine_oturur(monkeypatch):
    """Profilde yalnız burun çevresindeki noktalar var ve bunlar ~4 mm şaşıyor: kamera noktalarla tek başına
    ±90°'den uzağa kaçar. Halka onu geri getirir; ön ve 45° kameralar yerinde kalır."""
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from app.pipeline.fitting import multiview_fit as mf
    from app.pipeline.flame.embedding import load_mp_flame_embedding
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.io import LoadedImage
    from app.pipeline.landmarks import (
        POSE_MP_INDICES,
        POSE_PERSON_LEFT_MP,
        POSE_PERSON_RIGHT_MP,
        FaceObservation,
    )

    data, emb = load_flame_data(), load_mp_flame_embedding()
    points = emb.evaluate_numpy(data.v_template, data.faces).astype(np.float64)
    center, focal, size = points.mean(axis=0), 2300.0, (900, 1600)
    up = np.array([0.0, 1.0, 0.25])
    yaws = {"front": 0.0, "right45": 45.0, "left45": -45.0, "right90": 90.0, "left90": -90.0}
    truth = {slot: _look_at(yaw, 4.0, up) for slot, yaw in yaws.items()}
    images, observations = {}, {}
    noise = np.random.default_rng(0)
    for slot, rot in truth.items():
        cam_pts = (points - center) @ rot.T + np.array([0.0, 0.0, 0.8])
        px = cam_pts[:, :2] / cam_pts[:, 2:] * focal + np.array(size) / 2
        lm = np.full((478, 2), np.nan, np.float32)
        lm[emb.mp_indices] = px
        valid = None
        profile = slot.endswith("90")
        if profile:
            hidden = POSE_PERSON_LEFT_MP if slot == "right90" else POSE_PERSON_RIGHT_MP
            valid = np.zeros(478, bool)
            valid[[i for i in POSE_MP_INDICES if i not in hidden]] = True
            lm[~valid] = np.nan
            lm[valid] += noise.normal(0.0, 12.0, (int(valid.sum()), 2)).astype(np.float32)  # 12 px ≈ 4 mm
        else:
            lm = np.nan_to_num(lm)
        images[slot] = LoadedImage(
            rgb=np.zeros((size[1], size[0], 3), np.uint8), focal_35mm=focal * 36 / size[1], original_size=size
        )
        observations[slot] = FaceObservation(
            landmarks_px=lm,
            landmarks_3d=np.zeros((478, 3), np.float32),
            yaw=np.sign(yaws[slot]) * 80.0 if profile else yaws[slot],
            face_bbox=(px[:, 0].min(), px[:, 1].min(), px[:, 0].max(), px[:, 1].max()),
            source="yolo_pose" if profile else "mediapipe",
            valid=valid,
        )

    def errors() -> dict[str, float]:
        fit = mf.fit_multiview(images, observations)
        cams = {s: np.asarray(fit.all_cameras[s]["R"]) for s in truth}
        # Kanonik çerçeve ile şablonun çerçevesi arasındaki ortak dönme çıkarılır
        u, _, vt = np.linalg.svd(sum(cams[s].T @ truth[s] for s in ("front", "right45", "left45")))
        common = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
        return {s: _angle_deg(cams[s] @ common, truth[s]) for s in truth}

    with_ring = errors()
    monkeypatch.setattr(mf, "capture_ring", lambda *a, **k: None)
    without = errors()
    assert max(with_ring[s] for s in ("right90", "left90")) < 6.0, with_ring
    assert min(without[s] for s in ("right90", "left90")) > 12.0, without
    assert max(with_ring[s] for s in ("front", "right45", "left45")) < 3.0, with_ring
