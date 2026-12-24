"""Benzerlik ölçümü (Faz 0.5): renk, silüet, mesh kusurları ve sentetik Set B üzerinde uçtan uca ölçüm.

Yüz görüntüsü kullanılmaz. Uçtan uca testte "gerçek kafa" rastgele bir FLAME şeklidir; Set B fotoğrafları onun
bilinen kameralardan çizimidir; MediaPipe ve segmentasyon bu çizimden taklit edilir. FLAME .pkl gerektiren testler
dosya yoksa atlanır.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.config import get_settings
from app.eval import glb as glb_mod
from app.eval import likeness, metrics
from app.pipeline import export
from app.pipeline.flame.model import _find_flame_pkl
from app.pipeline.texture.projection import Camera, project

HAS_FLAME = _find_flame_pkl(get_settings().assets_dir / "flame") is not None
needs_flame = pytest.mark.skipif(not HAS_FLAME, reason="FLAME .pkl yok (assets/flame/, kayıtlı indirme)")
BACKGROUND = (0, 255, 0)  # dokuda hiç çıkmayan renk: kişi maskesi buradan çıkar

# ---------------------------------------------------------------- renk


def test_ciede2000_sharma_reference_pairs() -> None:
    # Sharma, Wu ve Dalal (2005) test verisinden; ton açısı sınır durumları dahil
    pairs = [
        ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
        ((50, 0, 0), (50, -1, 2), 2.3669),
        ((50, 2.49, -0.001), (50, -2.49, 0.0009), 7.1792),
        ((50, 2.49, -0.001), (50, -2.49, 0.0011), 7.2195),
        ((50, -0.001, 2.49), (50, 0.0009, -2.49), 4.8045),
        ((50, -0.001, 2.49), (50, 0.0011, -2.49), 4.7461),
        ((50, 2.5, 0), (50, 0, -2.5), 4.3065),
        ((50, 2.5, 0), (73, 25, -18), 27.1492),
        ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
        ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0447), 1.4441),
        ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
    ]
    a = np.array([p[0] for p in pairs], float)
    b = np.array([p[1] for p in pairs], float)
    np.testing.assert_allclose(metrics.ciede2000(a, b), [p[2] for p in pairs], atol=1e-4)
    np.testing.assert_allclose(metrics.ciede2000(b, a), metrics.ciede2000(a, b))


def test_srgb_to_lab_known_colors() -> None:
    lab = metrics.srgb_to_lab(np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(lab, [[100, 0, 0], [53.241, 80.092, 67.203], [0, 0, 0]], atol=2e-3)


def test_relative_color_ignores_view_exposure_but_keeps_patches() -> None:
    rng = np.random.default_rng(0)
    photo = rng.uniform(0.3, 0.7, (60, 80, 3))
    mask = np.ones((60, 80), bool)
    model = metrics.linear_to_srgb(metrics.srgb_to_linear(photo) * np.array([1.3, 1.2, 1.1]))  # pozlama, beyaz
    lab_photo = metrics.srgb_to_lab(photo)
    assert np.median(metrics.ciede2000(metrics.srgb_to_lab(model), lab_photo)) > 4
    rel = likeness.relative_lab(model, photo, mask)
    assert rel is not None and np.median(metrics.ciede2000(rel, lab_photo)) < 0.3
    patched = model.copy()
    patched[:20, :20] = np.clip(patched[:20, :20] * 1.25, 0.0, 1.0)  # dokuda açık leke
    rel = likeness.relative_lab(patched, photo, mask)
    de = metrics.ciede2000(rel, lab_photo)
    assert np.median(de[:20, :20]) > 8 and np.median(de[30:, 30:]) < 1.5  # leke kazancı az kaydırır
    assert likeness.relative_lab(model, photo, np.zeros_like(mask)) is None


def test_sharpness_ratio_drops_when_blurred() -> None:
    import cv2

    rng = np.random.default_rng(0)
    photo = rng.uniform(20, 80, (120, 120)).astype(np.float32)
    mask = np.zeros((120, 120), bool)
    mask[20:100, 20:100] = True
    assert metrics.sharpness_ratio(photo, photo, mask, 100) == pytest.approx(1.0)
    blurred = cv2.GaussianBlur(photo, (0, 0), 2.0)
    assert metrics.sharpness_ratio(blurred, photo, mask, 100) < 0.5
    assert metrics.sharpness_ratio(blurred, photo, mask, 10_000) is None  # az piksel


# ---------------------------------------------------------------- silüet ve geometri


def test_masked_iou_ignores_dont_care_pixels() -> None:
    a = np.zeros((10, 10), bool)
    b = np.zeros((10, 10), bool)
    a[:, :6] = True
    b[:, :4] = True
    care = np.ones((10, 10), bool)
    assert metrics.masked_iou(a, b, care) == pytest.approx(0.4 / 0.6)
    care[:, 4:6] = False  # fark yalnız umursanmayan sütunlarda
    assert metrics.masked_iou(a, b, care) == pytest.approx(1.0)
    assert metrics.masked_iou(a & False, b & False, care) is None


def test_contour_distance_and_signed_offset() -> None:
    mask = np.zeros((100, 100), bool)
    mask[:, :50] = True  # yüz sağa bakıyor: ön kontur x = 49
    moved = np.zeros((100, 100), bool)
    moved[:, :53] = True  # model 3 px önde
    photo_c = metrics.front_contour(mask, face_right=True)
    model_c = metrics.front_contour(moved, face_right=True)
    assert metrics.contour_distance_px(model_c, photo_c, (20, 80)) == pytest.approx((3.0, 3.0))
    assert metrics.contour_offset_px(model_c, photo_c, (20, 80), face_right=True) == pytest.approx(3.0)
    assert metrics.contour_offset_px(model_c, photo_c, (20, 80), face_right=False) == pytest.approx(-3.0)
    assert metrics.contour_distance_px(model_c, photo_c, (200, 300)) is None


def test_boundary_loops_counts_holes() -> None:
    # iki üçgenli kare: tek sınır döngüsü; bir üçgen silinince yine tek döngü, iki ayrık kare iki döngü
    quad = np.array([[0, 1, 2], [0, 2, 3]])
    assert metrics.boundary_loops(quad) == 1
    assert metrics.boundary_loops(np.vstack([quad, quad + 4])) == 2


def test_umeyama_recovers_similarity() -> None:
    rng = np.random.default_rng(1)
    src = rng.normal(size=(50, 3))
    ang = math.radians(20)
    rot = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
    dst = 1.3 * src @ rot.T + [0.1, -0.2, 0.3]
    s, r, _ = metrics.umeyama(src, dst)
    assert s == pytest.approx(1.3)
    np.testing.assert_allclose(r, rot, atol=1e-9)
    np.testing.assert_allclose(metrics.similarity_align(src, dst), dst, atol=1e-9)


# ---------------------------------------------------------------- GLB ve küçük yardımcılar


def _write_model(
    folder: Path, vertices: np.ndarray, faces: np.ndarray, uvs: np.ndarray, texture: np.ndarray
) -> None:
    import io

    buf = io.BytesIO()
    Image.fromarray(texture).save(buf, format="JPEG", quality=95)
    mesh = export.MeshData(vertices=vertices, faces=faces, uvs=uvs, vertex_map=np.arange(len(vertices)))
    folder.mkdir(parents=True, exist_ok=True)
    export.write_glb(folder / "model.glb", mesh, buf.getvalue())
    meta = {
        "topology": "FLAME2023",
        "flame_vertex_count": len(vertices),
        "vertex_map": list(range(len(vertices))),
        "warnings": [{"code": "PROFILE_DROPPED", "severity": "warning", "message": "x"}],
    }
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")


def test_glb_roundtrip_and_flame_weld(tmp_path: Path) -> None:
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float) * 0.1
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    uvs = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
    texture = np.full((8, 8, 3), 200, np.uint8)
    _write_model(tmp_path, vertices, faces, uvs, texture)
    mesh = glb_mod.read_glb(tmp_path / "model.glb")
    np.testing.assert_allclose(mesh.vertices, vertices, atol=1e-7)
    np.testing.assert_array_equal(mesh.faces, faces)
    np.testing.assert_allclose(mesh.uvs, uvs, atol=1e-7)
    assert mesh.texture is not None and mesh.texture.shape == (8, 8, 3)
    model = glb_mod.load_model(tmp_path)
    assert model.warning_codes == ["PROFILE_DROPPED"]
    np.testing.assert_array_equal(model.flame_faces, faces)


def test_load_model_rejects_placeholder(tmp_path: Path) -> None:
    _write_model(
        tmp_path, np.eye(3) * 0.1, np.array([[0, 1, 2]]), np.zeros((3, 2)), np.zeros((4, 4, 3), np.uint8)
    )
    meta = json.loads((tmp_path / "metadata.json").read_text())
    meta["topology"] = "PLACEHOLDER"
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(glb_mod.ModelError, match="kişiye özgü değil"):
        glb_mod.load_model(tmp_path)


def test_find_setb_and_targets(tmp_path: Path) -> None:
    names = (
        "FRONT.jpg",
        "right90.png",
        "right90_3.heic",
        "right90_2.heic",
        "below.heic",
        "notes.txt",
        "extra.jpg",
    )
    for name in (*names, "front_1.jpg", "left45_x.jpg", "right90_2.txt"):
        (tmp_path / name).write_bytes(b"")
    found = likeness.find_setb(tmp_path)
    assert sorted(found) == ["below", "front", "right90"]
    assert [p.name for p in found["right90"]] == ["right90.png", "right90_2.heic", "right90_3.heic"]
    assert [p.name for p in found["front"]] == ["FRONT.jpg"]  # _1 ek kare sayılmaz
    _check_targets_and_rounding()


def test_merge_frames_averages_numbers_and_keeps_landmark_source() -> None:
    def frame(source: str, contour: float, lm: float, points: int, nose_pnp: bool) -> dict:
        camera = {"method": "pnp+contour", "yaw_deg": 80.0 + contour, "pnp_points": points}
        return {
            "status": "ok",
            "landmark_source": source,
            "camera": {**camera, "pnp_nose_points": nose_pnp},
            "landmark_mm": lm,
            "profile_contour_mm": contour,
            "color_de2000": {"burun": contour},
        }

    merged = likeness.merge_frames(
        [
            frame("yolo_pose", 1.0, 4.0, 5, False),
            {"status": "no_face"},  # ölçülemeyen kare ortalamaya girmez
            frame("yolo_pose", 2.0, 6.0, 6, True),
            frame("mediapipe", 3.0, 1.0, 30, False),
        ]
    )
    assert merged["status"] == "ok" and merged["frames"] == 3
    assert merged["profile_contour_mm"] == pytest.approx(2.0)
    assert merged["color_de2000"]["burun"] == pytest.approx(2.0)
    assert merged["camera"]["method"] == "pnp+contour" and merged["camera"]["yaw_deg"] == pytest.approx(82.0)
    assert merged["camera"]["pnp_points"] == 14  # sayım yuvarlanır: 41 / 3
    assert merged["camera"]["pnp_nose_points"] is True  # bir karede bile burun noktası girdiyse
    assert merged["landmark_source"] == "yolo_pose"
    assert merged["landmark_mm"] == pytest.approx(5.0)  # yalnız ilk karenin kaynağındaki kareler
    assert merged["frame_values"]["profile_contour_mm"] == [1.0, 2.0, 3.0]
    assert likeness.merge_frames([{"status": "no_face"}]) == {"status": "no_face"}
    single = likeness.merge_frames([frame("mediapipe", 1.5, 1.2, 31, False)])
    assert single["frames"] == 1 and "frame_values" not in single
    assert single["camera"]["pnp_points"] == 31 and single["profile_contour_mm"] == 1.5


def _check_targets_and_rounding() -> None:
    targets = likeness.check_targets({"profile_contour_mm": 0.8, "profile_iou": 0.90, "defects_total": 0})
    assert targets["profile_contour_mm"]["met"] is True
    assert targets["profile_iou"]["met"] is False
    assert targets["defects_total"]["met"] is True
    assert targets["landmark_mm"]["met"] is None  # ölçülmedi
    assert likeness.rounded({"a": 1.23456, "b": [float("nan")], "c": np.float32(2.0)}) == {
        "a": 1.235,
        "b": [None],
        "c": 2.0,
    }


# ---------------------------------------------------------------- FLAME: kusurlar


def _flame_head(seed: int, jaw: float = 0.0) -> np.ndarray:
    import torch

    from app.pipeline.flame.model import load_flame_model

    rng = np.random.default_rng(seed)
    layer = load_flame_model("cpu")
    out, _ = layer(
        shape_params=torch.tensor(rng.normal(0, 1.0, (1, 100)), dtype=torch.float32),
        jaw_pose=torch.tensor([[jaw, 0.0, 0.0]], dtype=torch.float32),
    )
    return out[0].detach().numpy().astype(np.float64)


@needs_flame
def test_mesh_defects_flags_spike_and_fold_but_not_flame_shapes() -> None:
    from app.eval import defects
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.scan.hair import linear_deviation

    faces = load_flame_data().faces.astype(np.int64)
    head = _flame_head(3, jaw=0.2) * 1.07 + [
        0.01,
        -0.02,
        0.0,
    ]  # akış gibi ölçekli ve kaydırılmış (çene pozlu)
    clean = defects.mesh_defects(head, faces, faces)
    assert (clean["flipped_faces"], clean["holes"], clean["spikes"]) == (0, 0, 0)

    normal = export.vertex_normals(head, faces)[3564]  # burun ucu
    spiked = head.copy()
    spiked[3564] += 0.0015 * normal
    assert defects.mesh_defects(spiked, faces, faces)["spikes"] == 1
    # eşik: 0,7 mm'lik iğne sayılmaz (referans tek vertex'le değişmez; yeniden oturtmaya gerek yok)
    small = head.copy()
    small[3564] += 0.0007 * normal
    rough = np.linalg.norm(linear_deviation(head, faces) @ (small - head), axis=1)
    assert rough.max() < defects.SPIKE_M < 0.0015

    ring = np.unique(faces[(faces == 2000).any(axis=1)])
    ring = ring[ring != 2000]
    far = ring[np.argmax(np.linalg.norm(head[ring] - head[2000], axis=1))]
    folded = head.copy()
    folded[2000] = head[2000] + 2.0 * (head[far] - head[2000])  # komşu halkasının ötesine
    assert defects.mesh_defects(folded, faces, faces)["flipped_faces"] > 0
    assert metrics.boundary_loops(np.delete(faces, [100], axis=0)) == metrics.boundary_loops(faces) + 1


@needs_flame
def test_mesh_defects_ignores_smooth_ear_shift_but_flags_rough_one() -> None:
    """Kulakların taramadaki yerine kayması düzgünse kusur değildir; en yakın FLAME kafası orada dalgalansa da."""
    from app.eval import defects
    from app.pipeline.flame.model import load_flame_data
    from app.pipeline.scan.hair import _pinna, linear_deviation

    data = load_flame_data()
    faces, x = data.faces.astype(np.int64), data.v_template[:, 0]
    pinna = _pinna(data.v_template.astype(np.float64), faces[(faces < 3931).all(axis=1)])  # göz küresiz
    head = _flame_head(3)
    shift = np.zeros_like(head)
    for side in (1.0, -1.0):
        ear = head[pinna & (side * x > 0)].mean(axis=0)
        near = np.exp(-0.5 * (np.linalg.norm(head - ear, axis=1) / 0.035) ** 2)
        shift += 0.018 * near[:, None] * np.array([0.6 * side, 0.0, -0.8])

    def spikes(ref: np.ndarray, moved: np.ndarray) -> int:
        return int((np.linalg.norm(linear_deviation(ref, faces) @ (moved - ref), axis=1) > defects.SPIKE_M).sum())

    smooth, rough = head + shift, head + 2.5 * shift
    assert spikes(head, smooth) == 0 < spikes(head, rough)  # doğru cevap: kaymanın kendi pürüzü
    assert spikes(defects.flame_reference(smooth)[0], smooth) > 0  # yalnız konuma bakan referans yanılıyordu
    assert defects.mesh_defects(smooth, faces, faces)["spikes"] == 0
    assert defects.mesh_defects(rough, faces, faces)["spikes"] > 0


# ---------------------------------------------------------------- FLAME: sentetik Set B


WIDTH, HEIGHT, DISTANCE = 960, 720, 0.5
VIEW_ANGLES = {  # (yaw, pitch) derece; yaw + = kamera kişinin sağında
    "front": (0.0, 0.0),
    "right45": (45.0, 0.0),
    "left45": (-45.0, 0.0),
    "right90": (90.0, 0.0),
    "left90": (-90.0, 0.0),
    "below": (0.0, -30.0),
    "above": (0.0, 30.0),
}


def _look_at(slot: str, target: np.ndarray) -> Camera:
    yaw, pitch = (math.radians(a) for a in VIEW_ANGLES[slot])
    center = target + DISTANCE * np.array(
        [-math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)]
    )
    fwd = (target - center) / np.linalg.norm(target - center)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    rot = np.stack([right, np.cross(fwd, right), fwd])
    f = 0.78 * max(WIDTH, HEIGHT)  # EXIF'siz PNG: akışın varsayılan odağı
    k = np.array([[f, 0, WIDTH * 0.5], [0, f, HEIGHT * 0.5], [0, 0, 1]])
    return Camera(slot, k, rot, -rot @ center, WIDTH, HEIGHT)


def _texture() -> np.ndarray:
    yy, xx = np.mgrid[0:256, 0:256] / 255.0
    rng = np.random.default_rng(5)
    detail = rng.uniform(-18, 18, (256, 256))  # keskinlik için ince doku
    r = 150 + 60 * xx + detail
    g = 110 + 50 * yy + detail
    b = 90 + 40 * (1 - xx) + detail
    return np.clip(np.stack([r, g, b], axis=-1), 0, 230).astype(np.uint8)  # G hiç 255 olmaz


def _spherical_uvs(vertices: np.ndarray) -> np.ndarray:
    d = vertices - vertices.mean(axis=0)
    u = np.arctan2(d[:, 0], d[:, 2]) / (2 * np.pi) + 0.5
    v = np.clip(0.5 - d[:, 1] / 0.5, 0.0, 1.0)
    return np.stack([u, v], axis=1)


class _Scene:
    """Gerçek kafa + Set B çizimleri + MediaPipe/segmentasyon taklidi."""

    def __init__(self, root: Path) -> None:
        from app.eval.render import Renderer
        from app.pipeline.flame.embedding import load_mp_flame_embedding
        from app.pipeline.flame.model import load_flame_data

        self.faces = load_flame_data().faces.astype(np.int64)
        self.truth = _flame_head(11)
        self.uvs = _spherical_uvs(self.truth)
        self.texture = _texture()
        self.embedding = load_mp_flame_embedding()
        self.target = self.truth[:3931].mean(axis=0)
        self.cameras = {slot: _look_at(slot, self.target) for slot in VIEW_ANGLES}
        truth_dir = root / "truth"
        _write_model(truth_dir, self.truth, self.faces, self.uvs, self.texture)
        renderer = Renderer(glb_mod.read_glb(truth_dir / "model.glb"))
        self.setb = root / "B"
        self.setb.mkdir()
        self.person: dict[bytes, np.ndarray] = {}
        for slot, cam in self.cameras.items():
            r = renderer.render(cam)
            rgb = np.where(r.hit[..., None], np.round(r.rgb * 255), BACKGROUND).astype(np.uint8)
            Image.fromarray(rgb).save(self.setb / f"{slot}.png")

    def model_dir(self, root: Path, name: str, vertices: np.ndarray) -> Path:
        folder = root / name
        _write_model(folder, vertices, self.faces, self.uvs, self.texture)
        return folder

    def observation(
        self, rgb: np.ndarray, slot: str, yolo: bool = False, nose_bias_px: float = 0.0
    ) -> object:
        """MediaPipe taklidi; yolo=True: YOLO-pose taklidi (yalnız yakın taraftaki 18 nokta, burun noktaları
        nose_bias_px kadar aşağı kaymış: modelle fotoğrafın burnu uyuşmuyormuş gibi)."""
        from app.pipeline import landmarks

        yaw = VIEW_ANGLES[slot][0]
        oblique = abs(yaw) > 20 and not yolo  # eval YOLO gözleminde çapraz gömmeyi kullanmaz
        pts = self.embedding.evaluate_numpy(self.truth, self.faces, oblique=oblique)
        px, _ = project(pts, self.cameras[slot])
        landmarks_px = np.full((478, 2), np.nan, np.float32)
        landmarks_px[self.embedding.mp_indices] = px
        if not yolo:
            return landmarks.FaceObservation(
                landmarks_px=landmarks_px, landmarks_3d=np.zeros((478, 3), np.float32), yaw=yaw
            )
        valid = np.zeros(478, bool)
        valid[list(landmarks.POSE_MP_INDICES)] = True
        valid[list(landmarks.POSE_PERSON_LEFT_MP if yaw > 0 else landmarks.POSE_PERSON_RIGHT_MP)] = False
        out = np.where(valid[:, None], landmarks_px, np.nan).astype(np.float32)
        nose = [m for m in landmarks.POSE_MP_INDICES if m not in (168, 2, 33, 263, 61, 291, 152)]
        out[nose, 1] += nose_bias_px
        return landmarks.FaceObservation(
            landmarks_px=out,
            landmarks_3d=np.zeros((478, 3), np.float32),
            yaw=80.0 if yaw > 0 else -80.0,
            source="yolo_pose",
            valid=valid,
        )

    @staticmethod
    def masks(rgb: np.ndarray, use_yolo: bool = True) -> SimpleNamespace:
        person = ~(rgb == np.array(BACKGROUND, np.uint8)).all(axis=-1)
        none = np.zeros(person.shape, bool)
        return SimpleNamespace(
            person=person, hair=none, face_skin=person, mp_face_skin=person, body_skin=none,
            eyeglasses=None, eye=None, eyebrow=None, clothes=none,
        )  # fmt: skip


@pytest.fixture(scope="module")
def scene(tmp_path_factory: pytest.TempPathFactory) -> _Scene:
    if not HAS_FLAME:
        pytest.skip("FLAME .pkl yok")
    pytest.importorskip("open3d")
    return _Scene(tmp_path_factory.mktemp("eval_scene"))


@pytest.fixture
def fake_detectors(scene: _Scene, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.pipeline import landmarks, segmentation

    monkeypatch.setattr(
        landmarks, "detect_with_fallback", lambda rgb, slot=None: scene.observation(rgb, slot)
    )
    monkeypatch.setattr(segmentation, "segment", _Scene.masks)


def _evaluate(scene: _Scene, model_dir: Path, setb: Path | None = None) -> dict:
    return likeness.rounded(likeness.evaluate(glb_mod.load_model(model_dir), setb or scene.setb))


@needs_flame
@pytest.mark.usefixtures("fake_detectors")
def test_identical_model_scores_near_perfect(scene: _Scene, tmp_path: Path) -> None:
    result = _evaluate(scene, scene.model_dir(tmp_path, "same", scene.truth))
    views, summary = result["views"], result["summary"]
    assert summary["views_measured"] == sorted(VIEW_ANGLES)
    for slot, (yaw, pitch) in VIEW_ANGLES.items():
        cam = views[slot]["camera"]
        assert cam["yaw_deg"] == pytest.approx(yaw, abs=0.5), slot
        assert cam["pitch_deg"] == pytest.approx(pitch, abs=0.5), slot
    assert views["right90"]["camera"]["method"] == "pnp+contour"
    for slot in ("front", "right45", "left45", "below", "above"):
        assert views[slot]["landmark_mm"] < 0.01, slot  # kesin noktalarla PnP kamerayı tam bulur
    # Profilde kontur hizası (yarım çözünürlük maske) kamerayı ~1 px oynatır: ölçüm tabanı ~0,2-0,4 mm
    assert summary["landmark_mm"] < 0.15
    assert summary["profile_contour_mm"] < 0.5
    assert summary["profile_iou"] > 0.99
    assert summary["nose_width_mm"] < 0.05 and summary["alar_position_mm"] < 0.05
    assert summary["ridge_lateral_mm"] < 0.05
    assert summary["color_de2000_median"] < 1.5  # JPEG + bulanıklık farkı kadar
    assert summary["color_de2000_rel_median"] < 1.5
    assert 0.9 < summary["sharpness_ratio"] < 1.1
    assert summary["defects_total"] == 0
    assert all(result["targets"][k]["met"] for k in ("landmark_mm", "profile_contour_mm", "defects_total"))
    # Profil biçimi (tanı, kendi hizasıyla): aynı kafada burun bölümleri ve çene ~0
    nose_keys = [k for k in likeness.PROFILE_SHAPE_KEYS if k.startswith("profile_nose_")]
    assert all(abs(summary[k]) < 0.3 for k in nose_keys), {k: summary[k] for k in nose_keys}
    if summary.get("profile_chin_signed_mm") is not None:  # Pg' teğete duyarlı: taban ~0,6 mm (Set B'de SD 0,65)
        assert abs(summary["profile_chin_signed_mm"]) < 1.0


@needs_flame
@pytest.mark.usefixtures("fake_detectors")
def test_nose_error_is_measured_not_absorbed_by_camera(scene: _Scene, tmp_path: Path) -> None:
    setb = tmp_path / "B"
    setb.mkdir()
    for slot in ("front", "right90", "below"):
        (setb / f"{slot}.png").write_bytes((scene.setb / f"{slot}.png").read_bytes())
    tip = scene.truth[3564]
    weight = np.exp(-np.sum((scene.truth - tip) ** 2, axis=1) / (2 * 0.010**2))
    longer = scene.truth + 0.002 * weight[:, None] * np.array([0.0, 0.0, 1.0])  # burun ucu 2 mm önde
    same = _evaluate(scene, scene.model_dir(tmp_path, "same", scene.truth), setb)
    nose = _evaluate(scene, scene.model_dir(tmp_path, "nose", longer), setb)
    assert nose["summary"]["views_measured"] == ["below", "front", "right90"]
    assert nose["views"]["front"]["camera"]["yaw_deg"] == pytest.approx(
        0.0, abs=0.3
    )  # kamera burnu kullanmaz
    assert nose["summary"]["profile_contour_mm"] > same["summary"]["profile_contour_mm"] + 0.4
    # Profil biçimi: burun ucu bölümü öne taşar, burun kökü yerinde kalır
    tip_key, root_key = "profile_nose_tip_signed_mm", "profile_nose_root_signed_mm"
    assert nose["summary"][tip_key] > same["summary"][tip_key] + 0.8
    assert abs(nose["summary"][root_key] - same["summary"][root_key]) < 0.4
    assert nose["summary"]["profile_contour_signed_mm"] > 0.4  # modelin burnu önde
    assert nose["summary"]["profile_contour_max_mm"] > 1.5  # uçtaki 2 mm, bant ortalamasında seyrelir
    assert nose["views"]["right90"]["landmark_nose_mm"] > same["views"]["right90"]["landmark_nose_mm"] + 0.3
    assert nose["summary"]["defects_total"] == 0  # düzgün değişiklik kusur değildir
    assert same == _evaluate(scene, scene.model_dir(tmp_path, "same2", scene.truth), setb)  # belirlenimci


def _load_cli():
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts" / "eval_likeness.py"
    spec = importlib.util.spec_from_file_location("eval_likeness_cli", script)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def test_cli_run_dir_is_never_shared(tmp_path: Path) -> None:
    """Aynı saniyede başlayan iki ölçüm aynı klasöre yazıp birbirinin JSON'ını ezmez."""
    claim = _load_cli().claim_run_dir
    dirs = [claim(tmp_path / "eval" / "deneme", "20261209-141654_abc1234") for _ in range(3)]
    assert [d.name for d in dirs] == [
        "20261209-141654_abc1234",
        "20261209-141654_abc1234-2",
        "20261209-141654_abc1234-3",
    ]
    assert all(d.is_dir() and not any(d.iterdir()) for d in dirs)


@needs_flame
@pytest.mark.usefixtures("fake_detectors")
def test_cli_writes_numbers_only_json(
    scene: _Scene, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    cli = _load_cli()
    monkeypatch.setattr(cli, "REPO", tmp_path)  # git deposu değil: sürüm "bilinmiyor"
    setb = tmp_path / "data" / "capture" / "deneme" / "B"
    setb.mkdir(parents=True)
    for slot in ("front", "right90"):
        (setb / f"{slot}.png").write_bytes((scene.setb / f"{slot}.png").read_bytes())
    model_dir = scene.model_dir(tmp_path, "model", scene.truth)

    assert cli.main(["deneme", "--model", str(model_dir)]) == 0
    out = capsys.readouterr().out
    assert "Profilde burun konturu hatası" in out and "✔" in out
    (json_path,) = (tmp_path / "data" / "eval" / "deneme").glob("*/olcum.json")
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    assert doc["schema"] == cli.SCHEMA and doc["person"] == "deneme"
    assert doc["model"]["warnings"] == ["PROFILE_DROPPED"]
    assert doc["views"]["below"] == {"status": "missing"}
    assert doc["summary"]["views_measured"] == ["front", "right90"]
    text = json_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in text and ".png" not in text  # yol ya da dosya adı yazılmaz
    assert cli.main(["yok"]) == 2  # Set B yok


def test_cli_runs_as_make_does() -> None:
    """make eval gibi: cd backend && python ../scripts/eval_likeness.py. sys.path[0] betiğin klasörüdür;
    betik backend'i kendisi eklemezse app bulunamaz (pytest pythonpath ayarı bunu gizler)."""
    import os
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[2] / "scripts" / "eval_likeness.py"
    proc = subprocess.run(
        [sys.executable, str(script), "__olmayan_kisi__"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )
    assert proc.returncode == 2, proc.stderr[-500:]
    assert "Set B bulunamadı" in proc.stderr


@needs_flame
def test_profile_contour_is_robust_to_biased_yolo_points(
    scene: _Scene, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """YOLO-pose'un 18 noktasının çoğu burunda: burun noktaları kaymışsa PnP kamerası şaşar. Burun kontur ölçüsü
    yine de doğru kalmalı (kontur hizası düzlem içini düzeltir) ve YOLO nokta hatası özete karışmamalı."""
    from app.pipeline import landmarks, segmentation

    def fake(rgb: np.ndarray, slot: str | None = None) -> object:
        return scene.observation(rgb, slot, yolo=slot in likeness.PROFILE_VIEWS, nose_bias_px=15.0)

    monkeypatch.setattr(landmarks, "detect_with_fallback", fake)
    monkeypatch.setattr(segmentation, "segment", _Scene.masks)
    setb = tmp_path / "B"
    setb.mkdir()
    for slot in ("front", "right90"):
        (setb / f"{slot}.png").write_bytes((scene.setb / f"{slot}.png").read_bytes())
    result = _evaluate(scene, scene.model_dir(tmp_path, "same", scene.truth), setb)
    view, summary = result["views"]["right90"], result["summary"]
    assert view["landmark_source"] == "yolo_pose"
    assert view["camera"]["method"] == "pnp+contour"
    assert view["camera"]["pnp_nose_points"] is False and view["camera"]["pnp_points"] == 5
    assert view["camera"]["yaw_deg"] == pytest.approx(90.0, abs=1.0)  # kaymış burun kamerayı bozmaz
    assert view["camera"]["pitch_deg"] == pytest.approx(0.0, abs=1.0)
    assert view["profile_contour_mm"] < 0.6
    assert view["landmark_nose_mm"] > 3.0  # kayma burun nokta hatasında görünür, kamerada değil
    assert summary["landmark_mm"] < 0.01  # yalnız MediaPipe görünümü (front)
    assert summary["landmark_profile_mm"] == view["landmark_mm"]


def test_eye_aperture_errors_signed_along_the_lid_axis() -> None:
    """Açıklık farkı fotoğraftaki alt → üst kapak yönünde ölçülür: baş eğikken de aynı sonuç (1.1)."""
    mp = np.array([159, 158, 145, 153, 386, 385, 374, 380, 1])
    target = np.array(
        [
            [100, 100],
            [104, 100],
            [100, 110],
            [104, 110],
            [200, 100],
            [204, 100],
            [200, 110],
            [204, 110],
            [0, 0],
        ],
        dtype=np.float64,
    )
    proj = target.copy()
    proj[[0, 1], 1] -= 3.0  # sağ gözün üst kapağı modelde 3 px yukarıda: göz 3 px daha açık
    z, focal = np.full(len(mp), 0.5), 500.0  # 1 px = 1 mm
    ok = np.ones(len(mp), dtype=bool)
    out = likeness.eye_aperture_errors(proj, z, target, ok, mp, focal)
    assert out == pytest.approx(
        {"eye_aperture_mm": 1.5, "eye_aperture_signed_mm": 1.5, "eye_upper_lid_mm": 1.5, "eyes_measured": 2}
    )
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])  # baş 90° eğik: sayılar değişmez
    assert likeness.eye_aperture_errors(proj @ rot.T, z, target @ rot.T, ok, mp, focal) == pytest.approx(out)
    ok[2] = False  # sağ gözün alt kapağı görünmüyor: yalnız sol göz sayılır
    assert likeness.eye_aperture_errors(proj, z, target, ok, mp, focal) == pytest.approx(
        {"eye_aperture_mm": 0.0, "eye_aperture_signed_mm": 0.0, "eye_upper_lid_mm": 0.0, "eyes_measured": 1}
    )
    assert likeness.eye_aperture_errors(proj, z, target, ok, mp[:4], focal) == {}  # sol göz noktası yok


def _eye_opening_scene(
    shift_right_px: float = 0.0, drop_left: bool = False
) -> tuple[SimpleNamespace, Camera, object, np.ndarray, np.ndarray]:
    """Önden kamera (1 px = 1 mm), iki elips göz konturu ve çizimde aynı yerde (ya da kaymış) göz küreleri."""
    import cv2

    from app.eval.render import Render
    from app.pipeline.texture.projection import MP_EYE_CONTOURS

    h, w = 120, 200
    k = np.array([[500.0, 0, 100], [0, 500.0, 60], [0, 0, 1]])
    r = np.diag([1.0, -1.0, -1.0])
    cam = Camera("front", k, r, -r @ np.array([0.0, 0.0, 0.5]), w, h)
    lm = np.full((478, 2), np.nan)
    polys = []
    for contour, cx, sign in ((MP_EYE_CONTOURS[0], 60.0, 1.0), (MP_EYE_CONTOURS[1], 140.0, -1.0)):
        ang = math.pi * (1.0 if sign > 0 else 0.0) + sign * np.arange(16) * math.pi / 8
        pts = np.stack([cx + 20 * np.cos(ang), 60 - 8 * np.sin(ang)], axis=1)
        lm[list(contour)] = pts
        polys.append(pts)
    vertices = np.zeros((5023, 3))
    vertices[4477:5023] = [-0.03, 0.0, 0.0]  # kişinin sağ gözü (−X), görüntünün solunda
    vertices[3931:4477] = [0.03, 0.0, 0.0]
    faces = np.array([[0, 1, 2], [4477, 4478, 4479], [3931, 3932, 3933]])
    face = np.zeros((h, w), np.int64)
    for i, (pts, dx) in enumerate(((polys[0], shift_right_px), (polys[1], 0.0))):
        if i == 1 and drop_left:
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(pts + [dx, 0.0]).astype(np.int32)], 1)
        face[m.astype(bool)] = i + 1
    render = Render(
        hit=np.ones((h, w), bool),
        face=face,
        bary=np.zeros((h, w, 3), np.float32),
        depth=np.full((h, w), 0.5),
        rgb=None,
    )
    return SimpleNamespace(landmarks_px=lm, valid=None), cam, render, faces, vertices


def test_eye_opening_errors_overlap_and_offset() -> None:
    """Gömmeden bağımsız göz ölçüsü: görünen küre konturla çakışınca IoU 1; dış köşeye kayınca + eksen farkı."""
    out = likeness.eye_opening_errors(*_eye_opening_scene())
    assert out["eye_opening_eyes"] == 2
    assert out["eye_opening_iou"] == pytest.approx(1.0)
    assert out["eye_opening_missing"] == pytest.approx(0.0) and out["eye_opening_spill"] == pytest.approx(0.0)
    assert out["eye_opening_axis_mm"] == pytest.approx(0.0, abs=1e-6)
    # sağ gözün küresi 5 px (= 5 mm) görüntüde sola, yani o gözün dış köşesine kaymış
    out = likeness.eye_opening_errors(*_eye_opening_scene(shift_right_px=-5.0))
    assert out["eye_opening_axis_mm"] == pytest.approx(2.5, abs=0.2)  # iki gözün ortalaması
    assert out["eye_opening_perp_mm"] == pytest.approx(0.0, abs=0.2)
    assert out["eye_opening_iou"] < 0.95 and out["eye_opening_spill"] > 0.05
    # küresi çizimde görünmeyen göz sayılmaz
    assert likeness.eye_opening_errors(*_eye_opening_scene(drop_left=True))["eye_opening_eyes"] == 1


def _nostril_scene(model_dx: float = 0.0, model_scale: float = 1.0) -> tuple:
    """Alttan çizim: iki burun deliği cebi (görünen yüz 1), çevresi burun tabanı (yüz 0); 1 px = 0,3 mm.
    Fotoğrafta delikler koyu elips; modelin çiziminde aynı yerde (ya da kaymış, ölçekli)."""
    import cv2

    from app.eval.render import Render

    h, w = 120, 200
    face = np.zeros((h, w), np.int64)
    photo = np.full((h, w, 3), 200, np.uint8)
    model = np.full((h, w, 3), 200 / 255.0, np.float32)
    pocket = np.zeros((h, w), np.uint8)
    for cx in (70, 130):  # sağ ve sol delik
        cv2.ellipse(pocket, (cx, 60), (14, 9), 0, 0, 360, 1, -1)
        cv2.ellipse(photo, (cx, 60), (10, 6), 0, 0, 360, (20, 15, 15), -1)
        size = (round(10 * model_scale), round(6 * model_scale))
        cv2.ellipse(model, (cx + round(model_dx), 60), size, 0, 0, 360, (0.08, 0.06, 0.06), -1)
    face[pocket.astype(bool)] = 1
    faces = np.array([[0, 1, 2], [10, 11, 12]])  # yüz 0 burun tabanı, yüz 1 cep
    render = Render(
        hit=np.ones((h, w), bool),
        face=face,
        bary=np.zeros((h, w, 3), np.float32),
        depth=np.full((h, w), 0.15),  # odak 500 → 1 px = 0,3 mm
        rgb=model,
    )
    return render, photo, faces, np.array([10, 11, 12]), np.array([0, 1, 2]), 500.0


def test_nostril_errors_overlap_area_and_offset() -> None:
    """Burun delikleri (1.6): aynı yerde IoU ~1; büyük model delikleri alan oranında, kayık olanlar merkez farkında."""
    out = likeness.nostril_errors(*_nostril_scene())
    assert out["nostrils_measured"] == 2
    assert out["nostril_iou"] > 0.9 and out["nostril_area_ratio"] == pytest.approx(1.0, abs=0.1)
    assert out["nostril_offset_mm"] < 0.15
    big = likeness.nostril_errors(*_nostril_scene(model_scale=1.3))
    assert big["nostril_area_ratio"] == pytest.approx(1.69, abs=0.2)  # 1,3² alan
    moved = likeness.nostril_errors(*_nostril_scene(model_dx=5.0))
    assert moved["nostril_offset_mm"] == pytest.approx(1.5, abs=0.15)  # 5 px = 1,5 mm
    assert moved["nostril_iou"] < out["nostril_iou"]
