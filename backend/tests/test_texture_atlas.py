"""UV atlası: hazır UV düzeni (FLAME OBJ'si) ve topolojiye göre atlas seçimi. Sentetik mesh, yüz verisi yok."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from app.pipeline import orchestrator
from app.pipeline.io import LoadedImage
from app.pipeline.texture.uv_raster import atlas_from_uv_layout, read_obj_uv_layout

_HAS_BAKE = all(importlib.util.find_spec(m) is not None for m in ("open3d", "xatlas", "cv2"))
needs_bake = pytest.mark.skipif(not _HAS_BAKE, reason="doku pişirme: make setup-pipeline")


def test_uv_layout_splits_seam_vertices_and_keeps_face_order() -> None:
    # iki üçgen ortak kenarı paylaşır; 2 numaralı vertex dikişte iki farklı UV alır
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    uv_coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.9, 0.9]])
    uv_faces = np.array([[0, 1, 2], [0, 4, 3]])
    atlas = atlas_from_uv_layout(faces, uv_coords, uv_faces)

    assert len(atlas.vmapping) == 5  # 4 vertex + dikişte çoğalan 1
    assert np.array_equal(atlas.vmapping[atlas.faces], faces)  # yüz sırası ve köşeler korunur
    assert np.allclose(atlas.uvs[atlas.faces[0]], [[0, 1], [1, 1], [1, 0]])  # OBJ → glTF: v → 1 - v
    assert np.allclose(atlas.uvs[atlas.faces[1]][1], [0.9, 0.1])


def test_uv_layout_rejects_mismatched_faces() -> None:
    with pytest.raises(ValueError):
        atlas_from_uv_layout(np.zeros((2, 3), int), np.zeros((3, 2)), np.zeros((3, 3), int))


def test_read_obj_uv_layout_fans_polygons_and_resolves_negative_indices(tmp_path: Path) -> None:
    obj = tmp_path / "sablon.obj"
    obj.write_text(
        "# yalnız UV düzeni okunur\n"
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
        "f 1/1/1 2/2/1 3/3/1 4/4/1\n"  # dörtgen → 2 üçgen
        "f -4/-4 -2/-2 -1/-1\n",  # negatif indeks: sondan
        encoding="utf-8",
    )
    faces, uv_coords, uv_faces = read_obj_uv_layout(obj)
    assert faces.tolist() == [[0, 1, 2], [0, 2, 3], [0, 2, 3]]
    assert uv_faces.tolist() == [[0, 1, 2], [0, 2, 3], [0, 2, 3]]
    assert uv_coords.shape == (4, 2)


def test_read_obj_uv_layout_requires_uvs(tmp_path: Path) -> None:
    obj = tmp_path / "uvsuz.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nf 1 2 3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_obj_uv_layout(obj)


def test_prepare_topology_uses_matching_obj_uvs(tmp_path: Path) -> None:
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    obj = tmp_path / "sablon.obj"
    obj.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3\nf 1/1 3/3 4/4\n",
        encoding="utf-8",
    )
    atlas = orchestrator.prepare_topology(verts, faces, uv_layout_obj=obj)
    assert np.allclose(atlas.uvs[atlas.faces[0]], [[0, 1], [1, 1], [1, 0]])
    assert orchestrator._atlas_for(verts, faces) is atlas  # önbellekten: iş sırasında yeniden kurulmaz


def _fitted_context(verts: np.ndarray, faces: np.ndarray) -> orchestrator.Context:
    """Oturtma çıktısını taklit eder: yer tutucudan FARKLI ve DAHA BÜYÜK bir topoloji (FLAME 5023 > 3009)."""
    x = np.linspace(0, 255, 600, dtype=np.uint8)
    rgb = np.stack([np.tile(x, (800, 1))] * 3, axis=-1)
    front = LoadedImage(rgb=rgb, focal_35mm=None, original_size=(600, 800))
    ctx = orchestrator.Context(inputs=orchestrator.JobInputs(photos={}))
    ctx.images = {"front": front}
    ctx.vertices, ctx.faces, ctx.topology = verts, faces, "FLAME2023"
    ctx.cameras = [orchestrator._default_front_camera(front)]
    return ctx


@needs_bake
def test_bake_uses_atlas_of_fitted_topology(monkeypatch) -> None:
    verts, faces = orchestrator._ellipsoid_head.__wrapped__(56, 80)
    placeholder_verts, _ = orchestrator._ellipsoid_head()
    assert len(verts) > len(placeholder_verts)
    orchestrator._placeholder_atlas()  # yer tutucu atlası önbellekte olsa bile seçilmemeli

    def no_fallback(ctx: orchestrator.Context) -> None:
        raise AssertionError("doku yedeğe düştü: atlas topolojiyle uyuşmadı")

    monkeypatch.setattr(orchestrator, "_front_projection_texture", no_fallback)
    monkeypatch.setenv("BURUN_TEXTURE_SIZE", "256")
    orchestrator.get_settings.cache_clear()
    try:
        ctx = _fitted_context(verts, faces)
        orchestrator._stage_texture(ctx)
    finally:
        orchestrator.get_settings.cache_clear()

    assert ctx.mesh is not None and ctx.texture_jpeg
    assert len(ctx.mesh.faces) == len(faces)
    assert np.array_equal(ctx.mesh.vertex_map[ctx.mesh.faces], faces)  # GLB yüzleri = mesh'in kendi yüzleri
    assert set(ctx.mesh.vertex_map.tolist()) == set(range(len(verts)))


@needs_bake
def test_stale_context_atlas_is_replaced() -> None:
    verts, faces = orchestrator._ellipsoid_head.__wrapped__(40, 56)
    ctx = _fitted_context(verts, faces)
    ctx.atlas = orchestrator._placeholder_atlas()  # başka topolojinin atlası
    assert not orchestrator._atlas_fits(ctx.atlas, ctx)
    ctx.atlas = orchestrator._atlas_for(verts, faces)
    assert orchestrator._atlas_fits(ctx.atlas, ctx)
