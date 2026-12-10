"""FLAME 2023 kafa şablonu yükleyici ve PyTorch LBS katmanı. Sahip: Ayhan.

FLAME .pkl dosyaları eski `chumpy` nesneleri içerdiği için Python 3.11+'da doğrudan açılamaz.
Bu modül sahte (stub) bir `chumpy` modülüyle .pkl dosyasını bir kez açıp `assets/flame/flame_cached.npz`
olarak önbelleğe yazar; sonraki tüm çalışmalar hızlıca .npz dosyasını okur.

Birim ve Çerçeve (docs/conventions.md):
    Birim: metre (m).
    Çerçeve: +Y yukarı, +Z ileri (burun yönü), +X kişinin solu (sağ el kuralı).
"""

import logging
import pickle
import sys
import types
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from app.config import get_settings

log = logging.getLogger(__name__)

FLAME_VERTEX_COUNT = 5023
FLAME_FACE_COUNT = 9976


@dataclass
class FlameData:
    """Saf NumPy FLAME şablon verisi (metre cinsinden)."""

    v_template: np.ndarray      # (5023, 3) float32, metre
    faces: np.ndarray           # (9976, 3) int64
    shapedirs: np.ndarray       # (5023, 3, N_betas) float32 (ilk 300 şekil, sonraki 100 ifade)
    posedirs: np.ndarray        # (N_pose_feat, 15069) veya (5023, 3, 36) float32
    j_regressor: np.ndarray     # (5, 5023) float32 (0:global, 1:boyun, 2:çene, 3:sol göz, 4:sağ göz)
    kintree_table: np.ndarray   # (2, 5) int64
    weights: np.ndarray         # (5023, 5) float32 LBS ağırlıkları
    source_name: str            # kullanılan kaynak dosya adı


def _install_chumpy_stub() -> None:
    """Eski FLAME pickle dosyalarını chumpy kurmadan çözmek için hafif sahte modül."""
    if "chumpy" in sys.modules:
        return

    chumpy_mod = types.ModuleType("chumpy")
    ch_mod = types.ModuleType("chumpy.ch")
    reordering_mod = types.ModuleType("chumpy.reordering")
    utils_mod = types.ModuleType("chumpy.utils")

    class Ch:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __setstate__(self, state: Any) -> None:
            if isinstance(state, dict):
                self.__dict__.update(state)

        @property
        def r(self) -> np.ndarray:
            if "x" in self.__dict__:
                return np.asarray(self.__dict__["x"])
            for key in ("a", "arr", "data"):
                if key in self.__dict__:
                    return np.asarray(self.__dict__[key])
            return np.zeros((1,), dtype=np.float64)

    class Select(Ch):
        @property
        def r(self) -> np.ndarray:
            a = self.__dict__.get("a")
            idxs = self.__dict__.get("idxs")
            base = a.r if hasattr(a, "r") else np.asarray(a)
            return np.asarray(base).ravel()[idxs]

    ch_mod.Ch = Ch  # type: ignore[attr-defined]
    chumpy_mod.Ch = Ch  # type: ignore[attr-defined]
    chumpy_mod.array = np.array  # type: ignore[attr-defined]
    reordering_mod.Select = Select  # type: ignore[attr-defined]

    sys.modules["chumpy"] = chumpy_mod
    sys.modules["chumpy.ch"] = ch_mod
    sys.modules["chumpy.reordering"] = reordering_mod
    sys.modules["chumpy.utils"] = utils_mod


def _to_float32(obj: Any) -> np.ndarray:
    if hasattr(obj, "r"):
        return np.asarray(obj.r, dtype=np.float32)
    if hasattr(obj, "toarray"):
        return np.asarray(obj.toarray(), dtype=np.float32)
    return np.asarray(obj, dtype=np.float32)


def _flame_pkl_rank(path: Path) -> int | None:
    """Küçük sayı = öncelikli. Resmi FLAME 2023 Open > FLAME 2023 > generic_model (HF aynası, geçici)."""
    stem = path.stem.lower()
    if "no_jaw" in stem:  # LBS katmanı çene dahil 5 eklem bekler
        return None
    if stem.startswith("flame2023") and "open" in stem:
        return 0
    if stem.startswith("flame2023"):
        return 1
    if stem == "generic_model":
        return 2
    return None


def _find_flame_pkl(flame_dir: Path) -> Path | None:
    """Kullanılacak FLAME .pkl dosyasını bulur.

    Ad büyük/küçük harfe duyarsız eşlenir; zip bir alt klasöre açılmışsa orası da taranır.
    """
    if not flame_dir.is_dir():
        return None
    ranked = []
    for cand in sorted([*flame_dir.glob("*.pkl"), *flame_dir.glob("*/*.pkl")]):
        rank = _flame_pkl_rank(cand)
        if rank is not None and cand.is_file() and cand.stat().st_size > 100_000:
            ranked.append((rank, cand))
    return min(ranked, key=lambda rc: rc[0])[1] if ranked else None


def _convert_pkl_to_npz(pkl_path: Path, npz_path: Path) -> None:
    _install_chumpy_stub()
    with pkl_path.open("rb") as fh:
        raw = pickle.load(fh, encoding="latin1")

    v_template = _to_float32(raw["v_template"])
    faces = np.asarray(raw["f"], dtype=np.int64)
    shapedirs = _to_float32(raw["shapedirs"])
    posedirs = _to_float32(raw["posedirs"])
    j_regressor = _to_float32(raw["J_regressor"])
    kintree = np.asarray(raw["kintree_table"], dtype=np.int64)
    weights = _to_float32(raw["weights"])

    # Gömme, bölge önerisi ve doku bu topolojiye bağlı: farklıysa önbellek yazılmaz
    if v_template.shape != (FLAME_VERTEX_COUNT, 3) or faces.shape != (FLAME_FACE_COUNT, 3):
        raise ValueError(
            f"{pkl_path.name} beklenen FLAME topolojisinde değil: v={v_template.shape}, f={faces.shape} "
            f"(beklenen ({FLAME_VERTEX_COUNT}, 3) ve ({FLAME_FACE_COUNT}, 3))"
        )
    if shapedirs.shape[-1] < 400:
        log.warning("%s: %d şekil+ifade bileşeni var (300+100 bekleniyordu)", pkl_path.name, shapedirs.shape[-1])

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        v_template=v_template,
        faces=faces,
        shapedirs=shapedirs,
        posedirs=posedirs,
        j_regressor=j_regressor,
        kintree_table=kintree,
        weights=weights,
        source_name=np.array(pkl_path.name),
    )
    log.info("FLAME .pkl -> .npz önbelleğe yazıldı: %s (kaynak: %s)", npz_path, pkl_path.name)


@lru_cache(maxsize=1)
def load_flame_data() -> FlameData:
    """FLAME şablonunu önbellekteki .npz'den (yoksa .pkl'den dönüştürerek) yükler."""
    flame_dir = get_settings().assets_dir / "flame"
    pkl_path = _find_flame_pkl(flame_dir)
    npz_path = flame_dir / "flame_cached.npz"

    # Kaynak dosya değiştiyse (ör. resmi FLAME 2023 Open konduysa) ya da daha yeniyse önbelleği tazele
    need_rebuild = not npz_path.is_file()
    if not need_rebuild and pkl_path is not None:
        with np.load(npz_path, allow_pickle=False) as cached:
            prev_src = str(cached["source_name"]) if "source_name" in cached else ""
        need_rebuild = prev_src != pkl_path.name or pkl_path.stat().st_mtime > npz_path.stat().st_mtime

    if need_rebuild:
        if pkl_path is None:
            raise FileNotFoundError(
                f"FLAME modeli bulunamadı ({flame_dir}). 'assets/flame/flame2023_Open.pkl' dosyasını ekleyin."
            )
        _convert_pkl_to_npz(pkl_path, npz_path)

    with np.load(npz_path, allow_pickle=False) as d:
        return FlameData(
            v_template=d["v_template"].astype(np.float32),
            faces=d["faces"].astype(np.int64),
            shapedirs=d["shapedirs"].astype(np.float32),
            posedirs=d["posedirs"].astype(np.float32),
            j_regressor=d["j_regressor"].astype(np.float32),
            kintree_table=d["kintree_table"].astype(np.int64),
            weights=d["weights"].astype(np.float32),
            source_name=str(d["source_name"]) if "source_name" in d else "flame_cached.npz",
        )


def _batch_rodrigues(rot_vecs: Any) -> Any:
    """(B, 3) eksen-açı vektörlerini (B, 3, 3) rotasyon matrislerine çevirir (PyTorch diferansiyellenebilir)."""
    import torch

    batch_size = rot_vecs.shape[0]
    angle = torch.norm(rot_vecs + 1e-8, dim=1, keepdim=True)
    rot_dir = rot_vecs / angle

    cos = torch.unsqueeze(torch.cos(angle), dim=1)
    sin = torch.unsqueeze(torch.sin(angle), dim=1)

    rx, ry, rz = torch.split(rot_dir, 1, dim=1)
    zeros = torch.zeros((batch_size, 1), dtype=rot_vecs.dtype, device=rot_vecs.device)
    k_mat = torch.cat([zeros, -rz, ry, rz, zeros, -rx, -ry, rx, zeros], dim=1).view((batch_size, 3, 3))

    ident = torch.eye(3, dtype=rot_vecs.dtype, device=rot_vecs.device).unsqueeze(dim=0)
    return ident + sin * k_mat + (1.0 - cos) * torch.bmm(k_mat, k_mat)


class FlameModel:
    """Diferansiyellenebilir PyTorch FLAME katmanı (şekil β + ifade ψ + çene/boyun LBS)."""

    def __init__(self, n_shape: int = 100, n_expr: int = 20, device: str = "cpu") -> None:
        import torch

        data = load_flame_data()
        self.device = torch.device(device)
        self.n_shape = min(n_shape, 300, data.shapedirs.shape[2])
        max_expr = max(0, data.shapedirs.shape[2] - 300)
        self.n_expr = min(n_expr, max_expr) if max_expr > 0 else 0
        self.faces_np = data.faces

        self.v_template = torch.tensor(data.v_template, dtype=torch.float32, device=self.device)
        self.shape_dirs = torch.tensor(
            data.shapedirs[:, :, : self.n_shape], dtype=torch.float32, device=self.device
        )
        if self.n_expr > 0:
            self.expr_dirs = torch.tensor(
                data.shapedirs[:, :, 300 : 300 + self.n_expr], dtype=torch.float32, device=self.device
            )
        else:
            self.expr_dirs = torch.zeros((FLAME_VERTEX_COUNT, 3, 0), dtype=torch.float32, device=self.device)

        # posedirs şekli (5023, 3, 36) -> (36, 15069)
        pdirs = data.posedirs
        if pdirs.ndim == 3:
            pdirs = pdirs.reshape(-1, pdirs.shape[-1]).T
        self.posedirs = torch.tensor(pdirs, dtype=torch.float32, device=self.device)
        self.j_regressor = torch.tensor(data.j_regressor, dtype=torch.float32, device=self.device)
        self.parents = data.kintree_table[0].tolist()
        self.lbs_weights = torch.tensor(data.weights, dtype=torch.float32, device=self.device)

    def __call__(
        self,
        shape_params: Any | None = None,
        expr_params: Any | None = None,
        jaw_pose: Any | None = None,
        neck_pose: Any | None = None,
    ) -> tuple[Any, Any]:
        """(vertices [B, 5023, 3], joints [B, 5, 3]) metre cinsinden döndürür."""
        import torch

        bsz = 1
        for t in (shape_params, expr_params, jaw_pose, neck_pose):
            if t is not None:
                bsz = t.shape[0]
                break

        if shape_params is None:
            shape_params = torch.zeros((bsz, self.n_shape), dtype=torch.float32, device=self.device)
        if expr_params is None:
            expr_params = torch.zeros((bsz, self.n_expr), dtype=torch.float32, device=self.device)
        if jaw_pose is None:
            jaw_pose = torch.zeros((bsz, 3), dtype=torch.float32, device=self.device)
        if neck_pose is None:
            neck_pose = torch.zeros((bsz, 3), dtype=torch.float32, device=self.device)

        v_shaped = self.v_template.unsqueeze(0) + torch.einsum("vcd,bd->bvc", self.shape_dirs, shape_params)
        if self.n_expr > 0 and expr_params.shape[1] > 0:
            v_shaped = v_shaped + torch.einsum("vcd,bd->bvc", self.expr_dirs, expr_params)

        joints = torch.einsum("jv,bvc->bjc", self.j_regressor, v_shaped)

        zero3 = torch.zeros((bsz, 3), dtype=torch.float32, device=self.device)
        # 5 eklem: [global(0), neck(1), jaw(2), left_eye(3), right_eye(4)]
        full_pose = torch.cat([zero3, neck_pose, jaw_pose, zero3, zero3], dim=1)  # (B, 15)
        rot_mats = _batch_rodrigues(full_pose.view(-1, 3)).view(bsz, 5, 3, 3)

        ident = torch.eye(3, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)
        pose_feature = (rot_mats[:, 1:, :, :] - ident).view(bsz, -1)  # (B, 36)
        if pose_feature.shape[1] == self.posedirs.shape[0]:
            v_posed = v_shaped + torch.matmul(pose_feature, self.posedirs).view(bsz, FLAME_VERTEX_COUNT, 3)
        else:
            v_posed = v_shaped

        # Kinematik zincir (LBS)
        j_transformed = []
        a_mats = []
        for j_idx in range(5):
            r_j = rot_mats[:, j_idx]  # (B, 3, 3)
            p_idx = self.parents[j_idx]
            if j_idx == 0 or p_idx < 0:
                t_j = joints[:, 0].unsqueeze(-1)  # (B, 3, 1)
                mat = torch.zeros((bsz, 4, 4), dtype=torch.float32, device=self.device)
                mat[:, :3, :3] = r_j
                mat[:, :3, 3:] = t_j
                mat[:, 3, 3] = 1.0
                a_mats.append(mat)
                j_transformed.append(joints[:, 0])
            else:
                rel_j = (joints[:, j_idx] - joints[:, p_idx]).unsqueeze(-1)
                local_m = torch.zeros((bsz, 4, 4), dtype=torch.float32, device=self.device)
                local_m[:, :3, :3] = r_j
                local_m[:, :3, 3:] = rel_j
                local_m[:, 3, 3] = 1.0
                mat = torch.bmm(a_mats[p_idx], local_m)
                a_mats.append(mat)
                j_transformed.append(mat[:, :3, 3])

        joints_out = torch.stack(j_transformed, dim=1)
        a_stack = torch.stack(a_mats, dim=1)  # (B, 5, 4, 4)

        # Dinamik ofset çıkarma: A_rel = A * [I | -J_0]
        j_homog = torch.cat(
            [joints, torch.zeros((bsz, 5, 1), dtype=torch.float32, device=self.device)], dim=2
        ).unsqueeze(-1)
        a_rel = a_stack.clone()
        a_rel[:, :, :, 3:] = a_rel[:, :, :, 3:] - torch.matmul(a_stack, j_homog)

        # Vertex başına ağırlıklı dönüşüm: T = sum_j w_{v,j} * A_rel_j
        t_verts = torch.einsum("vj,bjkl->bvkl", self.lbs_weights, a_rel)
        v_homog = torch.cat(
            [v_posed, torch.ones((bsz, FLAME_VERTEX_COUNT, 1), dtype=torch.float32, device=self.device)],
            dim=2,
        ).unsqueeze(-1)
        v_out = torch.matmul(t_verts, v_homog)[:, :, :3, 0]
        return v_out, joints_out


@lru_cache(maxsize=4)
def load_flame_model(device: str = "cpu", n_shape: int = 100) -> FlameModel:
    return FlameModel(n_shape=n_shape, device=device)
