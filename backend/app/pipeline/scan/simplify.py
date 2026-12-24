"""Mesh sadeleştirme, ayrı süreçte. Sahip: Eren.

Open3D'nin sadeleştirmesi tek çekirdekte saniyeler sürer ve o sırada Python'u kilitler (GIL): aynı süreçte yanında başka
iş yürümez. Ayrı süreç aynı kütüphaneyle bayt bayt aynı sonucu verir; açılışı ~0,4 sn, belleği ~0,5 GB. Süreç açılamaz ya
da yanıt vermezse iş burada yapılır.
"""

from __future__ import annotations

import io
import logging
import os
import subprocess
import sys

import numpy as np

log = logging.getLogger(__name__)

TIMEOUT_S = 300.0


def _simplify(v: np.ndarray, f: np.ndarray, target_faces: int) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f))
    mesh = mesh.simplify_quadric_decimation(target_faces)
    return np.asarray(mesh.vertices, np.float64), np.asarray(mesh.triangles, np.int64)


class Simplifier:
    """Süreç kurulurken açılır; mesh hazırlanana kadar kütüphanesini yükler."""

    def __init__(self) -> None:
        self._process: subprocess.Popen[bytes] | None = None
        try:
            # -P: betiğin klasörü sys.path'e girmesin (buradaki modüller kütüphanelerin adlarını örtmesin)
            command = [sys.executable, "-P", __file__]
            self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        except OSError:
            log.warning("sadeleştirme süreci açılamadı; aynı süreçte yapılacak", exc_info=True)

    def __call__(self, v: np.ndarray, f: np.ndarray, target_faces: int) -> tuple[np.ndarray, np.ndarray]:
        """(vertex'ler, üçgenler): en çok target_faces üçgenli mesh."""
        if self._process is not None:
            task = io.BytesIO()
            np.savez(task, v=v, f=f, target=target_faces)
            try:
                answer, _ = self._process.communicate(task.getvalue(), timeout=TIMEOUT_S)
                with np.load(io.BytesIO(answer), allow_pickle=False) as data:
                    return data["v"], data["f"]
            except Exception:
                log.warning("sadeleştirme süreci sonuç vermedi; aynı süreçte yapılıyor", exc_info=True)
            finally:
                self.close()
        return _simplify(v, f, target_faces)

    def close(self) -> None:
        """Süreç işi bitirmediyse kapatılır."""
        if self._process is not None and self._process.poll() is None:
            self._process.kill()
            self._process.communicate()
        self._process = None


def main() -> None:
    """Alt süreç: stdin'den mesh, stdout'a sadeleşmişi (npz). Kütüphanelerin yazdıkları stdout'a karışmaz."""
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    import open3d  # noqa: F401  # mesh beklenirken yüklenir

    task = sys.stdin.buffer.read()
    if not task:  # işten vazgeçildi
        return
    with np.load(io.BytesIO(task), allow_pickle=False) as data:
        v, f = _simplify(data["v"], data["f"], int(data["target"]))
    np.savez(out, v=v, f=f)
    out.close()


if __name__ == "__main__":
    main()
