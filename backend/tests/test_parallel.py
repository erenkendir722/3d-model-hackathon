"""Çekirdeklere bölünen hesap ve arka plan işi (pipeline/parallel.py)."""

import threading

import numpy as np
import pytest

from app.pipeline.parallel import in_background, rowwise


@pytest.mark.parametrize("block", [1, 7, 999, 1000, 5000])
def test_satirlara_bolunen_hesap_ayni_sonucu_verir(block: int) -> None:
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(1000, 3)), rng.normal(size=1000).astype(np.float32)

    def both(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (a * b[:, None]).astype(np.float32), a[:, 0] > b

    whole, split = both(a, b), rowwise(both, a, b, block=block)
    assert [(x.dtype, x.tobytes()) for x in whole] == [(x.dtype, x.tobytes()) for x in split]
    assert rowwise(np.sin, b, block=block).tobytes() == np.sin(b).tobytes()  # tek dizi dönen, dizi döner


def test_bos_girdi_ve_bloktaki_hata() -> None:
    assert rowwise(lambda a: a * 2, np.zeros((0, 3))).shape == (0, 3)

    def fails(a: np.ndarray) -> np.ndarray:
        if a[0] >= 128:
            raise ValueError("blok bozuk")
        return a

    with pytest.raises(ValueError, match="blok bozuk"):
        rowwise(fails, np.arange(1000), block=64)


def test_arka_plan_isinin_sonucu_ya_da_hatasi_gelir() -> None:
    gate = threading.Event()
    job = in_background(lambda x, *, y: (gate.wait(5), x + y)[1], 1, y=2)
    assert not job.done()  # çağıran beklemez
    gate.set()
    assert job.result(5) == 3
    with pytest.raises(ZeroDivisionError):
        in_background(lambda: 1 / 0).result(5)
