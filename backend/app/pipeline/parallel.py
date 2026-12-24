"""Hesabı çekirdeklere bölme ve işi arka planda başlatma. Sahip: Eren.

numpy tek çekirdekte çalışır ama hesap sürerken Python kilidini bırakır. Satırları birbirinden bağımsız bir hesap
(barisentrik ara değer, maske, izdüşüm) bloklara bölünüp iş parçacıklarında yapılınca sonuç bayt bayt aynıdır; 4096'lık
atlasın ~10 milyon texel'inde 4–7 kat hızlıdır (24 Aralık). Satırları birleştiren hesap (toplam, sıralama) bölünmez.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np

ROW_THREADS = min(8, os.cpu_count() or 1)
ROW_BLOCK = 1 << 17
IMAGE_ROWS = 64  # görüntüde blok bu kadar satır (block=IMAGE_ROWS)


def rowwise(fn: Callable[..., Any], *arrays: np.ndarray, block: int = ROW_BLOCK) -> Any:
    """fn(*arrays) ile aynı sonuç; satırlar `block`'luk parçalarda yan yana hesaplanır.

    fn, aldığı satır sayısında dizi ya da diziler demeti döndürür; bir satırın sonucu yalnız o satıra bağlı olmalı."""
    n = len(arrays[0])
    if n <= block:
        return fn(*arrays)
    out: tuple[np.ndarray, ...] = ()
    many = False
    lock = threading.Lock()

    def run(start: int) -> None:
        nonlocal out, many
        at = slice(start, start + block)
        result = fn(*(a[at] for a in arrays))
        parts = result if isinstance(result, tuple) else (result,)
        with lock:  # sonucun türü ilk biten bloktan öğrenilir
            if not out:
                many = isinstance(result, tuple)
                out = tuple(np.empty((n, *part.shape[1:]), part.dtype) for part in parts)
        for whole, part in zip(out, parts, strict=True):
            whole[at] = part

    with ThreadPoolExecutor(ROW_THREADS) as pool:
        list(pool.map(run, range(0, n, block)))
    return out if many else out[0]


def in_background(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
    """fn'i ayrı bir iş parçacığında başlatır. Sonuç ya da hata, dönenin result()'ıyla alınır."""
    pool = ThreadPoolExecutor(1)
    try:
        return pool.submit(fn, *args, **kwargs)
    finally:
        pool.shutdown(wait=False)  # iş bitince iş parçacığı da biter
