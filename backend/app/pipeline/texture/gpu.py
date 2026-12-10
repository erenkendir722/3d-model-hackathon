"""Doku adımlarının GPU seçimi. Sahip: Eren.

Doku hesabı CUDA varsa ve `texture_gpu` açıksa torch ile GPU'da yapılır (multiband_gpu.py, projection_gpu.py).
GPU yolu hata verirse çağıran aynı adımı CPU'da yeniden yapar; sonuç yuvarlama farkı içinde aynıdır.
"""

from __future__ import annotations

from typing import Any


def texture_device() -> Any | None:
    """Doku GPU'da çalışacaksa torch CUDA cihazı, yoksa None (ayar kapalı, torch ya da CUDA yok)."""
    from app.config import get_settings, resolve_device

    settings = get_settings()
    if not settings.texture_gpu or resolve_device(settings.device) != "cuda":
        return None
    try:
        import torch
    except ImportError:
        return None
    return torch.device("cuda")
