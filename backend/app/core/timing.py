"""Aşama bazlı süre ölçümü. JobStatus.timings ve hız bütçesi (docs/architecture.md) için."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class StageTimer:
    started_at: float = field(default_factory=time.perf_counter)
    timings: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.timings[name] = round(time.perf_counter() - t0, 3)

    @property
    def elapsed(self) -> float:
        return round(time.perf_counter() - self.started_at, 3)
