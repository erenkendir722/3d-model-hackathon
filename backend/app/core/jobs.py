"""Bellek içi iş deposu ve tek işçili kuyruk. Sahip: Eren.

İşler sırayla çalışır (max_workers=1): 8 GB'lık demo makinesinde iki akışın aynı anda
belleği paylaşması ikisini de yavaşlatır. İş klasörü: <data_dir>/<job_id>/{inputs,outputs}.
"""

import re
import shutil
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from app.api.schemas import JobStatus

JOB_ID_PATTERN = r"^[0-9a-f]{8}$"
_JOB_ID_RE = re.compile(JOB_ID_PATTERN)


class JobStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self._jobs: dict[str, JobStatus] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job")

    def create(self) -> JobStatus:
        with self._lock:
            job_id = uuid.uuid4().hex[:8]
            while job_id in self._jobs:
                job_id = uuid.uuid4().hex[:8]
            job = JobStatus(job_id=job_id, status="queued")
            self._jobs[job_id] = job
        self.inputs_dir(job_id).mkdir(parents=True, exist_ok=True)
        self.outputs_dir(job_id).mkdir(parents=True, exist_ok=True)
        return job.model_copy()

    def get(self, job_id: str) -> JobStatus | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy(deep=True) if job else None

    def update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:  # iş bu arada silinmiş
                return
            self._jobs[job_id] = job.model_copy(update=fields)

    def delete(self, job_id: str) -> bool:
        if not _JOB_ID_RE.match(job_id):
            return False
        with self._lock:
            existed = self._jobs.pop(job_id, None) is not None
        job_dir = self.job_dir(job_id)
        if job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)
            existed = True
        return existed

    def submit(self, fn: Callable[..., None], *args: Any) -> None:
        self._executor.submit(fn, *args)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def job_dir(self, job_id: str) -> Path:
        return self.data_dir / job_id

    def inputs_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "inputs"

    def outputs_dir(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "outputs"
