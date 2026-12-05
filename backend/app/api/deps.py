from fastapi import Request

from app.core.jobs import JobStore


def get_store(request: Request) -> JobStore:
    return request.app.state.jobs
