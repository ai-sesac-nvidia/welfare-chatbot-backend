"""Validate model devices and report DB/Ollama readiness."""
from __future__ import annotations

import httpx

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from app.core.settings import Settings
    from app.db.repository import Repository

from app.services.errors import ServiceError


class DatabaseStatus(TypedDict):
    db: str
    database: str


class HealthStatus(DatabaseStatus):
    llm: str
    llm_live_verified: bool
    device: str
    ollama_device: str


def resolve_device(requested: str) -> str:
    if requested == 'cpu':
        return 'cpu'

    import torch

    available = {
        'cuda': torch.cuda.is_available(),
        'mps': torch.backends.mps.is_available(),
    }
    for device, enabled in available.items():
        if enabled and requested in ('auto', device):
            try:
                torch.zeros(1, device=device).add_(1).cpu()
            except RuntimeError:
                continue
            return device
    if requested == 'auto':
        return 'cpu'
    raise ServiceError('CONFIG_INVALID', 'device_unavailable')


def preflight(settings: Settings, repo: Repository, device: str) -> HealthStatus:
    state = repo.preflight()
    if not settings.llm_configured:
        raise ServiceError('LLM_UNAVAILABLE', 'not_configured')
    try:
        response = httpx.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/show",
            json={'model': settings.llm_model},
            timeout=settings.llm_timeout_seconds,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise ServiceError('LLM_UNAVAILABLE', 'model_preflight_failed', True) from exc
    return {
        **state, 'llm': 'available', 'llm_live_verified': True,
        'device': device, 'ollama_device': 'cpu' if settings.ollama_num_gpu == 0 else 'auto',
    }
