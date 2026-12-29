"""Dispatch CP-SAT optimization jobs to Google Cloud Run Jobs via Admin API v2.

This module uses only the Python standard library so it works inside lean
Cloud Run Service containers without adding heavy gRPC client dependencies.
Inside Cloud Run, OAuth 2.0 access tokens are fetched automatically from the
instance metadata server; in tests or local scripts, pass a custom
``token_provider`` and ``http_post`` callable.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import os
from typing import Any
from urllib import request as urllib_request
from uuid import UUID

CLOUD_RUN_API_BASE = "https://run.googleapis.com/v2"
METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/"
    "instance/service-accounts/default/token"
)
# Maximum task timeout supported by Google Cloud Run Jobs (168 hours = 7 days).
MAX_CLOUD_RUN_TASK_TIMEOUT_SECONDS = 168 * 60 * 60

TokenProvider = Callable[[], str]
HttpPost = Callable[[str, Mapping[str, str], dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class CloudRunJobConfig:
    """Configuration identifying the target Cloud Run Job."""

    project_id: str
    region: str
    job_name: str
    container_name: str | None = None
    timeout_buffer_seconds: int = 60

    def __post_init__(self) -> None:
        if not self.project_id.strip():
            raise ValueError("project_id must be a non-empty string")
        if not self.region.strip():
            raise ValueError("region must be a non-empty string")
        if not self.job_name.strip():
            raise ValueError("job_name must be a non-empty string")
        if self.timeout_buffer_seconds < 0:
            raise ValueError("timeout_buffer_seconds must be non-negative")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> CloudRunJobConfig:
        """Build a CloudRunJobConfig from standard environment variables."""
        env = os.environ if environ is None else environ
        project_id = env.get("CLOUD_RUN_PROJECT", "").strip()
        region = env.get("CLOUD_RUN_REGION", "").strip()
        job_name = env.get("CLOUD_RUN_JOB", "").strip()
        missing = [
            name
            for name, value in (
                ("CLOUD_RUN_PROJECT", project_id),
                ("CLOUD_RUN_REGION", region),
                ("CLOUD_RUN_JOB", job_name),
            )
            if not value
        ]
        if missing:
            raise ValueError(
                f"Missing required environment variables: {', '.join(missing)}"
            )
        container_name = env.get("CLOUD_RUN_CONTAINER_NAME", "").strip() or None
        timeout_buffer = int(env.get("CLOUD_RUN_TIMEOUT_BUFFER", "60"))
        return cls(
            project_id=project_id,
            region=region,
            job_name=job_name,
            container_name=container_name,
            timeout_buffer_seconds=timeout_buffer,
        )


def build_run_job_request(
    task_id: UUID,
    solver_timeout_seconds: int,
    config: CloudRunJobConfig,
) -> tuple[str, dict[str, Any]]:
    """Build the Cloud Run Jobs v2 `:run` URL and JSON payload with overrides.

    The solver receives ``TASK_ID`` as an environment variable override, and the
    Cloud Run task timeout is set to ``solver_timeout_seconds + buffer`` (clamped
    to Cloud Run Jobs' 168-hour limit).
    """
    if solver_timeout_seconds <= 0:
        raise ValueError("solver_timeout_seconds must be positive")
    task_timeout = min(
        solver_timeout_seconds + config.timeout_buffer_seconds,
        MAX_CLOUD_RUN_TASK_TIMEOUT_SECONDS,
    )
    container_override: dict[str, Any] = {
        "env": [{"name": "TASK_ID", "value": str(task_id)}],
    }
    if config.container_name:
        container_override["name"] = config.container_name

    url = (
        f"{CLOUD_RUN_API_BASE}/projects/{config.project_id}"
        f"/locations/{config.region}/jobs/{config.job_name}:run"
    )
    payload: dict[str, Any] = {
        "overrides": {
            "taskCount": 1,
            "timeout": f"{task_timeout}s",
            "containerOverrides": [container_override],
        }
    }
    return url, payload


def fetch_metadata_access_token(
    metadata_url: str = METADATA_TOKEN_URL,
    timeout_seconds: float = 5.0,
) -> str:
    """Fetch an OAuth 2.0 access token from the Cloud Run metadata server."""
    req = urllib_request.Request(
        metadata_url,
        headers={"Metadata-Flavor": "Google"},
        method="GET",
    )
    with urllib_request.urlopen(req, timeout=timeout_seconds) as response:
        data = json.loads(response.read().decode("utf-8"))
    token = data.get("access_token")
    if not isinstance(token, str) or not token:
        raise RuntimeError("Metadata server response did not include an access_token")
    return token


def _default_http_post(
    url: str,
    headers: Mapping[str, str],
    payload: dict[str, Any],
    timeout_seconds: float = 15.0,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        url,
        data=body,
        headers=dict(headers),
        method="POST",
    )
    with urllib_request.urlopen(req, timeout=timeout_seconds) as response:
        raw = response.read().decode("utf-8")
    return json.loads(raw) if raw else {}


class CloudRunJobDispatcher:
    """Trigger one Cloud Run Job execution per optimization request."""

    def __init__(
        self,
        config: CloudRunJobConfig,
        token_provider: TokenProvider = fetch_metadata_access_token,
        http_post: HttpPost = _default_http_post,
    ) -> None:
        self._config = config
        self._token_provider = token_provider
        self._http_post = http_post

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        token_provider: TokenProvider = fetch_metadata_access_token,
        http_post: HttpPost = _default_http_post,
    ) -> CloudRunJobDispatcher:
        return cls(
            config=CloudRunJobConfig.from_env(environ),
            token_provider=token_provider,
            http_post=http_post,
        )

    def enqueue(self, task_id: UUID, solver_timeout_seconds: int) -> dict[str, Any]:
        """Start an asynchronous Cloud Run Job execution and return the operation."""
        url, payload = build_run_job_request(
            task_id=task_id,
            solver_timeout_seconds=solver_timeout_seconds,
            config=self._config,
        )
        token = self._token_provider()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        return self._http_post(url, headers, payload)
