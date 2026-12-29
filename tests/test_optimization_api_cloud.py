"""Tests for the cloud deployment helpers of `examples/optimization_api`."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import types
from typing import Any
from uuid import UUID, uuid4

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
OPT_API_ROOT = REPO_ROOT / "examples" / "optimization_api"


def _load_module(name: str, path: Path) -> Any:
    spec = spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


dispatcher_mod = _load_module(
    "optimization_api_cloud_dispatcher",
    OPT_API_ROOT / "cloud_run" / "dispatcher.py",
)
storage_mod = _load_module(
    "optimization_api_cloud_storage",
    OPT_API_ROOT / "cloud_run" / "storage.py",
)


def _load_api_models_and_solver() -> tuple[Any, Any]:
    app_dir = str(OPT_API_ROOT / "app")
    added = app_dir not in sys.path
    saved = {name: sys.modules.get(name) for name in ("solver", "models")}
    if added:
        sys.path.insert(0, app_dir)
    try:
        solver_mod = _load_module("solver", OPT_API_ROOT / "app" / "solver.py")
        models_mod = _load_module("models", OPT_API_ROOT / "app" / "models.py")
        return solver_mod, models_mod
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
        if added and app_dir in sys.path:
            sys.path.remove(app_dir)


# ---------------------------------------------------------------------------
# In-memory test doubles for Firestore and Cloud Storage
# ---------------------------------------------------------------------------


@dataclass
class _FakeSnapshot:
    _data: dict[str, Any] | None

    @property
    def exists(self) -> bool:
        return self._data is not None

    def to_dict(self) -> dict[str, Any] | None:
        return None if self._data is None else dict(self._data)


class _FakeDocumentRef:
    def __init__(self, store: dict[str, dict[str, Any]], doc_id: str) -> None:
        self._store = store
        self._doc_id = doc_id

    def get(self) -> _FakeSnapshot:
        return _FakeSnapshot(self._store.get(self._doc_id))

    def set(self, data: dict[str, Any]) -> None:
        self._store[self._doc_id] = dict(data)

    def delete(self) -> None:
        self._store.pop(self._doc_id, None)


class _FakeCollectionRef:
    def __init__(self, store: dict[str, dict[str, Any]]) -> None:
        self._store = store

    def document(self, document_id: str) -> _FakeDocumentRef:
        return _FakeDocumentRef(self._store, document_id)

    def stream(self) -> list[_FakeSnapshot]:
        return [_FakeSnapshot(v) for v in self._store.values()]


class _FakeFirestoreClient:
    def __init__(self) -> None:
        self.collections: dict[str, dict[str, dict[str, Any]]] = {}

    def collection(self, collection_name: str) -> _FakeCollectionRef:
        return _FakeCollectionRef(self.collections.setdefault(collection_name, {}))


class _FakeBlobStore:
    def __init__(self) -> None:
        self.objects: dict[str, str] = {}

    def put_text(self, key: str, content: str) -> None:
        self.objects[key] = content

    def get_text(self, key: str) -> str | None:
        return self.objects.get(key)

    def delete(self, key: str) -> None:
        self.objects.pop(key, None)


# ---------------------------------------------------------------------------
# Cloud Run Jobs dispatcher tests
# ---------------------------------------------------------------------------


def test_cloud_run_config_from_env_and_validation() -> None:
    cfg = dispatcher_mod.CloudRunJobConfig.from_env(
        {
            "CLOUD_RUN_PROJECT": "my-gcp-proj",
            "CLOUD_RUN_REGION": "europe-west1",
            "CLOUD_RUN_JOB": "tsp-solver-worker",
            "CLOUD_RUN_CONTAINER_NAME": "worker",
            "CLOUD_RUN_TIMEOUT_BUFFER": "90",
        }
    )
    assert cfg.project_id == "my-gcp-proj"
    assert cfg.region == "europe-west1"
    assert cfg.job_name == "tsp-solver-worker"
    assert cfg.container_name == "worker"
    assert cfg.timeout_buffer_seconds == 90

    with pytest.raises(ValueError, match="CLOUD_RUN_JOB"):
        dispatcher_mod.CloudRunJobConfig.from_env(
            {"CLOUD_RUN_PROJECT": "proj", "CLOUD_RUN_REGION": "us-central1"}
        )


def test_build_run_job_request_payload_and_timeout_clamping() -> None:
    cfg = dispatcher_mod.CloudRunJobConfig(
        project_id="demo-project",
        region="us-central1",
        job_name="tsp-worker",
        timeout_buffer_seconds=60,
    )
    task_id = uuid4()
    url, payload = dispatcher_mod.build_run_job_request(task_id, 300, cfg)
    assert (
        url
        == "https://run.googleapis.com/v2/projects/demo-project/locations/us-central1/jobs/tsp-worker:run"
    )
    assert payload == {
        "overrides": {
            "taskCount": 1,
            "timeout": "360s",
            "containerOverrides": [
                {"env": [{"name": "TASK_ID", "value": str(task_id)}]}
            ],
        }
    }

    # Requests exceeding Cloud Run Jobs' 168-hour cap are clamped cleanly.
    _, clamped = dispatcher_mod.build_run_job_request(task_id, 10**7, cfg)
    assert (
        clamped["overrides"]["timeout"]
        == f"{dispatcher_mod.MAX_CLOUD_RUN_TASK_TIMEOUT_SECONDS}s"
    )

    with pytest.raises(ValueError, match="positive"):
        dispatcher_mod.build_run_job_request(task_id, 0, cfg)


def test_cloud_run_dispatcher_enqueue_sends_bearer_token_and_overrides() -> None:
    captured: dict[str, Any] = {}

    def fake_post(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        captured["url"] = url
        captured["headers"] = dict(headers)
        captured["payload"] = payload
        return {"name": "projects/demo/locations/europe-west1/operations/op-123"}

    dispatcher = dispatcher_mod.CloudRunJobDispatcher(
        config=dispatcher_mod.CloudRunJobConfig(
            project_id="demo",
            region="europe-west1",
            job_name="tsp-solver-worker",
            container_name="solver",
        ),
        token_provider=lambda: "ya29.test-token",
        http_post=fake_post,
    )
    task_id = uuid4()
    op = dispatcher.enqueue(task_id, solver_timeout_seconds=120)
    assert op["name"].endswith("/operations/op-123")
    assert captured["headers"]["Authorization"] == "Bearer ya29.test-token"
    assert captured["headers"]["Content-Type"] == "application/json"
    container_override = captured["payload"]["overrides"]["containerOverrides"][0]
    assert container_override["name"] == "solver"
    assert container_override["env"] == [{"name": "TASK_ID", "value": str(task_id)}]
    assert captured["payload"]["overrides"]["timeout"] == "180s"


# ---------------------------------------------------------------------------
# FirestoreJobStore lifecycle, TTL expiration, and large-payload offload tests
# ---------------------------------------------------------------------------


def _sample_request(solver_mod: Any, models_mod: Any) -> Any:
    edges = [
        solver_mod.DirectedEdge(source=0, target=1, cost=2),
        solver_mod.DirectedEdge(source=1, target=2, cost=3),
        solver_mod.DirectedEdge(source=2, target=0, cost=4),
        solver_mod.DirectedEdge(source=0, target=2, cost=9),
        solver_mod.DirectedEdge(source=2, target=1, cost=9),
        solver_mod.DirectedEdge(source=1, target=0, cost=9),
    ]
    return models_mod.TspJobRequest(
        tsp_instance=solver_mod.TspInstance(num_nodes=3, edges=edges),
        optimization_parameters=solver_mod.OptimizationParameters(timeout=5),
    )


def test_firestore_job_store_crud_and_ttl_filtering() -> None:
    solver_mod, models_mod = _load_api_models_and_solver()
    clock = [datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)]
    client = _FakeFirestoreClient()
    store = storage_mod.FirestoreJobStore(
        client,
        request_model=models_mod.TspJobRequest,
        status_model=models_mod.TspJobStatus,
        solution_model=solver_mod.TspSolution,
        expire_time=3600,
        now_fn=lambda: clock[0],
    )

    request = _sample_request(solver_mod, models_mod)
    status = store.register_job(request)
    assert status.status == "Submitted"
    assert store.get_status(status.task_id) is not None
    assert store.get_request(status.task_id) == request
    assert len(store.list_jobs()) == 1

    solution = solver_mod.TspSolver(
        request.tsp_instance, request.optimization_parameters
    ).solve()
    store.set_solution(status.task_id, solution)
    loaded = store.get_solution(status.task_id)
    assert loaded is not None
    assert loaded.cost == pytest.approx(9)

    # Advance past expire_time: reads hide expired docs even before async TTL deletion.
    clock[0] = clock[0] + timedelta(seconds=3601)
    assert store.get_status(status.task_id) is None
    assert store.get_request(status.task_id) is None
    assert store.get_solution(status.task_id) is None
    assert store.list_jobs() == []


def test_firestore_job_store_offloads_large_payloads_to_blob_store() -> None:
    solver_mod, models_mod = _load_api_models_and_solver()
    client = _FakeFirestoreClient()
    blobs = _FakeBlobStore()
    store = storage_mod.FirestoreJobStore(
        client,
        request_model=models_mod.TspJobRequest,
        status_model=models_mod.TspJobStatus,
        solution_model=solver_mod.TspSolution,
        blob_store=blobs,
        inline_byte_limit=120,  # force request payload to offload to object storage
    )

    request = _sample_request(solver_mod, models_mod)
    status = store.register_job(request)
    request_key = f"request/{status.task_id}.json"
    status_key = f"status/{status.task_id}.json"
    assert request_key in blobs.objects
    assert status_key in blobs.objects
    assert store.get_request(status.task_id) == request
    listed = store.list_jobs()
    assert len(listed) == 1
    assert listed[0].task_id == status.task_id

    # Overwriting an offloaded document with a payload that fits inline cleans up
    # the stale blob object instead of leaving it orphaned in object storage.
    larger_inline_store = storage_mod.FirestoreJobStore(
        client,
        request_model=models_mod.TspJobRequest,
        status_model=models_mod.TspJobStatus,
        solution_model=solver_mod.TspSolution,
        blob_store=blobs,
        inline_byte_limit=10_000,
    )
    status.status = "Running"
    larger_inline_store.update_job_status(status)
    assert status_key not in blobs.objects
    reloaded = larger_inline_store.get_status(status.task_id)
    assert reloaded is not None
    assert reloaded.status == "Running"

    store.delete_job(status.task_id)
    assert request_key not in blobs.objects
    assert store.get_status(status.task_id) is None


def test_firestore_job_store_handles_mixed_naive_and_aware_timestamps() -> None:
    solver_mod, models_mod = _load_api_models_and_solver()
    assert "solver" not in sys.modules
    assert "models" not in sys.modules

    # Case 1: Firestore returns UTC-aware expire_at while now_fn returns naive UTC.
    naive_clock = [datetime(2026, 6, 1, 12, 0, 0)]
    client_aware_doc = _FakeFirestoreClient()
    store_naive_now = storage_mod.FirestoreJobStore(
        client_aware_doc,
        request_model=models_mod.TspJobRequest,
        status_model=models_mod.TspJobStatus,
        solution_model=solver_mod.TspSolution,
        expire_time=3600,
        now_fn=lambda: naive_clock[0],
    )
    status1 = store_naive_now.register_job(_sample_request(solver_mod, models_mod))
    doc1 = client_aware_doc.collections["tsp_jobs"][f"status:{status1.task_id}"]
    doc1["expire_at"] = datetime(2026, 6, 1, 13, 0, 0, tzinfo=timezone.utc)
    assert store_naive_now.get_status(status1.task_id) is not None
    naive_clock[0] = datetime(2026, 6, 1, 13, 0, 1)
    assert store_naive_now.get_status(status1.task_id) is None

    # Case 2: Stored expire_at is naive UTC while now_fn returns UTC-aware.
    aware_clock = [datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)]
    client_naive_doc = _FakeFirestoreClient()
    store_aware_now = storage_mod.FirestoreJobStore(
        client_naive_doc,
        request_model=models_mod.TspJobRequest,
        status_model=models_mod.TspJobStatus,
        solution_model=solver_mod.TspSolution,
        expire_time=3600,
        now_fn=lambda: aware_clock[0],
    )
    status2 = store_aware_now.register_job(_sample_request(solver_mod, models_mod))
    doc2 = client_naive_doc.collections["tsp_jobs"][f"status:{status2.task_id}"]
    doc2["expire_at"] = datetime(2026, 6, 1, 13, 0, 0)
    assert store_aware_now.get_status(status2.task_id) is not None
    aware_clock[0] = datetime(2026, 6, 1, 13, 0, 1, tzinfo=timezone.utc)
    assert store_aware_now.get_status(status2.task_id) is None


def test_firestore_job_store_rejects_oversized_payload_without_blob_store() -> None:
    solver_mod, models_mod = _load_api_models_and_solver()
    client = _FakeFirestoreClient()
    store = storage_mod.FirestoreJobStore(
        client,
        request_model=models_mod.TspJobRequest,
        status_model=models_mod.TspJobStatus,
        solution_model=solver_mod.TspSolution,
        inline_byte_limit=50,
    )
    with pytest.raises(ValueError, match="no blob_store configured"):
        store.register_job(_sample_request(solver_mod, models_mod))


# ---------------------------------------------------------------------------
# Worker entrypoint (`tasks.py`) and env-driven config (`config.py`) tests
# ---------------------------------------------------------------------------


def test_tasks_resolve_task_id_and_run_optimization_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solver_mod, models_mod = _load_api_models_and_solver()

    # Load app/tasks.py without requiring redis/rq/httpx in CI's dev environment.
    fake_db = types.ModuleType("db")
    setattr(fake_db, "TspJobDbConnection", object)
    fake_config = types.ModuleType("config")
    setattr(fake_config, "get_db_connection", lambda: None)
    fake_httpx = types.ModuleType("httpx")
    setattr(fake_httpx, "HTTPStatusError", RuntimeError)
    setattr(fake_httpx, "post", lambda *args, **kwargs: None)

    monkeypatch.setitem(sys.modules, "db", fake_db)
    monkeypatch.setitem(sys.modules, "config", fake_config)
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)
    monkeypatch.setitem(sys.modules, "solver", solver_mod)
    monkeypatch.setitem(sys.modules, "models", models_mod)

    tasks_mod = _load_module(
        "optimization_api_tasks_test", OPT_API_ROOT / "app" / "tasks.py"
    )

    tid = uuid4()
    assert tasks_mod.resolve_task_id(["tasks.py", str(tid)], {}) == tid
    assert tasks_mod.resolve_task_id(["tasks.py"], {"TASK_ID": str(tid)}) == tid
    with pytest.raises(ValueError, match="No task ID provided"):
        tasks_mod.resolve_task_id(["tasks.py"], {})

    # End-to-end solve using the FirestoreJobStore test double.
    client = _FakeFirestoreClient()
    store = storage_mod.FirestoreJobStore(
        client,
        request_model=models_mod.TspJobRequest,
        status_model=models_mod.TspJobStatus,
        solution_model=solver_mod.TspSolution,
    )
    req = _sample_request(solver_mod, models_mod)
    status = store.register_job(req)
    tasks_mod.run_optimization_job(status.task_id, db_connection=store)

    done = store.get_status(status.task_id)
    assert done is not None
    assert done.status == "Completed"
    assert done.completed_at is not None
    sol = store.get_solution(status.task_id)
    assert sol is not None
    assert sol.cost == pytest.approx(9)

    # Failure path persists Failed status and error message before re-raising.
    class _BrokenSolver:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("boom")

    monkeypatch.setattr(tasks_mod, "TspSolver", _BrokenSolver)
    failing = store.register_job(req)
    with pytest.raises(RuntimeError, match="boom"):
        tasks_mod.run_optimization_job(failing.task_id, db_connection=store)
    failed = store.get_status(failing.task_id)
    assert failed is not None
    assert failed.status == "Failed"
    assert failed.error == "boom"
    assert failed.completed_at is not None


def test_config_redis_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_db = types.ModuleType("db")
    setattr(fake_db, "TspJobDbConnection", object)
    fake_redis = types.ModuleType("redis")
    setattr(fake_redis, "Redis", object)
    fake_rq = types.ModuleType("rq")
    setattr(fake_rq, "Queue", object)
    monkeypatch.setitem(sys.modules, "db", fake_db)
    monkeypatch.setitem(sys.modules, "redis", fake_redis)
    monkeypatch.setitem(sys.modules, "rq", fake_rq)

    config_mod = _load_module(
        "optimization_api_config_test", OPT_API_ROOT / "app" / "config.py"
    )
    monkeypatch.delenv("REDIS_HOST", raising=False)
    monkeypatch.delenv("REDIS_PORT", raising=False)
    monkeypatch.delenv("REDIS_PASSWORD", raising=False)
    monkeypatch.delenv("REDIS_SSL", raising=False)
    assert config_mod.get_redis_settings() == {
        "host": "optimization_api_redis",
        "port": 6379,
        "password": None,
        "ssl": False,
    }

    monkeypatch.setenv("REDIS_HOST", "10.0.0.5")
    monkeypatch.setenv("REDIS_PORT", "6380")
    monkeypatch.setenv("REDIS_PASSWORD", "secret")
    monkeypatch.setenv("REDIS_SSL", "true")
    assert config_mod.get_redis_settings() == {
        "host": "10.0.0.5",
        "port": 6380,
        "password": "secret",
        "ssl": True,
    }


def test_resolve_task_id_rejects_invalid_uuid(monkeypatch: pytest.MonkeyPatch) -> None:
    solver_mod, models_mod = _load_api_models_and_solver()
    fake_db = types.ModuleType("db")
    setattr(fake_db, "TspJobDbConnection", object)
    fake_config = types.ModuleType("config")
    setattr(fake_config, "get_db_connection", lambda: None)
    fake_httpx = types.ModuleType("httpx")
    setattr(fake_httpx, "HTTPStatusError", RuntimeError)
    monkeypatch.setitem(sys.modules, "db", fake_db)
    monkeypatch.setitem(sys.modules, "config", fake_config)
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)
    monkeypatch.setitem(sys.modules, "solver", solver_mod)
    monkeypatch.setitem(sys.modules, "models", models_mod)
    tasks_mod = _load_module(
        "optimization_api_tasks_invalid_uuid", OPT_API_ROOT / "app" / "tasks.py"
    )
    with pytest.raises(ValueError):
        tasks_mod.resolve_task_id(["tasks.py", "not-a-uuid"], {})
    assert isinstance(
        tasks_mod.resolve_task_id(["tasks.py"], {"TASK_ID": str(uuid4())}), UUID
    )
