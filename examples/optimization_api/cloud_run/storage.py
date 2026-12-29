"""Scale-to-zero job storage backed by Cloud Firestore and optional object storage.

This drop-in replacement for `TspJobDbConnection` avoids running an always-on
Memorystore for Redis instance for low-to-medium frequency optimization APIs.
Small documents are stored inline in Firestore with an `expire_at` timestamp
compatible with Firestore TTL policies; payloads exceeding `inline_byte_limit`
(keeping safely below Firestore's 1 MiB document ceiling) are offloaded to an
object store such as Google Cloud Storage.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime, timedelta, timezone
import json
from typing import Any, Protocol
from uuid import UUID

# Keep well below Firestore's 1 MiB (1,048,576 byte) per-document hard limit
# to leave headroom for metadata fields and internal indexing overhead.
DEFAULT_INLINE_BYTE_LIMIT = 750_000


class DocumentSnapshot(Protocol):
    @property
    def exists(self) -> bool: ...

    def to_dict(self) -> dict[str, Any] | None: ...


class DocumentReference(Protocol):
    def get(self) -> DocumentSnapshot: ...

    def set(self, data: dict[str, Any]) -> Any: ...

    def delete(self) -> Any: ...


class CollectionReference(Protocol):
    def document(self, document_id: str) -> DocumentReference: ...

    def stream(self) -> Iterable[DocumentSnapshot]: ...


class FirestoreClient(Protocol):
    def collection(self, collection_name: str) -> CollectionReference: ...


class BlobStore(Protocol):
    """Minimal object-store interface (e.g. a thin wrapper over Cloud Storage)."""

    def put_text(self, key: str, content: str) -> None: ...

    def get_text(self, key: str) -> str | None: ...

    def delete(self, key: str) -> None: ...


class FirestoreJobStore:
    """Drop-in replacement for `TspJobDbConnection` backed by Cloud Firestore.

    Pass the API's Pydantic model classes (`request_model`, `status_model`,
    `solution_model`) so this module stays decoupled from the container layout
    and remains testable without installing `google-cloud-firestore`.
    """

    def __init__(
        self,
        client: FirestoreClient,
        *,
        request_model: type[Any],
        status_model: type[Any],
        solution_model: type[Any],
        collection_name: str = "tsp_jobs",
        expire_time: int = 24 * 60 * 60,
        blob_store: BlobStore | None = None,
        inline_byte_limit: int = DEFAULT_INLINE_BYTE_LIMIT,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        if expire_time <= 0:
            raise ValueError("expire_time must be positive")
        if inline_byte_limit <= 0:
            raise ValueError("inline_byte_limit must be positive")
        self._collection = client.collection(collection_name)
        self._request_model = request_model
        self._status_model = status_model
        self._solution_model = solution_model
        self._expire_time = expire_time
        self._blob_store = blob_store
        self._inline_byte_limit = inline_byte_limit
        self._now = now_fn or (lambda: datetime.now(timezone.utc))

    def _doc(self, kind: str, task_id: UUID) -> DocumentReference:
        return self._collection.document(f"{kind}:{task_id}")

    def _expire_at(self) -> datetime:
        return self._now() + timedelta(seconds=self._expire_time)

    def _is_expired(self, data: dict[str, Any]) -> bool:
        # Firestore TTL policies delete expired documents asynchronously (often
        # within 24 hours), so reads also filter expired documents directly.
        expire_at = data.get("expire_at")
        if isinstance(expire_at, datetime):
            now = self._now()
            if expire_at.tzinfo is None and now.tzinfo is not None:
                expire_at = expire_at.replace(tzinfo=timezone.utc)
            elif expire_at.tzinfo is not None and now.tzinfo is None:
                now = now.replace(tzinfo=timezone.utc)
            return expire_at <= now
        return False

    def _decode_payload(self, data: dict[str, Any]) -> dict[str, Any] | None:
        payload_json = data.get("payload_json")
        if isinstance(payload_json, str):
            return json.loads(payload_json)
        blob_key = data.get("blob_key")
        if isinstance(blob_key, str) and self._blob_store is not None:
            raw = self._blob_store.get_text(blob_key)
            return json.loads(raw) if raw is not None else None
        return None

    def _write_payload(self, kind: str, task_id: UUID, payload_json: str) -> None:
        doc_ref = self._doc(kind, task_id)
        encoded_size = len(payload_json.encode("utf-8"))
        record: dict[str, Any] = {
            "kind": kind,
            "task_id": str(task_id),
            "expire_at": self._expire_at(),
        }
        stale_blob_key: str | None = None
        if encoded_size <= self._inline_byte_limit:
            record["payload_json"] = payload_json
            if self._blob_store is not None:
                existing = doc_ref.get()
                if existing.exists:
                    existing_data = existing.to_dict() or {}
                    prev_key = existing_data.get("blob_key")
                    if isinstance(prev_key, str):
                        stale_blob_key = prev_key
        elif self._blob_store is not None:
            blob_key = f"{kind}/{task_id}.json"
            self._blob_store.put_text(blob_key, payload_json)
            record["blob_key"] = blob_key
        else:
            raise ValueError(
                f"Payload for {kind}:{task_id} is {encoded_size} bytes, exceeding "
                f"inline_byte_limit={self._inline_byte_limit} with no blob_store configured."
            )
        doc_ref.set(record)
        if stale_blob_key is not None and self._blob_store is not None:
            self._blob_store.delete(stale_blob_key)

    def _read_payload(self, kind: str, task_id: UUID) -> dict[str, Any] | None:
        snapshot = self._doc(kind, task_id).get()
        if not snapshot.exists:
            return None
        data = snapshot.to_dict()
        if not data or self._is_expired(data):
            return None
        return self._decode_payload(data)

    def register_job(self, request: Any) -> Any:
        """Register a new TSP job status and request."""
        job_status = self._status_model()
        self._write_payload("status", job_status.task_id, job_status.model_dump_json())
        self._write_payload("request", job_status.task_id, request.model_dump_json())
        return job_status

    def get_request(self, task_id: UUID) -> Any | None:
        data = self._read_payload("request", task_id)
        return self._request_model(**data) if data else None

    def get_status(self, task_id: UUID) -> Any | None:
        data = self._read_payload("status", task_id)
        return self._status_model(**data) if data else None

    def get_solution(self, task_id: UUID) -> Any | None:
        data = self._read_payload("solution", task_id)
        return self._solution_model(**data) if data else None

    def set_solution(self, task_id: UUID, solution: Any) -> None:
        self._write_payload("solution", task_id, solution.model_dump_json())

    def update_job_status(self, job_status: Any) -> None:
        self._write_payload("status", job_status.task_id, job_status.model_dump_json())

    def list_jobs(self) -> list[Any]:
        jobs: list[Any] = []
        for snapshot in self._collection.stream():
            if not snapshot.exists:
                continue
            data = snapshot.to_dict()
            if not data or data.get("kind") != "status" or self._is_expired(data):
                continue
            payload = self._decode_payload(data)
            if payload is not None:
                jobs.append(self._status_model(**payload))
        return jobs

    def delete_job(self, task_id: UUID) -> None:
        for kind in ("status", "request", "solution"):
            doc_ref = self._doc(kind, task_id)
            snapshot = doc_ref.get()
            if snapshot.exists:
                data = snapshot.to_dict() or {}
                blob_key = data.get("blob_key")
                if isinstance(blob_key, str) and self._blob_store is not None:
                    self._blob_store.delete(blob_key)
            doc_ref.delete()
