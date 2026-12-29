"""
This file contains the configuration for the optimization API.
For this simple project, it only sets up the database connection and the task queue.
The other parts of the API should not be aware of the specific connection details.
"""

import os

import redis
from db import TspJobDbConnection
from rq import Queue


def get_redis_settings() -> dict[str, str | int | bool | None]:
    """Read Redis connection settings from environment variables with Docker defaults."""
    return {
        "host": os.getenv("REDIS_HOST", "optimization_api_redis"),
        "port": int(os.getenv("REDIS_PORT", "6379")),
        "password": os.getenv("REDIS_PASSWORD") or None,
        "ssl": os.getenv("REDIS_SSL", "").lower() in {"1", "true", "yes"},
    }


def get_db_connection() -> TspJobDbConnection:
    """Provides a TspJobDbConnection instance."""
    settings = get_redis_settings()
    password = settings["password"] if isinstance(settings["password"], str) else None
    redis_client = redis.Redis(
        host=str(settings["host"]),
        port=int(settings["port"] or 6379),
        password=password,
        ssl=bool(settings["ssl"]),
        decode_responses=True,
        db=int(os.getenv("REDIS_DB", "0")),
    )
    return TspJobDbConnection(redis_client=redis_client)


def get_task_queue() -> Queue:
    """Provides a Redis Queue instance."""
    settings = get_redis_settings()
    password = settings["password"] if isinstance(settings["password"], str) else None
    redis_client = redis.Redis(
        host=str(settings["host"]),
        port=int(settings["port"] or 6379),
        password=password,
        ssl=bool(settings["ssl"]),
        db=int(os.getenv("REDIS_QUEUE_DB", "1")),
    )
    return Queue(connection=redis_client)
