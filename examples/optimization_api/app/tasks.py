"""
This file is responsible for running the optimization job in a separate worker.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime
import logging
import os
import sys
from uuid import UUID

import httpx
from config import get_db_connection
from db import TspJobDbConnection
from models import TspJobRequest, TspJobStatus
from solver import TspSolver


def send_webhook(job_request: TspJobRequest, job_status: TspJobStatus) -> None:
    if job_request.webhook_url:
        try:
            # Send a POST request to the webhook URL
            response = httpx.post(
                url=f"{job_request.webhook_url}",
                json=job_status.model_dump(mode="json"),
            )
            response.raise_for_status()  # Raise an error for bad responses
        except httpx.HTTPStatusError as e:
            logging.error(
                f"HTTP error occurred: {e.response.status_code} - {e.response.text}"
            )
        except Exception as e:
            logging.error(f"An error occurred: {e}")


def run_optimization_job(
    job_id: UUID, db_connection: TspJobDbConnection | None = None
) -> None:
    """
    Will fetch the job request from the database, run the optimization algorithm,
    and store the solution back in the database. Finally, it will send a webhook
    to the URL specified in the job. This function may be run on a separate worker,
    which is why we do not pass or return data directly, but rather use the database.
    """
    if db_connection is None:
        db_connection = get_db_connection()
    job_status = db_connection.get_status(job_id)
    job_request = db_connection.get_request(job_id)
    if job_status is None or job_request is None:
        return  # job got deleted
    job_status.status = "Running"
    job_status.started_at = datetime.now()
    db_connection.update_job_status(job_status)
    try:
        solver = TspSolver(
            job_request.tsp_instance, job_request.optimization_parameters
        )
        solution = solver.solve(log_callback=print)
        db_connection.set_solution(job_id, solution)
        job_status.status = "Completed"
        job_status.completed_at = datetime.now()
        db_connection.update_job_status(job_status)
    except Exception as exc:
        job_status.status = "Failed"
        job_status.error = str(exc)
        job_status.completed_at = datetime.now()
        db_connection.update_job_status(job_status)
        send_webhook(job_request, job_status)
        raise
    send_webhook(job_request, job_status)


def resolve_task_id(
    argv: Sequence[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> UUID:
    """Resolve the job UUID from CLI arguments or the TASK_ID environment variable."""
    args = sys.argv if argv is None else argv
    env = os.environ if environ is None else environ
    if len(args) > 1:
        return UUID(args[-1])
    raw_task_id = env.get("TASK_ID")
    if raw_task_id:
        return UUID(raw_task_id)
    raise ValueError(
        "No task ID provided. Pass a UUID as the last CLI argument or set TASK_ID."
    )


if __name__ == "__main__":
    # Allow calling the worker via command line or environment variable so it can
    # be run by an external scheduler such as Google Cloud Run Jobs, e.g.:
    #   python3 tasks.py <task_id>
    # or with container environment override:
    #   TASK_ID=<task_id> python3 tasks.py
    task_id = resolve_task_id()
    run_optimization_job(task_id)
