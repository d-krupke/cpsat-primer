#!/usr/bin/env bash
# Deploy the optimization API (FastAPI) as a scale-to-zero Cloud Run Service
# and the CP-SAT worker (`tasks.py`) as an on-demand Cloud Run Job.
#
# Before running this script for the fully serverless Firestore + Cloud Run
# Jobs backend, copy `cloud_run/` into the Docker image, add
# `google-cloud-firestore` (and optionally `google-cloud-storage`) to
# `requirements.txt`, and wire `FirestoreJobStore` and `CloudRunJobDispatcher`
# in `app/config.py` / `app/main.py` as shown in the chapter.
#
# Required environment variables:
#   PROJECT_ID   Google Cloud project ID
#   REGION       Google Cloud region (e.g. europe-west1 or us-central1)
#
# Optional environment variables:
#   REPO_NAME    Artifact Registry repository name (default: optimization-api)
#   IMAGE_TAG    Container image tag (default: latest)

set -euo pipefail

: "${PROJECT_ID:?Set PROJECT_ID to your Google Cloud project ID}"
: "${REGION:?Set REGION to a Google Cloud region (e.g. europe-west1)}"
REPO_NAME="${REPO_NAME:-optimization-api}"
IMAGE_TAG="${IMAGE_TAG:-latest}"

IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/tsp-api:${IMAGE_TAG}"
API_SA="tsp-api-sa@${PROJECT_ID}.iam.gserviceaccount.com"
WORKER_SA="tsp-worker-sa@${PROJECT_ID}.iam.gserviceaccount.com"

# 1. Enable required Google Cloud APIs.
gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  firestore.googleapis.com \
  --project="${PROJECT_ID}"

# 2. Create least-privilege service accounts (idempotent).
gcloud iam service-accounts describe "${API_SA}" --project="${PROJECT_ID}" >/dev/null 2>&1 || \
  gcloud iam service-accounts create tsp-api-sa \
    --display-name="Optimization API Service Account" \
    --project="${PROJECT_ID}"

gcloud iam service-accounts describe "${WORKER_SA}" --project="${PROJECT_ID}" >/dev/null 2>&1 || \
  gcloud iam service-accounts create tsp-worker-sa \
    --display-name="Optimization Worker Service Account" \
    --project="${PROJECT_ID}"

# Both API and worker read/write job records in Firestore.
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${API_SA}" \
  --role="roles/datastore.user" >/dev/null
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member="serviceAccount:${WORKER_SA}" \
  --role="roles/datastore.user" >/dev/null

# 3. Ensure Artifact Registry repository exists and build the shared image.
gcloud artifacts repositories describe "${REPO_NAME}" \
  --location="${REGION}" \
  --project="${PROJECT_ID}" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "${REPO_NAME}" \
    --repository-format=docker \
    --location="${REGION}" \
    --project="${PROJECT_ID}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
gcloud builds submit "${SCRIPT_DIR}/.." \
  --tag="${IMAGE_URI}" \
  --project="${PROJECT_ID}"

# 4. Create or update the on-demand CP-SAT worker as a Cloud Run Job.
#    - 8 vCPUs / 16 GiB RAM (billed per second only while a solve runs)
#    - --max-retries=0 prevents silently re-running expensive failed solves
gcloud run jobs deploy tsp-solver-worker \
  --image="${IMAGE_URI}" \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --service-account="${WORKER_SA}" \
  --command="python3" \
  --args="tasks.py" \
  --cpu=8 \
  --memory=16Gi \
  --task-timeout=1h \
  --max-retries=0

# Grant the API service account permission to trigger the worker job with
# per-request overrides (run.jobs.runWithOverrides via roles/run.developer on
# this job resource only).
gcloud run jobs add-iam-policy-binding tsp-solver-worker \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --member="serviceAccount:${API_SA}" \
  --role="roles/run.developer" >/dev/null

# 5. Deploy the lightweight FastAPI service (scales to zero when idle).
gcloud run deploy tsp-solver-api \
  --image="${IMAGE_URI}" \
  --region="${REGION}" \
  --project="${PROJECT_ID}" \
  --service-account="${API_SA}" \
  --command="python3" \
  --args="-m,uvicorn,main:app,--host,0.0.0.0,--port,8080" \
  --port=8080 \
  --cpu=1 \
  --memory=512Mi \
  --min-instances=0 \
  --max-instances=5 \
  --set-env-vars="CLOUD_RUN_PROJECT=${PROJECT_ID},CLOUD_RUN_REGION=${REGION},CLOUD_RUN_JOB=tsp-solver-worker" \
  --no-allow-unauthenticated
