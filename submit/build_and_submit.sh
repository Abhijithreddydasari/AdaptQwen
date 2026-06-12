#!/usr/bin/env bash
#
# build_and_submit.sh - build the submission image, save it as image.tar.gz, and run the
# full AdaptFM submission flow (register -> upload-url -> single|multipart upload -> submit).
#
# Run this on a Linux / WSL / macOS box with: docker, bash, curl, python3.
# The build context is the repo root and MUST contain the quantized model at ./model/.
#
#   TEAM_ID=AFM-xxxxxxxx ./submit/build_and_submit.sh
#
# Reminders from the competition page:
#   * Max 1 submission per team per DAY.            * Tarball MUST be named image.tar.gz.
#   * Image must be < 20 GB.                        * Eval takes ~90-100 minutes.
#   * Validate gates + endpoints on A10G BEFORE submitting (see modal_app.py runbook).
set -euo pipefail

# ---- config (override via env) ------------------------------------------------------
API_BASE="${API_BASE:-https://79x0as8g44.execute-api.us-east-1.amazonaws.com/prod}"
API_KEY="${API_KEY:-qoXdZQNYbX1s4wnhmcBJG2APABlqjNVSao8CdM3j}"   # public competition key
TEAM_ID="${TEAM_ID:?Set TEAM_ID=AFM-xxxxxxxx (the id you got at registration)}"
IMAGE="${IMAGE:-adaptfm-qwen:latest}"
DOCKERFILE="${DOCKERFILE:-serve/Dockerfile}"
CONTEXT="${CONTEXT:-.}"
TARBALL="image.tar.gz"   # do NOT rename
SKIP_BUILD="${SKIP_BUILD:-0}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

hdr=(-H "Content-Type: application/json" -H "x-api-key: ${API_KEY}")
filesize() { stat -c%s "$1" 2>/dev/null || stat -f%z "$1"; }

# ---- 0. sanity --------------------------------------------------------------------
if [ ! -d "model" ]; then
  echo "ERROR: ./model not found. Place the quantized checkpoint at ./model first" >&2
  echo "       (e.g. copy /models/qwen-awq from the Modal volume to ./model)." >&2
  exit 1
fi

# ---- 1. build -------------------------------------------------------------------
if [ "$SKIP_BUILD" != "1" ]; then
  echo "==> docker build -f ${DOCKERFILE} -t ${IMAGE} ${CONTEXT}"
  docker build -f "$DOCKERFILE" -t "$IMAGE" "$CONTEXT"
fi

# ---- 2. register team (idempotent) ----------------------------------------------
echo "==> register team ${TEAM_ID}"
curl -s -X POST "${API_BASE}/register" "${hdr[@]}" \
  -d "{\"team_id\": \"${TEAM_ID}\"}" | python3 -m json.tool || true

# ---- 3. save + gzip -------------------------------------------------------------
echo "==> docker save | gzip > ${TARBALL}"
docker save "$IMAGE" | gzip > "$TARBALL"
SIZE=$(filesize "$TARBALL")
echo "    ${TARBALL} = $((SIZE / 1024 / 1024)) MB"
if [ "$SIZE" -gt $((20 * 1024 * 1024 * 1024)) ]; then
  echo "ERROR: image exceeds the 20 GB limit." >&2
  exit 1
fi

# ---- 4. request upload URL ------------------------------------------------------
echo "==> request upload URL"
curl -s -X POST "${API_BASE}/upload-url" "${hdr[@]}" \
  -d "{\"team_id\": \"${TEAM_ID}\", \"file_size_bytes\": ${SIZE}}" \
  | tee /tmp/upload_resp.json | python3 -m json.tool

UPLOAD_TYPE=$(python3 -c "import json;print(json.load(open('/tmp/upload_resp.json'))['upload_type'])")

# ---- 5. upload (single <=5GB | multipart >5GB) ----------------------------------
if [ "$UPLOAD_TYPE" = "single" ]; then
  echo "==> single upload"
  UPLOAD_URL=$(python3 -c "import json;print(json.load(open('/tmp/upload_resp.json'))['upload_url'])")
  curl -X PUT "$UPLOAD_URL" --upload-file "$TARBALL" --progress-bar \
       -w "\nHTTP Status: %{http_code}\n"
else
  echo "==> multipart upload (resumable)"
  python3 submit/upload_multipart.py \
    --resp /tmp/upload_resp.json --image "$TARBALL" --etags /tmp/upload_etags.json \
    --api-base "$API_BASE" --api-key "$API_KEY"
fi

# ---- 6. submit ------------------------------------------------------------------
S3_KEY=$(python3 -c "import json;print(json.load(open('/tmp/upload_resp.json'))['s3_key'])")
echo "==> submit for evaluation (s3_key=${S3_KEY})"
curl -s -X POST "${API_BASE}/submit" "${hdr[@]}" \
  -d "{\"team_id\": \"${TEAM_ID}\", \"s3_key\": \"${S3_KEY}\"}" | python3 -m json.tool

echo ""
echo "Submitted. Save the submission_id above. Eval takes ~90-100 min; results land on"
echo "the leaderboard: https://d1krc5fcnf73gi.cloudfront.net"
