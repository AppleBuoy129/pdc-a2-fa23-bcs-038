#!/usr/bin/env bash
# Deploy the FIRST model (trained_on_batch = "none") on the VM, outside Jenkins.
# Needs model.pt and metrics.json (from the first Kaggle run) in the repo root.
# Usage: bash scripts/first_deploy.sh <dockerhub-user> [port=8000]     (you must be `docker login`-ed, or set DOCKERHUB_TOKEN)
set -euo pipefail
USER_="${1:?dockerhub user}"; PORT="${2:-8000}"
IMAGE="$USER_/fa23-bcs-038-food101"
[ -s model.pt ] && [ -s metrics.json ] || { echo "put model.pt and metrics.json in the repo root first"; exit 1; }
python3 - <<'PY'
import json
m = json.load(open("metrics.json")); m["model_version"] = "build-0"; json.dump(m, open("metrics.json", "w"), indent=2)
PY
docker build -t "$IMAGE:latest" -t "$IMAGE:build-0" .
if [ -n "${DOCKERHUB_TOKEN:-}" ]; then echo "$DOCKERHUB_TOKEN" | docker login -u "$USER_" --password-stdin; fi
docker push "$IMAGE:latest"; docker push "$IMAGE:build-0"
docker rm -f food101 >/dev/null 2>&1 || true
docker run -d --name food101 --restart always -p "$PORT:8000" "$IMAGE:latest"
sleep 15; curl -s "http://localhost:$PORT/accuracy"; echo
